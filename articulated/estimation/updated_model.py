"""RNN model for body-state estimation via path integration.

Architecture:
    velocity -> GRU(hidden_size) -> Linear(hidden->g_size) -> Linear(g_size->output) -> logits

"""

from typing import Literal, Optional

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class StateEstimationModel(L.LightningModule):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 256,
        output_size: int = 256,
        g_size: int = 128,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        use_init_pos: bool = True,
        init_pos_size: Optional[int] = None,
        pc_layout: Literal["factored", "product"] = "product",
        loss_type: Literal["cosine", "mse", "kl"] = "cosine",
        model_type: str = "gru",
        neg_penalty_weight: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.hidden_size = hidden_size
        self.output_size = output_size
        self.g_size = g_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_init_pos = use_init_pos
        self.model_type = model_type
        self.pc_layout = pc_layout
        self.loss_type = loss_type
        self.neg_penalty_weight = neg_penalty_weight
        self.init_pos_size = init_pos_size if init_pos_size is not None else output_size

        # GRU backbone
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
        )

        # Signed bottleneck g-layer
        self.g_proj = nn.Linear(hidden_size, g_size)

        # Readout to place-cell targets
        self.output_proj = nn.Linear(g_size, output_size)

        # Initial position encoder
        if use_init_pos:
            self.init_encoder = nn.Linear(self.init_pos_size, hidden_size)

        self._best_val_loss = float("inf")
        self._best_val_acc = 0.0

    def forward(self, x, hidden=None, return_all: bool = False):
        """Forward pass.

        Args:
            x: (batch, seq, input_size)
            hidden: optional initial hidden state for GRU, shape (1, batch, hidden_size)
            return_all: if True, return dict with intermediate tensors

        """
        h, h_n = self.gru(x, hidden)         
        g_pre = self.g_proj(h)              
        logits = self.output_proj(g_pre)   

        if return_all:
            return {
                "logits": logits,
                "h": h,
                "g_pre": g_pre,
                "h_n": h_n,
            }

        return logits, g_pre

    def _encode_init_pos(self, init_pos):
        """Encode initial position/place-code into initial GRU hidden state."""
        h0 = self.init_encoder(init_pos)    
        return h0.unsqueeze(0)               

    def _prediction_loss(self, logits_flat, targets_flat):
        """Main task loss."""
        if self.loss_type == "cosine":
            return 1.0 - F.cosine_similarity(logits_flat, targets_flat, dim=-1).mean()

        if self.loss_type == "mse":
            return F.mse_loss(logits_flat, targets_flat)

        if self.loss_type == "kl":
            log_probs = F.log_softmax(logits_flat, dim=-1)
            return F.kl_div(log_probs, targets_flat, reduction="batchmean")

        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def _negative_penalty(self, g_pre):
        """Soft non-negativity penalty.
        """
        return F.relu(-g_pre).mean()

    def _shared_step(self, batch):
        if self.use_init_pos:
            velocities, targets, init_pc = batch
            h0 = self._encode_init_pos(init_pc)
        else:
            velocities, targets = batch
            h0 = None

        out = self(velocities, hidden=h0, return_all=True)
        logits = out["logits"]
        g_pre = out["g_pre"]

        logits_flat = logits.reshape(-1, self.output_size)
        targets_flat = targets.reshape(-1, self.output_size)

        pred_loss = self._prediction_loss(logits_flat, targets_flat)
        neg_penalty = self._negative_penalty(g_pre)
        loss = pred_loss + self.neg_penalty_weight * neg_penalty

        acc = F.cosine_similarity(logits_flat, targets_flat, dim=-1).mean()

        metrics = {
            "loss": loss,
            "pred_loss": pred_loss,
            "neg_penalty": neg_penalty,
            "acc": acc,
        }
        return metrics, out

    def training_step(self, batch, batch_idx):
        metrics, _ = self._shared_step(batch)
        self.log("train/loss", metrics["loss"], prog_bar=True)
        self.log("train/pred_loss", metrics["pred_loss"], prog_bar=False)
        self.log("train/neg_penalty", metrics["neg_penalty"], prog_bar=False)
        self.log("train/acc", metrics["acc"], prog_bar=True)
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        metrics, _ = self._shared_step(batch)
        self.log("val/loss", metrics["loss"], prog_bar=True)
        self.log("val/pred_loss", metrics["pred_loss"], prog_bar=False)
        self.log("val/neg_penalty", metrics["neg_penalty"], prog_bar=False)
        self.log("val/acc", metrics["acc"], prog_bar=True)
        return metrics["loss"]

    def on_validation_epoch_end(self):
        vl = self.trainer.callback_metrics.get("val/loss")
        va = self.trainer.callback_metrics.get("val/acc")

        if vl is not None and float(vl) < self._best_val_loss:
            self._best_val_loss = float(vl)

        if va is not None and float(va) > self._best_val_acc:
            self._best_val_acc = float(va)

        self.log("val/best_loss", self._best_val_loss, prog_bar=False)
        self.log("val/best_acc", self._best_val_acc, prog_bar=False)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6,
        )
        return {"optimizer": opt, "lr_scheduler": sched}

    def get_embedding(self, x, hidden=None):
        """Return final-step g-layer embedding."""
        out = self(x, hidden=hidden, return_all=True)
        return out["g_pre"][:, -1, :]

    def get_g_states(self, x, hidden=None):
        """Return signed g-layer states over time."""
        out = self(x, hidden=hidden, return_all=True)
        return out["g_pre"]

    def get_hidden_states(self, x, hidden=None):
        """Return raw GRU hidden states over time."""
        out = self(x, hidden=hidden, return_all=True)
        return out["h"]

    @classmethod
    def load_for_embedding(cls, path, map_location="cpu"):
        m = cls.load_from_checkpoint(path, map_location=map_location)
        m.eval()
        return m