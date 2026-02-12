"""RNN models for Reacher state estimation."""

from typing import Any, Literal, Optional, Union

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class RNN(nn.Module):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        output_size: int = 64,
        activation: Literal["tanh", "relu"] = "tanh",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity=activation,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, output_size)
    
    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rnn_out, _ = self.rnn(x, hidden)
        normed = self.layer_norm(rnn_out)
        output = self.output_proj(self.dropout(normed))
        return output, rnn_out


class LSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        output_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.output_dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, output_size)
    
    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rnn_out, _ = self.rnn(x, hidden)
        normed = self.layer_norm(rnn_out)
        output = self.output_proj(self.output_dropout(normed))
        return output, rnn_out


class GRU(nn.Module):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        output_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.output_dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_size, output_size)
    
    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rnn_out, _ = self.rnn(x, hidden)
        normed = self.layer_norm(rnn_out)
        output = self.output_proj(self.output_dropout(normed))
        return output, rnn_out


class ReacherStateEstimationModel(L.LightningModule):
    """Lightning module for Reacher state estimation"""
    
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        output_size: int = 64,
        model_type: Literal["rnn", "lstm", "gru"] = "gru",
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        use_init_pos: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_init_pos = use_init_pos
        self.model_type = model_type
        
        assert output_size % 2 == 0, "output_size must be even (split between 2 joints)"
        self.cells_per_joint = output_size // 2
        
        if model_type == "rnn":
            self.model = RNN(input_size, hidden_size, output_size, dropout=dropout)
        elif model_type == "lstm":
            self.model = LSTM(input_size, hidden_size, output_size, dropout=dropout)
        elif model_type == "gru":
            self.model = GRU(input_size, hidden_size, output_size, dropout=dropout)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        
        if use_init_pos:
            self.init_encoder = nn.Linear(output_size, hidden_size)
        
        self.loss_fn = nn.KLDivLoss(reduction="batchmean")
        
        self._best_val_loss = float("inf")
        self._best_val_acc = 0.0
    
    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:

        return self.model(x, hidden)
    
    def _encode_init_pos(self, init_pc: torch.Tensor) -> Any:
        h0 = self.init_encoder(init_pc)  # (batch, hidden_size)
        h0 = h0.unsqueeze(0)  # (1, batch, hidden_size)
        
        if self.model_type == "lstm":
            c0 = torch.zeros_like(h0)
            return (h0, c0)
        return h0
    
    def _shared_step(self, batch: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_init_pos:
            velocities, targets, init_pc = batch
            h0 = self._encode_init_pos(init_pc)
        else:
            velocities, targets = batch
            h0 = None
        
        logits, _ = self(velocities, hidden=h0)
        
        logits_flat = logits.view(-1, self.output_size)
        targets_flat = targets.view(-1, self.output_size)
        
        # Split into per-joint halves
        cpj = self.cells_per_joint
        logits_j1, logits_j2 = logits_flat[:, :cpj], logits_flat[:, cpj:]
        targets_j1, targets_j2 = targets_flat[:, :cpj], targets_flat[:, cpj:]
        
        # Separate softmax + KL divergence per joint
        log_probs_j1 = F.log_softmax(logits_j1, dim=-1)
        log_probs_j2 = F.log_softmax(logits_j2, dim=-1)
        loss = (
            self.loss_fn(log_probs_j1, targets_j1) +
            self.loss_fn(log_probs_j2, targets_j2)
        ) / 2
        
        # Top-1 accuracy per joint
        acc_j1 = (logits_j1.argmax(dim=-1) == targets_j1.argmax(dim=-1)).float().mean()
        acc_j2 = (logits_j2.argmax(dim=-1) == targets_j2.argmax(dim=-1)).float().mean()
        acc = (acc_j1 + acc_j2) / 2
        
        return loss, acc, logits
    
    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        loss, acc, _ = self._shared_step(batch)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss
    
    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        loss, acc, _ = self._shared_step(batch)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        return loss
    
    def on_validation_epoch_end(self) -> None:
        """Track best metrics."""
        val_loss = self.trainer.callback_metrics.get("val_loss")
        val_acc = self.trainer.callback_metrics.get("val_acc")
        if val_loss is not None and val_loss < self._best_val_loss:
            self._best_val_loss = float(val_loss)
        if val_acc is not None and val_acc > self._best_val_acc:
            self._best_val_acc = float(val_acc)
        self.log("val_best_loss", self._best_val_loss)
        self.log("val_best_acc", self._best_val_acc)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
    
    def get_embedding(self, x: torch.Tensor, init_pc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get final hidden state as embedding (for RL).
        
        Args:
            x: (batch, seq_len, 2) angular velocities
            init_pc: Optional (batch, output_size) initial place cells
            
        Returns:
            (batch, hidden_size) embedding
        """
        h0 = None
        if init_pc is not None and self.use_init_pos:
            h0 = self._encode_init_pos(init_pc)
        
        _, hidden_states = self(x, hidden=h0)
        return hidden_states[:, -1, :]  # Last timestep
    
    def get_hidden_states(self, x: torch.Tensor, init_pc: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get full hidden state trajectory (for analysis).
        
        Args:
            x: (batch, seq_len, 2) angular velocities
            init_pc: Optional (batch, output_size) initial place cells
            
        Returns:
            (batch, seq_len, hidden_size) hidden states
        """
        h0 = None
        if init_pc is not None and self.use_init_pos:
            h0 = self._encode_init_pos(init_pc)
        
        _, hidden_states = self(x, hidden=h0)
        return hidden_states
    
    @classmethod
    def load_for_embedding(cls, checkpoint_path: str) -> "ReacherStateEstimationModel":
        """Load trained model for embedding extraction."""
        model = cls.load_from_checkpoint(checkpoint_path)
        model.eval()
        return model
