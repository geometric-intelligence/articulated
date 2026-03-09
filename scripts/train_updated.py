"""Train state estimation model using updated modules.

Supports two modes:
1) Config mode (recommended): --config articulated/configs/estimation/so2_product.yaml
2) CLI mode: explicit flags like scripts/train.py
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from articulated.estimation.updated_datamodule import EstimationDataModule
from articulated.estimation.updated_model import StateEstimationModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train state estimation model (updated)")

    # Preferred config mode
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config path (preferred)",
    )

    # Data (CLI mode)
    parser.add_argument(
        "--data_path",
        type=str,
        default="/mldata/rohankoshy/trajectories/trajectories.pt",
    )
    parser.add_argument("--n_train", type=int, default=3000)
    parser.add_argument("--n_val", type=int, default=500)
    parser.add_argument("--seq_length", type=int, default=100)
    parser.add_argument("--n_place_cells", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model (CLI mode)
    parser.add_argument("--model_type", type=str, default="gru", choices=["rnn", "lstm", "gru"])
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--input_size", type=int, default=None)
    parser.add_argument("--init_pos_size", type=int, default=None)
    parser.add_argument("--manifold", type=str, default="so3", choices=["so3", "so2"])

    # Trainer / infra overrides
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--accelerator", type=str, default=None)
    parser.add_argument("--devices", type=str, default=None)
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad_clip", type=float, default=None)

    # Logging / output
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="logs/estimation_updated")

    # Optional data generation with updated script
    parser.add_argument("--generate_data", action="store_true")
    parser.add_argument(
        "--generate_data_args",
        type=str,
        default="",
        help="Raw extra args string forwarded to updated_generate_data.py",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_devices(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def build_generate_args_from_config(config: dict) -> list[str]:
    """Build updated_generate_data.py args from a training config."""
    data_cfg = dict(config.get("data", {}))
    metadata_cfg = dict(config.get("metadata", {}))

    manifold = data_cfg.get("manifold", "so3")
    pc_layout = data_cfg.get("pc_layout", "product" if manifold == "so2" else "factored")
    n_place_cells = data_cfg.get("n_place_cells", 256)
    seq_length = data_cfg.get("seq_length", 500)
    place_cell_kappa = data_cfg.get("place_cell_kappa", 5.0)
    dt = data_cfg.get("dt", 0.01)
    seed = config.get("seed", 42)
    workers = data_cfg.get("num_workers", 4)
    n_train = data_cfg.get("n_trajectories_train", metadata_cfg.get("n_train", 50000))
    n_val = data_cfg.get("n_trajectories_val", metadata_cfg.get("n_val", 5000))
    output = data_cfg.get("data_path")

    args = [
        "--manifold",
        str(manifold),
        "--pc_layout",
        str(pc_layout),
        "--n_train",
        str(n_train),
        "--n_val",
        str(n_val),
        "--seq_length",
        str(seq_length),
        "--n_place_cells",
        str(n_place_cells),
        "--place_cell_kappa",
        str(place_cell_kappa),
        "--dt",
        str(dt),
        "--seed",
        str(seed),
        "--workers",
        str(workers),
    ]
    if output:
        args.extend(["--output", str(output)])
    return args


def maybe_generate_data(args: argparse.Namespace) -> None:
    if not args.generate_data:
        return
    script_path = Path(__file__).with_name("updated_generate_data.py")
    if args.generate_data_args.strip():
        extra_args = shlex.split(args.generate_data_args)
    elif args.config:
        config = load_config(args.config)
        extra_args = build_generate_args_from_config(config)
    else:
        extra_args = []

    cmd = [sys.executable, str(script_path)] + extra_args
    print("Running data generation:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def train_from_config(args: argparse.Namespace, config: dict) -> None:
    seed = config.get("seed", args.seed)
    L.seed_everything(seed)

    data_config = dict(config.get("data", {}))
    model_config = dict(config.get("model", {}))
    trainer_config = dict(config.get("trainer", {}))
    logging_config = dict(config.get("logging", {}))

    # CLI overrides for infra-level controls
    if args.accelerator is not None:
        trainer_config["accelerator"] = args.accelerator
    if args.devices is not None:
        trainer_config["devices"] = parse_devices(args.devices)
    if args.epochs is not None:
        trainer_config["max_epochs"] = args.epochs
    if args.project is not None:
        logging_config["project"] = args.project

    # Hard consistency checks between model and data config.
    data_layout = data_config.get("pc_layout", "factored")
    model_layout = model_config.get("pc_layout", "factored")
    if data_layout != model_layout:
        raise ValueError(
            f"Config mismatch: data.pc_layout='{data_layout}' but model.pc_layout='{model_layout}'."
        )

    n_cells = data_config.get("n_place_cells")
    out_size = model_config.get("output_size")
    if n_cells is not None and out_size is not None and int(n_cells) != int(out_size):
        raise ValueError(
            f"Config mismatch: data.n_place_cells={n_cells} but model.output_size={out_size}."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Config:     {args.config}")
    print(f"Seed:       {seed}")
    print(f"Output:     {output_dir}")

    datamodule = EstimationDataModule(**data_config)
    model = StateEstimationModel(**model_config)

    loggers = [CSVLogger(save_dir=str(output_dir), name="csv_logs")]
    use_wandb = logging_config.get("wandb", False) or args.wandb
    if use_wandb:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(
            WandbLogger(
                project=logging_config.get("project", "articulated-estimation"),
                name=logging_config.get("name"),
                save_dir=logging_config.get("save_dir", str(output_dir)),
            )
        )

    checkpoint_dir = Path(config.get("checkpoint_dir", output_dir / "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="{epoch}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = L.Trainer(
        max_epochs=trainer_config.get("max_epochs", 100),
        accelerator=trainer_config.get("accelerator", "auto"),
        devices=trainer_config.get("devices", 1),
        strategy=(args.strategy if args.strategy is not None else trainer_config.get("strategy", "auto")),
        gradient_clip_val=(
            args.grad_clip if args.grad_clip is not None else trainer_config.get("gradient_clip_val", 1.0)
        ),
        log_every_n_steps=trainer_config.get("log_every_n_steps", 10),
        logger=loggers,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
    )

    trainer.fit(model, datamodule)

    save_path = output_dir / "trained_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "hparams": model.hparams}, save_path)
    print(f"\nDone! Model saved to {save_path}")
    print(f"Checkpoints in {checkpoint_dir}")


def train_from_cli(args: argparse.Namespace) -> None:
    L.seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    devices = parse_devices(args.devices) if args.devices is not None else "auto"

    input_size = args.input_size if args.input_size is not None else (2 if args.manifold == "so2" else 6)
    init_pos_size = (
        args.init_pos_size if args.init_pos_size is not None else (4 if args.manifold == "so2" else args.n_place_cells)
    )

    print(
        f"Model:     {args.model_type.upper()}, hidden={args.hidden_size}, dropout={args.dropout}"
    )
    print(
        f"Manifold:  {args.manifold} (input_size={input_size}, init_pos_size={init_pos_size})"
    )
    print(
        f"Training:  {args.epochs or 100} epochs, lr={args.lr}, wd={args.weight_decay}, grad_clip={args.grad_clip or 1.0}"
    )
    print(
        f"Hardware:  accelerator={args.accelerator or 'auto'}, devices={devices}, strategy={args.strategy or 'auto'}"
    )
    print(f"Data:      loading from {args.data_path}")
    print(f"Output:    {output_dir}")

    dm = EstimationDataModule(
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        n_trajectories_train=args.n_train,
        n_trajectories_val=args.n_val,
        n_place_cells=args.n_place_cells,
        dt=args.dt,
        seed=args.seed,
        provide_init_pos=True,
        data_path=args.data_path,
        num_workers=args.num_workers,
        manifold=args.manifold,
    )

    model = StateEstimationModel(
        input_size=input_size,
        hidden_size=args.hidden_size,
        output_size=args.n_place_cells,
        model_type=args.model_type,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_init_pos=True,
        dropout=args.dropout,
        init_pos_size=init_pos_size,
    )

    loggers = [CSVLogger(save_dir=str(output_dir), name="csv_logs")]
    if args.wandb:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(WandbLogger(project=args.project or "articulated-estimation", save_dir=str(output_dir)))

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="{epoch}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
    ]

    trainer = L.Trainer(
        max_epochs=args.epochs or 100,
        accelerator=args.accelerator or "auto",
        devices=devices,
        strategy=args.strategy or "auto",
        gradient_clip_val=args.grad_clip or 1.0,
        log_every_n_steps=10,
        logger=loggers,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
    )

    trainer.fit(model, dm)

    save_path = output_dir / "trained_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "hparams": model.hparams}, save_path)
    print(f"\nDone! Model saved to {save_path}")
    print(f"Checkpoints in {output_dir / 'checkpoints'}")


def main() -> None:
    args = parse_args()
    maybe_generate_data(args)

    if args.config:
        config = load_config(args.config)
        train_from_config(args, config)
    else:
        train_from_cli(args)


if __name__ == "__main__":
    main()
