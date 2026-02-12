"""Train RNN/GRU for Reacher state estimation.

Usage:
    python train_reacher_rnn.py --data_path data/trajectories/reacher_mixed_10000.pt
    python train_reacher_rnn.py --model_type gru --hidden_size 128 --epochs 100
    python train_reacher_rnn.py --help
"""

import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

from reacher_datamodule import ReacherDataModule
from reacher_model import ReacherStateEstimationModel


def parse_args():
    parser = argparse.ArgumentParser(description="Train RNN for Reacher state estimation")
    
    # Data
    parser.add_argument(
        "--data_path", type=str, 
        default="data/trajectories/reacher_mixed_10000.pt",
        help="Path to trajectory dataset"
    )
    parser.add_argument("--n_place_cells", type=int, default=64, help="Number of place cells")
    parser.add_argument("--place_cell_std", type=float, default=0.3, help="Place cell tuning width")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="Train/val split ratio")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    
    # Model
    parser.add_argument(
        "--model_type", type=str, default="gru", 
        choices=["rnn", "lstm", "gru"],
        help="RNN architecture"
    )
    parser.add_argument("--hidden_size", type=int, default=128, help="Hidden state size")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 regularization")
    
    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--early_stop_patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--accelerator", type=str, default="auto", help="cpu/gpu/auto")
    parser.add_argument("--devices", type=str, default="auto", help="Number of devices")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Output
    parser.add_argument(
        "--output_dir", type=str, 
        default="logs/reacher_estimation",
        help="Output directory"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    L.seed_everything(args.seed)
    
    output_dir = Path(args.output_dir) / args.model_type
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Parse devices
    try:
        devices = int(args.devices)
    except ValueError:
        devices = args.devices
    
    print("=" * 60)
    print("Reacher State Estimation Training")
    print("=" * 60)
    print(f"Data:      {args.data_path}")
    print(f"Model:     {args.model_type.upper()}, hidden={args.hidden_size}, dropout={args.dropout}")
    print(f"Training:  {args.epochs} epochs, lr={args.lr}, batch={args.batch_size}")
    print(f"Output:    {output_dir}")
    print("=" * 60)
    print()
    
    # Data
    dm = ReacherDataModule(
        data_path=args.data_path,
        batch_size=args.batch_size,
        n_place_cells=args.n_place_cells,
        place_cell_std=args.place_cell_std,
        train_ratio=args.train_ratio,
        seed=args.seed,
        provide_init_pos=True,
        num_workers=args.num_workers,
    )
    
    # Model
    model = ReacherStateEstimationModel(
        input_size=2,  # Reacher has 2D angular velocities
        hidden_size=args.hidden_size,
        output_size=args.n_place_cells,
        model_type=args.model_type,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_init_pos=True,
        dropout=args.dropout,
    )
    
    # Loggers
    loggers = [
        CSVLogger(save_dir=str(output_dir), name="csv_logs"),
        TensorBoardLogger(save_dir=str(output_dir), name="tb_logs"),
    ]
    
    # Callbacks
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="{epoch}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=args.early_stop_patience,
            mode="min",
            verbose=True,
        ),
    ]
    
    # Trainer
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=devices,
        gradient_clip_val=args.grad_clip,
        log_every_n_steps=10,
        logger=loggers,
        callbacks=callbacks,
        default_root_dir=str(output_dir),
    )
    
    # Train
    trainer.fit(model, dm)
    
    # Save final model
    final_path = output_dir / "final_model.ckpt"
    trainer.save_checkpoint(final_path)
    
    print()
    print("=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(f"Best checkpoint: {output_dir / 'checkpoints'}")
    print(f"Final model: {final_path}")
    print()
    print("To extract embeddings:")
    print(f"  model = ReacherStateEstimationModel.load_from_checkpoint('{final_path}')")
    print(f"  embeddings = model.get_hidden_states(angular_velocities)")


if __name__ == "__main__":
    main()
