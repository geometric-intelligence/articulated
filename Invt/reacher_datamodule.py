# DataModule for Reacher trajectory data.


from typing import Optional

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from trajectory_collector import TrajectoryDataset


class ReacherDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_path: str,
        batch_size: int = 64,
        n_place_cells: int = 64,
        place_cell_std: float = 0.3,
        train_ratio: float = 0.9,
        seed: Optional[int] = 42,
        provide_init_pos: bool = True,
        num_workers: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.data_path = data_path
        self.batch_size = batch_size
        self.n_place_cells = n_place_cells
        self.n_cells_per_joint = n_place_cells // 2
        self.place_cell_std = place_cell_std
        self.train_ratio = train_ratio
        self.seed = seed
        self.provide_init_pos = provide_init_pos
        self.num_workers = num_workers
        
        self.train_dataset: Optional[TensorDataset] = None
        self.val_dataset: Optional[TensorDataset] = None
        
        self._centers_j1: Optional[np.ndarray] = None
        self._centers_j2: Optional[np.ndarray] = None
    
    def setup(self, stage: Optional[str] = None) -> None:
        """Load data and prepare datasets."""
        if stage == "fit" or stage is None:
            dataset = TrajectoryDataset.load(self.data_path)
            self._initialize_place_cells()
            angular_velocities = dataset.angular_velocities  # (N, T, 2)
            joint_angles = dataset.joint_angles              # (N, T, 2)
            
            targets = self._compute_all_place_cells(joint_angles)  # (N, T, n_place_cells)
            
            if self.provide_init_pos:
                init_angles = joint_angles[:, 0, :]  # (N, 2)
                init_pcs = self._compute_place_cells_batch(init_angles)  # (N, n_place_cells)

            n_total = angular_velocities.shape[0]
            n_train = int(n_total * self.train_ratio)
            
            rng = np.random.default_rng(self.seed)
            indices = rng.permutation(n_total)
            train_idx = indices[:n_train]
            val_idx = indices[n_train:]
            
            train_tensors = [
                torch.from_numpy(angular_velocities[train_idx]).float(),
                torch.from_numpy(targets[train_idx]).float(),
            ]
            val_tensors = [
                torch.from_numpy(angular_velocities[val_idx]).float(),
                torch.from_numpy(targets[val_idx]).float(),
            ]
            
            if self.provide_init_pos:
                train_tensors.append(torch.from_numpy(init_pcs[train_idx]).float())
                val_tensors.append(torch.from_numpy(init_pcs[val_idx]).float())
            
            self.train_dataset = TensorDataset(*train_tensors)
            self.val_dataset = TensorDataset(*val_tensors)
            
            print(f"Loaded {n_total} trajectories: {n_train} train, {n_total - n_train} val")
            print(f"  Angular velocities: {angular_velocities.shape}")
            print(f"  Place cell targets: {targets.shape}")
            print(f"  Place cells: {self.n_place_cells} ({self.n_cells_per_joint} per joint)")
    
    def _initialize_place_cells(self) -> None:
        """Initialize place cell centers uniformly on S1 × S1"""
        n = self.n_cells_per_joint

        self._centers_j1 = np.linspace(-np.pi, np.pi, n, endpoint=False)
        self._centers_j2 = np.linspace(-np.pi, np.pi, n, endpoint=False)
    
    def _compute_all_place_cells(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute place cell activations for all timesteps"""
        n_traj, seq_len, _ = joint_angles.shape
        targets = np.zeros((n_traj, seq_len, self.n_place_cells), dtype=np.float32)
        
        for t in range(seq_len):
            targets[:, t, :] = self._compute_place_cells_batch(joint_angles[:, t, :])
        
        return targets
    
    def _compute_place_cells_batch(self, angles: np.ndarray) -> np.ndarray:
        """Compute place cell activations for a batch of configurations"""
        n_batch = angles.shape[0]
        n = self.n_cells_per_joint
        
        theta1 = angles[:, 0:1]  # (N, 1)
        theta2 = angles[:, 1:2]  # (N, 1)
        
        kappa = 1.0 / (self.place_cell_std ** 2)
        
        # Joint 1
        diff1 = theta1 - self._centers_j1  # (N, n)
        logits1 = kappa * np.cos(diff1)
        logits1 -= logits1.max(axis=1, keepdims=True)
        exp1 = np.exp(logits1)
        pc1 = exp1 / exp1.sum(axis=1, keepdims=True)
        
        # Joint 2
        diff2 = theta2 - self._centers_j2  # (N, n)
        logits2 = kappa * np.cos(diff2)
        logits2 -= logits2.max(axis=1, keepdims=True)
        exp2 = np.exp(logits2)
        pc2 = exp2 / exp2.sum(axis=1, keepdims=True)
        
        return np.concatenate([pc1, pc2], axis=1).astype(np.float32)
    
    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def val_dataloader(self) -> DataLoader:
        assert self.val_dataset is not None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def get_place_cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        return self._centers_j1, self._centers_j2


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/trajectories/reacher_mixed_10000.pt")
    parser.add_argument("--n_place_cells", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    
    print(f"Testing ReacherDataModule with {args.data_path}")
    
    dm = ReacherDataModule(
        data_path=args.data_path,
        n_place_cells=args.n_place_cells,
        batch_size=args.batch_size,
        num_workers=0,
    )
    dm.setup()
    
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    
    if len(batch) == 3:
        vel, targets, init_pc = batch
        print(f"\nBatch shapes:")
        print(f"  Velocities: {vel.shape}")      # (B, T, 2)
        print(f"  Targets: {targets.shape}")      # (B, T, n_place_cells)
        print(f"  Init PC: {init_pc.shape}")      # (B, n_place_cells)
    else:
        vel, targets = batch
        print(f"\nBatch shapes:")
        print(f"  Velocities: {vel.shape}")
        print(f"  Targets: {targets.shape}")
    
    print(f"\nPlace cell sanity check:")
    print(f"  Targets sum per joint: {targets[0, 0, :32].sum():.3f}, {targets[0, 0, 32:].sum():.3f}")
    print(f"  (Should be ~1.0 each)")
    
    c1, c2 = dm.get_place_cell_centers()
    print(f"\nPlace cell centers:")
    print(f"  Joint 1: {c1[:5]}... (range: {c1.min():.2f} to {c1.max():.2f})")
    print(f"  Joint 2: {c2[:5]}... (range: {c2.min():.2f} to {c2.max():.2f})")
