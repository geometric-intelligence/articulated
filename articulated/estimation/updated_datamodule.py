"""Data module for state estimation training.

Tasks:
1. Generate or load trajectories of joint angular velocities
2. Compute ground-truth joint configurations via integration
3. Create place cell targets tiled over SO(3)xSO(3) or SO(2)xSO(2)

Supports two place cell layouts for SO(2):
  - "product": single distribution over N1*N2 cells on T^2 (recommended)
  - "factored": separate per-joint distributions (legacy)
"""

from typing import Optional

import lightning as L
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from articulated.shared.robot_arm import RobotArm2DKinematics, RobotArmKinematics


class EstimationDataModule(L.LightningDataModule):
    """DataModule for state estimation training."""

    def __init__(
        self,
        batch_size: int = 64,
        seq_length: int = 500,
        n_trajectories_train: int = 1000,
        n_trajectories_val: int = 100,
        n_place_cells: int = 256,
        dt: float = 0.01,
        seed: Optional[int] = None,
        velocity_sigma: float = 1.0,
        velocity_theta: float = 2.0,
        provide_init_pos: bool = True,
        place_cell_kappa: float = 5.0,
        # Parameters for centre-surround kernels on SO(2) product layout.  When
        # pc_kernel is "dos", activations are computed as the difference of
        # von-Mises kernels with these concentrations.  Ignored otherwise.
        kappa_excite: Optional[float] = None,
        kappa_inhib: Optional[float] = None,
        pc_kernel: str = "vonmises",
        data_path: Optional[str] = None,
        num_workers: int = 4,
        manifold: str = "so3",
        pc_layout: str = "product",
    ):
        """Initialize the data module.
        """
        super().__init__()
        self.save_hyperparameters()

        assert manifold in ("so3", "so2"), f"Unknown manifold: {manifold}"
        assert pc_layout in ("product", "factored"), f"Unknown pc_layout: {pc_layout}"

        if pc_layout == "factored":
            assert n_place_cells % 2 == 0, "n_place_cells must be even for factored layout"

        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_trajectories_train = n_trajectories_train
        self.n_trajectories_val = n_trajectories_val
        self.n_place_cells = n_place_cells
        self.dt = dt
        self.seed = seed
        self.velocity_sigma = velocity_sigma
        self.velocity_theta = velocity_theta
        self.provide_init_pos = provide_init_pos
        self.place_cell_kappa = place_cell_kappa
        self.kappa_excite = kappa_excite
        self.kappa_inhib = kappa_inhib
        self.pc_kernel = pc_kernel
        self.data_path = data_path
        self.num_workers = num_workers
        self.manifold = manifold
        self.pc_layout = pc_layout

        self.vel_dim = 2 if manifold == "so2" else 6
        self.init_pos_dim = 4 if manifold == "so2" else n_place_cells

        if manifold == "so2":
            self.kinematics = RobotArm2DKinematics()
        else:
            self.kinematics = RobotArmKinematics()

        self.train_dataset: Optional[TensorDataset] = None
        self.val_dataset: Optional[TensorDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage == "fit" or stage is None:
            if self.data_path is not None:
                self._load_from_disk()
            else:
                self._generate_all_data()

    def _load_from_disk(self) -> None:
        assert self.data_path is not None
        print(f"Loading data from {self.data_path}...")
        data = torch.load(self.data_path, weights_only=True)

        init_key_train = "train_init_angles" if self.manifold == "so2" else "train_init_pcs"
        init_key_val = "val_init_angles" if self.manifold == "so2" else "val_init_pcs"

        train_tensors = [data["train_velocities"], data["train_targets"]]
        if self.provide_init_pos and init_key_train in data:
            train_tensors.append(data[init_key_train])
        self.train_dataset = TensorDataset(*train_tensors)

        val_tensors = [data["val_velocities"], data["val_targets"]]
        if self.provide_init_pos and init_key_val in data:
            val_tensors.append(data[init_key_val])
        self.val_dataset = TensorDataset(*val_tensors)

        # Restore place cell centers for analysis
        if self.manifold == "so2":
            if "place_cell_centers" in data:
                # Product layout
                self._pc_centers = data["place_cell_centers"].numpy()
            elif "place_cell_angles1" in data and "place_cell_angles2" in data:
                # Factored layout
                self._centers_angles1 = data["place_cell_angles1"].numpy()
                self._centers_angles2 = data["place_cell_angles2"].numpy()
        else:
            if "place_cell_quats1" in data and "place_cell_quats2" in data:
                self._centers_R1 = Rotation.from_quat(data["place_cell_quats1"].numpy())
                self._centers_R2 = Rotation.from_quat(data["place_cell_quats2"].numpy())

        metadata = data.get("metadata", {})
        saved_layout = metadata.get("pc_layout", "factored")
        if saved_layout != self.pc_layout:
            raise ValueError(
                f"pc_layout mismatch: dataset was generated with '{saved_layout}' "
                f"but datamodule configured with '{self.pc_layout}'. "
                "Regenerate data or update config so both match."
            )

        n_train = data["train_velocities"].shape[0]
        n_val = data["val_velocities"].shape[0]
        print(f"Loaded {n_train} train + {n_val} val ({self.manifold}, {self.pc_layout})")

    def _generate_all_data(self) -> None:
        """Generate all train/val data from scratch."""
        rng = np.random.default_rng(self.seed)
        self._initialize_place_cells(rng)

        train_velocities, train_targets, train_init = self._generate_trajectories(
            self.n_trajectories_train, rng
        )
        train_tensors = [
            torch.from_numpy(train_velocities).float(),
            torch.from_numpy(train_targets).float(),
        ]
        if self.provide_init_pos:
            train_tensors.append(torch.from_numpy(train_init).float())
        self.train_dataset = TensorDataset(*train_tensors)

        val_velocities, val_targets, val_init = self._generate_trajectories(
            self.n_trajectories_val, rng
        )
        val_tensors = [
            torch.from_numpy(val_velocities).float(),
            torch.from_numpy(val_targets).float(),
        ]
        if self.provide_init_pos:
            val_tensors.append(torch.from_numpy(val_init).float())
        self.val_dataset = TensorDataset(*val_tensors)

    def _initialize_place_cells(self, rng: np.random.Generator) -> None:
        """Initialize place cell centers."""
        if self.manifold == "so2":
            if self.pc_layout == "product":
                n_side = int(np.round(np.sqrt(self.n_place_cells)))
                assert n_side * n_side == self.n_place_cells
                a1 = np.linspace(0, 2 * np.pi, n_side, endpoint=False)
                a2 = np.linspace(0, 2 * np.pi, n_side, endpoint=False)
                g1, g2 = np.meshgrid(a1, a2)
                self._pc_centers = np.stack([g1.ravel(), g2.ravel()], axis=1)
            else:
                n = self.n_place_cells // 2
                self._centers_angles1 = rng.uniform(0, 2 * np.pi, size=n)
                self._centers_angles2 = rng.uniform(0, 2 * np.pi, size=n)
        else:
            n = self.n_place_cells // 2
            self._centers_R1 = Rotation.random(
                n, random_state=int(rng.integers(0, 2**31))
            )
            self._centers_R2 = Rotation.random(
                n, random_state=int(rng.integers(0, 2**31))
            )

    def _generate_trajectories(
        self, n_trajectories: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        velocities = np.zeros((n_trajectories, self.seq_length, self.vel_dim))
        targets = np.zeros((n_trajectories, self.seq_length, self.n_place_cells))
        init_pos = np.zeros((n_trajectories, self.init_pos_dim))

        for i in tqdm(range(n_trajectories), desc="Generating trajectories"):
            vel, target, ip = self._generate_single_trajectory(rng)
            velocities[i] = vel
            targets[i] = target
            init_pos[i] = ip

        return velocities, targets, init_pos

    def _generate_single_trajectory(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        config = self.kinematics.sample_random_configuration(rng)

        if self.manifold == "so2":
            theta1, theta2 = config
            init_pos = np.array([
                np.cos(theta1), np.sin(theta1),
                np.cos(theta2), np.sin(theta2),
            ])
        else:
            init_pos = self._compute_place_cell_activations(config)

        decay = np.exp(-self.velocity_theta * self.dt)
        noise_scale = self.velocity_sigma * np.sqrt(1.0 - decay**2)

        velocities = np.zeros((self.seq_length, self.vel_dim))
        targets = np.zeros((self.seq_length, self.n_place_cells))
        omega = np.zeros(self.vel_dim)

        for t in range(self.seq_length):
            omega = decay * omega + noise_scale * rng.standard_normal(self.vel_dim)
            velocities[t] = omega
            config = self.kinematics.integrate_velocity(config, omega, self.dt)
            targets[t] = self._compute_place_cell_activations(config)

        return velocities, targets, init_pos

    def _compute_place_cell_activations(self, configuration: tuple) -> np.ndarray:
        """Compute place cell activations.

        For SO(2) product: single softmax over all cells using torus distance.
        For SO(2) factored: separate softmax per joint (legacy).
        For SO(3): separate softmax per joint (unchanged).
        """
        kappa = self.place_cell_kappa

        if self.manifold == "so2" and self.pc_layout == "product":
            theta1, theta2 = configuration
            TWO_PI = 2.0 * np.pi
            centers = self._pc_centers  # (N, 2)
            delta1 = np.abs(theta1 - centers[:, 0])
            d1 = np.minimum(delta1, TWO_PI - delta1)
            delta2 = np.abs(theta2 - centers[:, 1])
            d2 = np.minimum(delta2, TWO_PI - delta2)

            # Determine which kernel to use.  "dos" (difference of von-Mises) uses
            # separate excitatory and inhibitory concentrations.  Otherwise we
            # default to a separable von-Mises kernel with a single kappa.
            if self.pc_kernel.lower() == "dos" and self.kappa_excite is not None and self.kappa_inhib is not None:
                # Separable distance term: cos(d1) + cos(d2)
                dsum = np.cos(d1) + np.cos(d2)
                # Excitatory and inhibitory bumps
                excit = np.exp(self.kappa_excite * dsum)
                inhib = np.exp(self.kappa_inhib * dsum)
                y = excit - inhib
                # Normalize to zero mean and unit variance to stabilise training
                y = y - y.mean()
                y = y / (y.std() + 1e-8)
                return y
            else:
                # Separable von Mises kernel: kappa * (cos(d1) + cos(d2))
                logits = self.place_cell_kappa * (np.cos(d1) + np.cos(d2))
                logits -= logits.max()
                exp_logits = np.exp(logits)
                return exp_logits / exp_logits.sum()

        elif self.manifold == "so2":
            theta1, theta2 = configuration
            TWO_PI = 2.0 * np.pi
            delta1 = np.abs(theta1 - self._centers_angles1)
            d1 = np.minimum(delta1, TWO_PI - delta1)
            delta2 = np.abs(theta2 - self._centers_angles2)
            d2 = np.minimum(delta2, TWO_PI - delta2)
        else:
            R1_cur, R2_cur = configuration
            d1 = (R1_cur.inv() * self._centers_R1).magnitude()
            d2 = (R2_cur.inv() * self._centers_R2).magnitude()

        # Per-joint softmax (factored SO(2) or SO(3))
        logits1 = kappa * np.cos(d1)
        logits1 -= logits1.max()
        exp1 = np.exp(logits1)
        pc1 = exp1 / exp1.sum()

        logits2 = kappa * np.cos(d2)
        logits2 -= logits2.max()
        exp2 = np.exp(logits2)
        pc2 = exp2 / exp2.sum()

        return np.concatenate([pc1, pc2])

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
