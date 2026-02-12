"""Trajectory collector for Reacher-v5.

Usage:
    python trajectory_collector.py --checkpoint path/to/model.zip --n_trajectories 1000
    python trajectory_collector.py --checkpoint model.zip --mode stochastic --noise_scale 0.1
    python trajectory_collector.py --checkpoints early.zip mid.zip late.zip --mode mixed
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    pass

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from tqdm import tqdm


@dataclass
class TrajectoryDataset:
    """Container for collected trajectories.

    Stores trajectories in sequence format (N, T, ...) which can be viewed as:
    - Sequences for RNN training: as_sequences()
    - Transitions for Offline RL: as_transitions()
    """

    observations: np.ndarray        # (N, T, obs_dim)
    next_observations: np.ndarray   # (N, T, obs_dim) - obs at t+1
    actions: np.ndarray             # (N, T, 2)
    rewards: np.ndarray             # (N, T)
    angular_velocities: np.ndarray  # (N, T, 2) - obs[6:8]
    joint_angles: np.ndarray        # (N, T, 2) - recovered from cos/sin
    dones: np.ndarray               # (N, T)
    targets: np.ndarray             # (N, 2) - target position per episode
    
    metadata: dict = field(default_factory=dict)
    
    def save(self, path: str) -> None:
        """Save dataset to .pt file."""
        data = {
            "observations": torch.from_numpy(self.observations).float(),
            "next_observations": torch.from_numpy(self.next_observations).float(),
            "actions": torch.from_numpy(self.actions).float(),
            "rewards": torch.from_numpy(self.rewards).float(),
            "angular_velocities": torch.from_numpy(self.angular_velocities).float(),
            "joint_angles": torch.from_numpy(self.joint_angles).float(),
            "dones": torch.from_numpy(self.dones).bool(),
            "targets": torch.from_numpy(self.targets).float(),
            "metadata": self.metadata,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
        print(f"Saved {self.observations.shape[0]} trajectories to {path}")
    
    @classmethod
    def load(cls, path: str) -> "TrajectoryDataset":
        """Load dataset from .pt file."""
        data = torch.load(path, weights_only=False)
        return cls(
            observations=data["observations"].numpy(),
            next_observations=data["next_observations"].numpy(),
            actions=data["actions"].numpy(),
            rewards=data["rewards"].numpy(),
            angular_velocities=data["angular_velocities"].numpy(),
            joint_angles=data["joint_angles"].numpy(),
            dones=data["dones"].numpy(),
            targets=data["targets"].numpy(),
            metadata=data.get("metadata", {}),
        )
    
    # =========================================================================
    # View methods: same data, different format
    # =========================================================================
    
    def as_sequences(self) -> dict:
        """Return data in sequence format for RNN training.
        
        Returns:
            dict with:
                - angular_velocities: (N, T, 2) - RNN input
                - joint_angles: (N, T, 2) - for place cell targets
                - targets: (N, 2) - goal positions
                - dones: (N, T) - episode termination
        """
        return {
            "angular_velocities": self.angular_velocities,  # (N, T, 2)
            "joint_angles": self.joint_angles,              # (N, T, 2)
            "targets": self.targets,                        # (N, 2)
            "dones": self.dones,                            # (N, T)
            "observations": self.observations,              # (N, T, 11) if needed
        }
    
    def as_transitions(self) -> dict:
        """Return data in transition format for Offline RL.

        Flattens (N, T, ...) to (N*T, ...) transitions.

        Returns:
            dict with:
                - observations: (N*T, obs_dim)
                - actions: (N*T, 2)
                - rewards: (N*T,)
                - next_observations: (N*T, obs_dim)
                - dones: (N*T,)
        """
        n_traj, t_steps, obs_dim = self.observations.shape

        return {
            "observations": self.observations.reshape(-1, obs_dim),
            "actions": self.actions.reshape(-1, 2),
            "rewards": self.rewards.reshape(-1),
            "next_observations": self.next_observations.reshape(-1, obs_dim),
            "dones": self.dones.reshape(-1),
        }
    
    def as_transitions_with_embeddings(self, embeddings: np.ndarray) -> dict:
        """Return transitions with RNN embeddings replacing raw observations.
        
        Args:
            embeddings: (N, T, embed_dim) from RNN hidden states
            
        Returns:
            dict with embedded observations for Offline RL
        """
        n_traj, t_steps = self.observations.shape[:2]
        embed_dim = embeddings.shape[-1]
        
        # Create next_embeddings by shifting
        next_embeddings = np.zeros_like(embeddings)
        next_embeddings[:, :-1] = embeddings[:, 1:]
        next_embeddings[:, -1] = embeddings[:, -1]  # Last step: repeat
        
        return {
            "observations": embeddings.reshape(-1, embed_dim),
            "actions": self.actions.reshape(-1, 2),
            "rewards": self.rewards.reshape(-1),
            "next_observations": next_embeddings.reshape(-1, embed_dim),
            "dones": self.dones.reshape(-1),
        }
    
    def to_d3rlpy_dataset(self, use_embeddings: bool = False, embeddings: Optional[np.ndarray] = None):
        """Convert to d3rlpy MDPDataset format.
        
        Args:
            use_embeddings: If True, use RNN embeddings as observations
            embeddings: (N, T, embed_dim) required if use_embeddings=True
            
        Returns:
            d3rlpy.dataset.MDPDataset
        """
        try:
            import d3rlpy
        except ImportError:
            raise ImportError("d3rlpy not installed. Run: pip install d3rlpy")
        
        if use_embeddings:
            if embeddings is None:
                raise ValueError("embeddings required when use_embeddings=True")
            transitions = self.as_transitions_with_embeddings(embeddings)
        else:
            transitions = self.as_transitions()
        
        return d3rlpy.dataset.MDPDataset(
            observations=transitions["observations"].astype(np.float32),
            actions=transitions["actions"].astype(np.float32),
            rewards=transitions["rewards"].astype(np.float32),
            terminals=transitions["dones"].astype(np.float32),
        )


class OUNoise:
    """Ornstein-Uhlenbeck process for temporally correlated exploration."""
    
    def __init__(
        self,
        action_dim: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ):
        """Initialize OU process.
        
        Args:
            action_dim: Dimension of action space.
            mu: Mean to revert to.
            theta: Rate of mean reversion.
            sigma: Noise scale.
            rng: Random number generator.
        """
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.rng = rng or np.random.default_rng()
        self.reset()
    
    def reset(self):
        """Reset state to mean."""
        self.state = np.ones(self.action_dim) * self.mu
    
    def sample(self) -> np.ndarray:
        """Generate next action from OU process."""
        dx = self.theta * (self.mu - self.state) + self.sigma * self.rng.standard_normal(self.action_dim)
        self.state = self.state + dx
        return np.clip(self.state, -1.0, 1.0).astype(np.float32)


class TrajectoryCollector:
    """Collect trajectories from trained policies and/or random exploration."""
    
    def __init__(
        self,
        checkpoints: Optional[list[str]] = None,
        algorithm: Literal["ppo", "sac"] = "ppo",
        vecnorm_path: Optional[str] = None,
        device: str = "cpu",
    ):
        """Initialize collector.
        
        Args:
            checkpoints: List of policy checkpoint paths. None for pure random/OU collection.
            algorithm: RL algorithm type.
            vecnorm_path: Optional VecNormalize stats path.
            device: Torch device.
        """
        self.checkpoints = checkpoints or []
        self.algorithm = algorithm
        self.vecnorm_path = vecnorm_path
        self.device = device
        
        # Load models if provided
        self.models = [self._load_model(ckpt) for ckpt in self.checkpoints] if self.checkpoints else []
    
    def _load_model(self, checkpoint: str):
        """Load a single model."""
        if self.algorithm == "ppo":
            return PPO.load(checkpoint, device=self.device)
        elif self.algorithm == "sac":
            return SAC.load(checkpoint, device=self.device)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def _make_env(self, seed: Optional[int] = None):
        """Create environment, optionally with VecNormalize."""
        env = gym.make("Reacher-v5")
        
        if self.vecnorm_path:
            vec_env = DummyVecEnv([lambda: gym.make("Reacher-v5")])
            vec_env = VecNormalize.load(self.vecnorm_path, vec_env)
            vec_env.training = False
            vec_env.norm_reward = False
            if seed is not None:
                vec_env.seed(seed)
            return vec_env, True
        
        if seed is not None:
            env.reset(seed=seed)
        return env, False
    
    @staticmethod
    def extract_joint_angles(obs: np.ndarray) -> np.ndarray:
        """Extract joint angles from observation using atan2.
        
        Reacher obs[0:4] = [cos(θ1), sin(θ1), cos(θ2), sin(θ2)]
        
        Args:
            obs: Observation array (..., 11)
            
        Returns:
            Joint angles (..., 2) in radians [-π, π]
        """
        cos_theta1 = obs[..., 0]
        sin_theta1 = obs[..., 1]
        cos_theta2 = obs[..., 2]
        sin_theta2 = obs[..., 3]
        
        theta1 = np.arctan2(sin_theta1, cos_theta1)
        theta2 = np.arctan2(sin_theta2, cos_theta2)
        
        return np.stack([theta1, theta2], axis=-1)
    
    @staticmethod
    def extract_angular_velocities(obs: np.ndarray) -> np.ndarray:
        """Extract angular velocities from observation.
        
        Reacher obs[6:8] = [θ1_dot, θ2_dot]
        """
        return obs[..., 6:8]
    
    @staticmethod
    def extract_target(obs: np.ndarray) -> np.ndarray:
        """Extract target position from observation.
        
        Reacher obs[4:6] = [target_x, target_y]
        """
        return obs[..., 4:6]
    
    def collect(
        self,
        n_trajectories: int = 1000,
        max_steps: int = 50,
        mode: Literal["deterministic", "stochastic", "random", "ou", "mixed"] = "mixed",
        noise_scale: float = 0.0,
        mix_ratios: Optional[dict] = None,
        ou_theta: float = 0.15,
        ou_sigma: float = 0.3,
        seed: Optional[int] = None,
    ) -> TrajectoryDataset:
        """Collect trajectories.
        
        Args:
            n_trajectories: Number of trajectories to collect.
            max_steps: Maximum steps per episode.
            mode: Collection mode.
                - deterministic: Use deterministic policy (requires checkpoints).
                - stochastic: Sample from policy distribution (requires checkpoints).
                - random: Uniform random actions.
                - ou: Ornstein-Uhlenbeck correlated random actions.
                - mixed: Mix of policy + random + OU (default).
            noise_scale: Gaussian noise std added to policy actions.
            mix_ratios: Dict with ratios for mixed mode. Default:
                {"deterministic": 0.4, "stochastic": 0.3, "ou": 0.2, "random": 0.1}
            ou_theta: OU process mean reversion rate.
            ou_sigma: OU process noise scale.
            seed: Random seed.
            
        Returns:
            TrajectoryDataset containing all collected data.
        """
        rng = np.random.default_rng(seed)
        
        # Default mix ratios
        if mix_ratios is None:
            if self.models:
                # mix_ratios = {"deterministic": 0.4, "stochastic": 0.3, "ou": 0.2, "random": 0.1}
                mix_ratios = {"ou": 1.0}
                # mix_ratios = {"ou": 0.7, "random": 0.3}
                # mix_ratios = {"deterministic": 1.0}
            else:
                # No policy available, use only random/OU
                mix_ratios = {"ou": 0.7, "random": 0.3}
        
        # Normalize ratios
        total = sum(mix_ratios.values())
        mix_ratios = {k: v / total for k, v in mix_ratios.items()}

        # Create environment to get observation space dimensions
        env, is_vec = self._make_env(seed)

        # Get actual observation space dimensions
        if is_vec:
            obs_dim = env.observation_space.shape[0]
        else:
            obs_dim = env.observation_space.shape[0]
        action_dim = 2  # Reacher action space

        print(f"Environment observation space: {obs_dim} dimensions")
        print(f"Action space: {action_dim} dimensions")

        # Pre-allocate arrays with correct observation dimension
        observations = np.zeros((n_trajectories, max_steps, obs_dim), dtype=np.float32)
        next_observations = np.zeros((n_trajectories, max_steps, obs_dim), dtype=np.float32)
        actions = np.zeros((n_trajectories, max_steps, 2), dtype=np.float32)
        rewards = np.zeros((n_trajectories, max_steps), dtype=np.float32)
        dones = np.zeros((n_trajectories, max_steps), dtype=bool)
        targets = np.zeros((n_trajectories, 2), dtype=np.float32)
        traj_modes = []  # Track which mode was used for each trajectory
        
        for i in tqdm(range(n_trajectories), desc="Collecting trajectories"):
            # Determine mode for this trajectory
            if mode == "mixed":
                traj_mode = rng.choice(
                    list(mix_ratios.keys()),
                    p=list(mix_ratios.values())
                )
            else:
                traj_mode = mode
            traj_modes.append(traj_mode)
            
            # Check if policy is needed but not available
            if traj_mode in ["deterministic", "stochastic"] and not self.models:
                traj_mode = "ou"  # Fallback to OU
            
            # Select model for policy-based modes
            model = None
            if traj_mode in ["deterministic", "stochastic"] and self.models:
                model = rng.choice(self.models)
            
            # Initialize OU noise if needed
            ou_noise = None
            if traj_mode == "ou":
                ou_noise = OUNoise(action_dim, theta=ou_theta, sigma=ou_sigma, rng=rng)
            
            # Reset environment
            if is_vec:
                obs = env.reset()
                obs_flat = obs[0]
            else:
                obs_flat, _ = env.reset()
            
            targets[i] = self.extract_target(obs_flat)
            
            for t in range(max_steps):
                observations[i, t] = obs_flat
                
                # Get action based on mode
                if traj_mode == "deterministic":
                    if is_vec:
                        action, _ = model.predict(obs, deterministic=True)
                        action_flat = action[0]
                    else:
                        action_flat, _ = model.predict(obs_flat, deterministic=True)
                        
                elif traj_mode == "stochastic":
                    if is_vec:
                        action, _ = model.predict(obs, deterministic=False)
                        action_flat = action[0]
                    else:
                        action_flat, _ = model.predict(obs_flat, deterministic=False)
                        
                elif traj_mode == "ou":
                    action_flat = ou_noise.sample()
                    
                else:  # random
                    action_flat = rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)
                
                # Add noise to policy actions
                if noise_scale > 0 and traj_mode in ["deterministic", "stochastic"]:
                    noise = rng.normal(0, noise_scale, size=action_flat.shape)
                    action_flat = np.clip(action_flat + noise, -1.0, 1.0).astype(np.float32)
                
                actions[i, t] = action_flat
                
                # Step
                if is_vec:
                    action = action_flat[np.newaxis, :]
                    obs, reward, done_vec, _ = env.step(action)
                    obs_flat = obs[0]
                    reward_scalar = reward[0]
                    done = done_vec[0]
                else:
                    obs_flat, reward_scalar, terminated, truncated, _ = env.step(action_flat)
                    done = terminated or truncated
                
                rewards[i, t] = reward_scalar
                dones[i, t] = done
                next_observations[i, t] = obs_flat
                
                if done:
                    # Pad remaining steps with last observation
                    observations[i, t+1:] = obs_flat
                    next_observations[i, t+1:] = obs_flat
                    break
        
        env.close()
        
        # Extract derived quantities
        angular_velocities = self.extract_angular_velocities(observations)
        joint_angles = self.extract_joint_angles(observations)
        
        # Count mode distribution
        mode_counts = {}
        for m in traj_modes:
            mode_counts[m] = mode_counts.get(m, 0) + 1
        
        metadata = {
            "n_trajectories": n_trajectories,
            "max_steps": max_steps,
            "mode": mode,
            "mix_ratios": mix_ratios if mode == "mixed" else None,
            "mode_counts": mode_counts,
            "noise_scale": noise_scale,
            "ou_theta": ou_theta,
            "ou_sigma": ou_sigma,
            "seed": seed,
            "checkpoints": self.checkpoints,
            "algorithm": self.algorithm,
            "vecnorm_path": self.vecnorm_path,
        }
        
        return TrajectoryDataset(
            observations=observations,
            next_observations=next_observations,
            actions=actions,
            rewards=rewards,
            angular_velocities=angular_velocities,
            joint_angles=joint_angles,
            dones=dones,
            targets=targets,
            metadata=metadata,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Collect trajectories for RNN and Offline RL training")
    
    parser.add_argument(
        "--checkpoints", type=str, nargs="*", default=None,
        help="Policy checkpoint path(s). Optional for random/OU modes."
    )
    parser.add_argument("--algorithm", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--vecnorm", type=str, default=None, help="VecNormalize path")
    parser.add_argument("--n_trajectories", type=int, default=5000)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument(
        "--mode", type=str, default="mixed",
        choices=["deterministic", "stochastic", "random", "ou", "mixed"]
    )
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--ou_theta", type=float, default=0.15, help="OU mean reversion rate")
    parser.add_argument("--ou_sigma", type=float, default=0.3, help="OU noise scale")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=str, default="data/trajectories/reacher_trajectories.pt"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print(f"Collecting {args.n_trajectories} trajectories")
    print(f"  Mode: {args.mode}")
    if args.checkpoints:
        print(f"  Checkpoints: {args.checkpoints}")
    else:
        print(f"  No checkpoints - using random/OU exploration")
    print(f"  OU params: theta={args.ou_theta}, sigma={args.ou_sigma}")
    print()
    
    collector = TrajectoryCollector(
        checkpoints=args.checkpoints,
        algorithm=args.algorithm,
        vecnorm_path=args.vecnorm,
    )
    
    dataset = collector.collect(
        n_trajectories=args.n_trajectories,
        max_steps=args.max_steps,
        mode=args.mode,
        noise_scale=args.noise_scale,
        ou_theta=args.ou_theta,
        ou_sigma=args.ou_sigma,
        seed=args.seed,
    )
    
    dataset.save(args.output)
    
    # Print summary
    print(f"\nDataset summary:")
    print(f"  Observations: {dataset.observations.shape}")
    print(f"  Next observations: {dataset.next_observations.shape}")
    print(f"  Actions: {dataset.actions.shape}")
    print(f"  Angular velocities: {dataset.angular_velocities.shape}")
    print(f"  Joint angles: {dataset.joint_angles.shape}")
    print(f"  Mode distribution: {dataset.metadata.get('mode_counts', {})}")
    print(f"  Mean episode reward: {dataset.rewards.sum(axis=1).mean():.2f}")
    print(f"  Mean episode length: {(~dataset.dones).sum(axis=1).mean() + 1:.1f}")


if __name__ == "__main__":
    main()