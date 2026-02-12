"""Offline RL training for Reacher with raw obs vs RNN embeddings.

Compares:
1. Baseline: raw observations (10D)
2. Embedding: GRU hidden states (128D)

Uses the same trajectory dataset for fair comparison.

Usage:
    # Train baseline (raw observations)
    python train_offline_rl.py --mode baseline
    
    # Train with embeddings
    python train_offline_rl.py --mode embedding --rnn_checkpoint logs/reacher_estimation/gru/final_model.ckpt
    
    # Both
    python train_offline_rl.py --mode both --rnn_checkpoint logs/reacher_estimation/gru/final_model.ckpt
"""

import argparse
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch

try:
    import d3rlpy
    from d3rlpy.dataset import MDPDataset
    from d3rlpy.algos import CQLConfig, IQLConfig, TD3PlusBCConfig
except ImportError:
    raise ImportError("d3rlpy not installed. Run: pip install d3rlpy")

from trajectory_collector import TrajectoryDataset
from reacher_model import ReacherStateEstimationModel


def compute_embeddings(
    model: ReacherStateEstimationModel,
    angular_velocities: np.ndarray,
    joint_angles: np.ndarray,
    n_place_cells: int = 64,
    place_cell_std: float = 0.3,
) -> np.ndarray:
    """Compute GRU embeddings for all trajectories.
    
    Args:
        model: Trained RNN model
        angular_velocities: (N, T, 2)
        joint_angles: (N, T, 2)
        n_place_cells: Number of place cells for init encoding
        place_cell_std: Place cell width
        
    Returns:
        embeddings: (N, T, hidden_size)
    """
    n_per_joint = n_place_cells // 2
    centers = np.linspace(-np.pi, np.pi, n_per_joint, endpoint=False)
    kappa = 1.0 / (place_cell_std ** 2)
    
    def compute_init_pc(angles):
        theta1, theta2 = angles[:, 0:1], angles[:, 1:2]
        
        diff1 = theta1 - centers
        logits1 = kappa * np.cos(diff1)
        logits1 -= logits1.max(axis=1, keepdims=True)
        pc1 = np.exp(logits1) / np.exp(logits1).sum(axis=1, keepdims=True)
        
        diff2 = theta2 - centers
        logits2 = kappa * np.cos(diff2)
        logits2 -= logits2.max(axis=1, keepdims=True)
        pc2 = np.exp(logits2) / np.exp(logits2).sum(axis=1, keepdims=True)
        
        return np.concatenate([pc1, pc2], axis=1).astype(np.float32)
    
    init_angles = joint_angles[:, 0, :]
    init_pcs = compute_init_pc(init_angles)
    
    with torch.no_grad():
        vel_tensor = torch.from_numpy(angular_velocities).float()
        init_pc_tensor = torch.from_numpy(init_pcs).float()
        hidden_states = model.get_hidden_states(vel_tensor, init_pc_tensor)
    
    return hidden_states.numpy()


def create_mdp_dataset(
    dataset: TrajectoryDataset,
    use_embeddings: bool = False,
    embeddings: Optional[np.ndarray] = None,
) -> tuple[MDPDataset, dict]:
    """Create d3rlpy MDPDataset from trajectory data.

    Args:
        dataset: TrajectoryDataset
        use_embeddings: Whether to use embeddings as observations
        embeddings: (N, T, embed_dim) if use_embeddings=True

    Returns:
        (MDPDataset, info_dict) where info_dict contains dataset metadata
    """
    n_traj, seq_len = dataset.observations.shape[:2]

    if use_embeddings:
        if embeddings is None:
            raise ValueError("embeddings required when use_embeddings=True")

        obs_dim = embeddings.shape[-1]

        # Create next_embeddings by shifting
        next_embeddings = np.zeros_like(embeddings)
        next_embeddings[:, :-1] = embeddings[:, 1:]
        next_embeddings[:, -1] = embeddings[:, -1]  # Last step: repeat

        observations = embeddings.reshape(-1, obs_dim)
        next_observations = next_embeddings.reshape(-1, obs_dim)
    else:
        obs_dim = dataset.observations.shape[-1]
        observations = dataset.observations.reshape(-1, obs_dim)
        next_observations = dataset.next_observations.reshape(-1, obs_dim)

    actions = dataset.actions.reshape(-1, 2)
    rewards = dataset.rewards.reshape(-1)
    terminals = dataset.dones.reshape(-1).astype(np.float32)

    # Store metadata
    info = {
        'n_transitions': observations.shape[0],
        'obs_dim': obs_dim,
        'action_dim': actions.shape[1],
        'n_trajectories': n_traj,
        'seq_len': seq_len,
    }

    # d3rlpy expects specific format
    mdp_dataset = MDPDataset(
        observations=observations.astype(np.float32),
        actions=actions.astype(np.float32),
        rewards=rewards.astype(np.float32),
        terminals=terminals,
    )

    return mdp_dataset, info


def evaluate_policy(model, env, n_episodes: int = 20, use_embedding: bool = False,
                    rnn_model: Optional[ReacherStateEstimationModel] = None) -> dict:
    """Evaluate trained offline RL policy.
    
    Args:
        model: Trained d3rlpy model
        env: Gym environment
        n_episodes: Number of evaluation episodes
        use_embedding: Whether policy expects embeddings
        rnn_model: RNN model for computing embeddings (required if use_embedding=True)
        
    Returns:
        dict with mean_reward, std_reward, mean_length
    """
    rewards_list = []
    lengths_list = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        length = 0
        
        # For embedding mode, we need to track history
        if use_embedding and rnn_model is not None:
            obs_history = []
            hidden = None
        
        while not done:
            if use_embedding and rnn_model is not None:
                # Extract angular velocities and accumulate
                ang_vel = obs[6:8]
                obs_history.append(ang_vel)
                
                # Get embedding from RNN
                vel_seq = np.array(obs_history)[np.newaxis, :, :]  # (1, t, 2)
                vel_tensor = torch.from_numpy(vel_seq).float()
                
                with torch.no_grad():
                    _, hidden_states = rnn_model(vel_tensor)
                    embedding = hidden_states[0, -1, :].numpy()  # Last timestep
                
                action = model.predict(embedding[np.newaxis, :])[0]
            else:
                action = model.predict(obs[np.newaxis, :])[0]
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            length += 1
        
        rewards_list.append(total_reward)
        lengths_list.append(length)
    
    return {
        "mean_reward": np.mean(rewards_list),
        "std_reward": np.std(rewards_list),
        "mean_length": np.mean(lengths_list),
    }


def train_offline_rl(
    dataset: MDPDataset,
    algorithm: str = "cql",
    n_steps: int = 100000,
    output_dir: str = "logs/offline_rl",
    name: str = "model",
    seed: int = 42,
) -> d3rlpy.algos.QLearningAlgoBase:
    """Train offline RL algorithm.
    
    Args:
        dataset: MDPDataset
        algorithm: "cql", "iql", or "td3bc"
        n_steps: Training steps
        output_dir: Output directory
        name: Model name
        seed: Random seed
        
    Returns:
        Trained model
    """
    output_path = Path(output_dir) / name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Configure algorithm
    if algorithm == "cql":
        config = CQLConfig(
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            batch_size=256,
        )
    elif algorithm == "iql":
        config = IQLConfig(
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            batch_size=256,
            expectile=0.7,
        )
    elif algorithm == "td3bc":
        config = TD3PlusBCConfig(
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            batch_size=256,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    model = config.create(device="cpu")
    
    # Train
    model.fit(
        dataset,
        n_steps=n_steps,
        n_steps_per_epoch=1000,
        save_interval=10,
        logger_adapter=d3rlpy.logging.FileAdapterFactory(root_dir=str(output_path)),
        show_progress=True,
    )
    
    # Save final model
    model.save(str(output_path / "final_model.d3"))
    
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Offline RL for Reacher")
    
    # Data
    parser.add_argument(
        "--data_path", type=str,
        default="data/trajectories/reacher_mixed_10000.pt",
        help="Path to trajectory dataset"
    )
    parser.add_argument(
        "--rnn_checkpoint", type=str, default=None,
        help="Path to trained RNN checkpoint (required for embedding mode)"
    )
    
    # Mode
    parser.add_argument(
        "--mode", type=str, default="both",
        choices=["baseline", "embedding", "both"],
        help="Training mode"
    )
    
    # Algorithm
    parser.add_argument(
        "--algorithm", type=str, default="cql",
        choices=["cql", "iql", "td3bc"],
        help="Offline RL algorithm"
    )
    
    # Training
    parser.add_argument("--n_steps", type=int, default=50000, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eval_episodes", type=int, default=20, help="Evaluation episodes")
    
    # Output
    parser.add_argument(
        "--output_dir", type=str, default="logs/offline_rl",
        help="Output directory"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("=" * 60)
    print("Offline RL Training for Reacher")
    print("=" * 60)
    print(f"Data: {args.data_path}")
    print(f"Mode: {args.mode}")
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Steps: {args.n_steps}")
    print("=" * 60)
    print()
    
    # Load trajectory dataset
    print("Loading trajectory dataset...")
    dataset = TrajectoryDataset.load(args.data_path)
    print(f"  Loaded {dataset.observations.shape[0]} trajectories")
    
    # Load RNN if needed
    rnn_model = None
    embeddings = None
    if args.mode in ["embedding", "both"]:
        if args.rnn_checkpoint is None:
            raise ValueError("--rnn_checkpoint required for embedding mode")
        
        print(f"Loading RNN model from {args.rnn_checkpoint}...")
        rnn_model = ReacherStateEstimationModel.load_from_checkpoint(
            args.rnn_checkpoint, map_location="cpu"
        )
        rnn_model.eval()
        
        print("Computing embeddings...")
        embeddings = compute_embeddings(
            rnn_model,
            dataset.angular_velocities,
            dataset.joint_angles,
        )
        print(f"  Embeddings shape: {embeddings.shape}")
    
    results = {}
    
    # Train baseline
    if args.mode in ["baseline", "both"]:
        print("\n" + "=" * 40)
        print("Training BASELINE (raw observations)")
        print("=" * 40)
        
        mdp_baseline, baseline_info = create_mdp_dataset(dataset, use_embeddings=False)
        print(f"  Dataset: {baseline_info['n_transitions']} transitions")
        print(f"  Obs dim: {baseline_info['obs_dim']}")
        
        model_baseline = train_offline_rl(
            mdp_baseline,
            algorithm=args.algorithm,
            n_steps=args.n_steps,
            output_dir=args.output_dir,
            name=f"baseline_{args.algorithm}",
            seed=args.seed,
        )
        
        # Evaluate
        print("\nEvaluating baseline...")
        env = gym.make("Reacher-v5")
        results["baseline"] = evaluate_policy(
            model_baseline, env, n_episodes=args.eval_episodes,
            use_embedding=False
        )
        env.close()
        print(f"  Mean reward: {results['baseline']['mean_reward']:.2f} +/- {results['baseline']['std_reward']:.2f}")
    
    # Train with embeddings
    if args.mode in ["embedding", "both"]:
        print("\n" + "=" * 40)
        print("Training EMBEDDING (RNN hidden states)")
        print("=" * 40)
        
        mdp_embedding, embedding_info = create_mdp_dataset(dataset, use_embeddings=True, embeddings=embeddings)
        print(f"  Dataset: {embedding_info['n_transitions']} transitions")
        print(f"  Obs dim: {embedding_info['obs_dim']}")
        
        model_embedding = train_offline_rl(
            mdp_embedding,
            algorithm=args.algorithm,
            n_steps=args.n_steps,
            output_dir=args.output_dir,
            name=f"embedding_{args.algorithm}",
            seed=args.seed,
        )
        
        # Evaluate
        print("\nEvaluating embedding model...")
        env = gym.make("Reacher-v5")
        results["embedding"] = evaluate_policy(
            model_embedding, env, n_episodes=args.eval_episodes,
            use_embedding=True, rnn_model=rnn_model
        )
        env.close()
        print(f"  Mean reward: {results['embedding']['mean_reward']:.2f} +/- {results['embedding']['std_reward']:.2f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for name, res in results.items():
        print(f"{name.upper():12s}: reward = {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}, length = {res['mean_length']:.1f}")
    
    # Save results
    results_path = Path(args.output_dir) / "results.txt"
    with open(results_path, "w") as f:
        f.write(f"Offline RL Results\n")
        f.write(f"=" * 40 + "\n")
        f.write(f"Algorithm: {args.algorithm.upper()}\n")
        f.write(f"Training steps: {args.n_steps}\n")
        f.write(f"Dataset: {args.data_path}\n\n")
        for name, res in results.items():
            f.write(f"{name.upper()}:\n")
            f.write(f"  Mean reward: {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}\n")
            f.write(f"  Mean length: {res['mean_length']:.1f}\n\n")
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
