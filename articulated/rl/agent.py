"""RL agents for Reacher benchmark.

Tasks:
1. Set up RL training with stable-baselines3
2. Implement training loop
3. Compare raw vs embedded observations
"""

from typing import Optional

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class RLAgent:
    """RL agent for Reacher benchmark.

    Supports training with:
    - Raw observations (baseline)
    - Embedded observations (from Team Estimation)
    """

    def __init__(
        self,
        algorithm: str = "ppo",
        use_embedding: bool = False,
        embedding_model_path: Optional[str] = None,
        learning_rate: float = 3e-4,
        seed: Optional[int] = None,
        # PPO/SAC hyperparameters
        n_steps: int = 2048,
        batch_size: int = 64,
        clip_range: float = 0.2,
        device: str = "auto",
        tensorboard_log: Optional[str] = None,
        # VecNormalize parameters
        normalize_observations: bool = True,
        normalize_rewards: bool = False,
        clip_obs: float = 10.0,
    ):
        """Initialize the RL agent.

        Args:
            algorithm: RL algorithm ('ppo' or 'sac').
            use_embedding: Whether to use embeddings.
            embedding_model_path: Path to Team Estimation's checkpoint.
            learning_rate: Learning rate.
            seed: Random seed.
            n_steps: Number of steps per rollout (PPO).
            batch_size: Batch size for training.
            clip_range: PPO clipping parameter.
            device: Torch device.
            tensorboard_log: Tensorboard log directory.
            normalize_observations: Whether to normalize observations.
            normalize_rewards: Whether to normalize rewards.
            clip_obs: Observation clipping value.
        """
        self.algorithm = algorithm
        self.use_embedding = use_embedding
        self.embedding_model_path = embedding_model_path
        self.learning_rate = learning_rate
        self.seed = seed

        # PPO/SAC hyperparameters
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.clip_range = clip_range
        self.device = device
        self.tensorboard_log = tensorboard_log

        # VecNormalize parameters
        self.normalize_observations = normalize_observations
        self.normalize_rewards = normalize_rewards
        self.clip_obs = clip_obs

        self.env: Optional[gym.Env] = None
        self.model: Optional[PPO | SAC] = None
        self.vecnormalize_path: Optional[str] = None

    def setup(self) -> None:
        """Set up the environment and model.

        1. Load embedding model if use_embedding is True
        2. Create appropriate environment wrapper
        3. Initialize RL algorithm (PPO or SAC)
        """
        # TODO: Implement embedding model loading when use_embedding is True
        if self.use_embedding:
            raise NotImplementedError("Embedding-based training not yet implemented")

        # Create environment
        def make_env():
            return gym.make("Reacher-v5")

        # Wrap in vectorized environment
        self.env = DummyVecEnv([make_env])

        # Apply normalization if requested
        if self.normalize_observations:
            self.env = VecNormalize(
                self.env,
                norm_obs=True,
                norm_reward=self.normalize_rewards,
                clip_obs=self.clip_obs,
            )

        # Set seed
        if self.seed is not None:
            self.env.seed(self.seed)

        # Initialize RL algorithm
        if self.algorithm == "ppo":
            self.model = PPO(
                policy="MlpPolicy",
                env=self.env,
                learning_rate=self.learning_rate,
                n_steps=self.n_steps,
                batch_size=self.batch_size,
                clip_range=self.clip_range,
                device=self.device,
                tensorboard_log=self.tensorboard_log,
                seed=self.seed,
                verbose=1,
            )
        elif self.algorithm == "sac":
            self.model = SAC(
                policy="MlpPolicy",
                env=self.env,
                learning_rate=self.learning_rate,
                batch_size=self.batch_size,
                device=self.device,
                tensorboard_log=self.tensorboard_log,
                seed=self.seed,
                verbose=1,
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

    def train(
        self,
        total_timesteps: int = 100_000,
        eval_freq: int = 10_000,
        save_path: Optional[str] = None,
    ) -> dict:
        """Train the RL agent.

        1. Set up evaluation callback
        2. Call model.learn()
        3. Save trained model

        Args:
            total_timesteps: Total training timesteps.
            eval_freq: Evaluation frequency.
            save_path: Path to save the trained model.

        Returns:
            Training statistics.
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        # Set up evaluation callback
        eval_env = DummyVecEnv([lambda: gym.make("Reacher-v5")])
        if self.normalize_observations and isinstance(self.env, VecNormalize):
            eval_env = VecNormalize(
                eval_env,
                norm_obs=True,
                norm_reward=False,
                clip_obs=self.clip_obs,
                training=False,
            )

        callback = None
        if eval_freq > 0:
            callback = EvalCallback(
                eval_env,
                best_model_save_path=save_path,
                log_path=save_path,
                eval_freq=eval_freq,
                deterministic=True,
                render=False,
            )

        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
        )

        # Save the trained model
        if save_path:
            self.model.save(save_path)
            print(f"Model saved to {save_path}")

            # Save VecNormalize stats if used
            if isinstance(self.env, VecNormalize):
                vecnorm_path = f"{save_path}_vecnormalize.pkl"
                self.env.save(vecnorm_path)
                self.vecnormalize_path = vecnorm_path
                print(f"VecNormalize stats saved to {vecnorm_path}")

        return {"total_timesteps": total_timesteps}

    def evaluate(self, n_episodes: int = 10) -> dict:
        """Evaluate the trained agent.

        1. Run n_episodes with deterministic policy
        2. Compute mean reward and episode length

        Args:
            n_episodes: Number of evaluation episodes.

        Returns:
            Evaluation metrics.
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        # Create evaluation environment
        eval_env = gym.make("Reacher-v5")

        episode_rewards = []
        episode_lengths = []

        for _ in range(n_episodes):
            obs, _ = eval_env.reset()
            done = False
            episode_reward = 0.0
            episode_length = 0

            while not done:
                # Use deterministic policy
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

        eval_env.close()

        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "std_length": np.std(episode_lengths),
        }
