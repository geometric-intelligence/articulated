"""RL agents for Reacher benchmark (PPO only).

Supports training with:
  - Raw observations (baseline)       use_embedding=False
  - Embedded observations (RNN h_t)   use_embedding=True

All fields present in baseline.yaml are accepted by RLAgent.__init__:
  algorithm, use_embedding, embedding_model_path, learning_rate, n_steps,
  batch_size, clip_range, device, tensorboard_log, normalize_observations,
  normalize_rewards, clip_obs, seed, history_length.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from articulated.estimation.model import StateEstimationModel
from articulated.rl.environment import ReacherWithEmbedding


class RLAgent:
    """PPO agent for Reacher benchmark.

    Supports raw observations (baseline) and RNN-embedded observations.
    Observation normalisation via VecNormalize is supported for the raw
    baseline (normalize_observations=True); it is disabled automatically
    for the embedded mode since the hidden state is already well-scaled.
    """

    def __init__(
        self,
        algorithm: str = "ppo",            # only PPO supported; kept for YAML compat
        use_embedding: bool = False,
        embedding_model_path: Optional[str] = None,
        learning_rate: float = 3e-4,
        seed: Optional[int] = None,
        history_length: int = 10,
        device: str = "cpu",
        n_steps: int = 2048,
        batch_size: int = 64,
        clip_range: float = 0.2,
        tensorboard_log: str = "logs/rl",
        normalize_observations: bool = False,
        normalize_rewards: bool = False,
        clip_obs: float = 10.0,
    ):
        """Initialise agent.

        Args:
            algorithm: Ignored (PPO always used). Kept for config compatibility.
            use_embedding: If True, use RNN hidden state as policy input.
            embedding_model_path: Path to .ckpt of trained StateEstimationModel.
                Required when use_embedding=True.
            learning_rate: PPO learning rate.
            seed: Random seed for reproducibility.
            history_length: Velocity history window fed to the RNN (embedded mode).
            device: Torch/SB3 device ("cpu", "cuda", "mps").
            n_steps: PPO rollout steps per env per update.
            batch_size: PPO minibatch size.
            clip_range: PPO clipping parameter epsilon.
            tensorboard_log: Directory for TensorBoard logs.
            normalize_observations: Wrap envs with VecNormalize obs normalisation.
                Applied only in raw mode (ignored when use_embedding=True).
            normalize_rewards: Wrap envs with VecNormalize reward normalisation.
            clip_obs: VecNormalize obs clipping value.
        """
        self.algorithm = "ppo"
        self.use_embedding = bool(use_embedding)
        self.embedding_model_path = embedding_model_path
        self.learning_rate = float(learning_rate)
        self.seed = seed
        self.history_length = int(history_length)
        self.device = device
        self.n_steps = int(n_steps)
        self.batch_size = int(batch_size)
        self.clip_range = float(clip_range)
        self.tensorboard_log = tensorboard_log
        self.normalize_observations = bool(normalize_observations) and not use_embedding
        self.normalize_rewards = bool(normalize_rewards)
        self.clip_obs = float(clip_obs)

        self.env: Optional[gym.Env] = None
        self.eval_env: Optional[gym.Env] = None
        self.model: Optional[PPO] = None
        self.embedding_model: Optional[StateEstimationModel] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Set up environments and PPO model."""
        # 1) Load embedding model if needed
        if self.use_embedding:
            if not self.embedding_model_path:
                raise ValueError(
                    "use_embedding=True but embedding_model_path is not set. "
                    "Train the estimation model first and point embedding_model_path "
                    "to its checkpoint."
                )
            self.embedding_model = StateEstimationModel.load_for_embedding(
                self.embedding_model_path
            )

        # 2) Build envs
        self.env = self._make_vec_env(training=True)
        self.eval_env = self._make_vec_env(training=False)

        # 3) PPO model
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            clip_range=self.clip_range,
            seed=self.seed,
            verbose=1,
            tensorboard_log=self.tensorboard_log,
            device=self.device,
        )

    def _make_single_env(self, render_mode: Optional[str] = None) -> gym.Env:
        """Create one (optionally rendered) wrapped Reacher env."""
        env = ReacherWithEmbedding(
            embedding_model=self.embedding_model,
            use_embedding=self.use_embedding,
            history_length=self.history_length,
            render_mode=render_mode,
            device=self.device,
        )
        return Monitor(env)

    def _make_vec_env(self, training: bool = True) -> DummyVecEnv | VecNormalize:
        """Build a (optionally normalised) vectorised environment."""
        vec = DummyVecEnv([lambda: self._make_single_env(render_mode=None)])
        if self.normalize_observations or self.normalize_rewards:
            vec = VecNormalize(
                vec,
                norm_obs=self.normalize_observations,
                norm_reward=self.normalize_rewards,
                clip_obs=self.clip_obs,
                training=training,   # stats only updated during training env
            )
        return vec

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------

    def train(
        self,
        total_timesteps: int = 500_000,
        eval_freq: int = 50_000,
        save_path: Optional[str] = None,
        tb_log_name: str = "ppo",
    ) -> dict:
        """Train the PPO agent.

        Args:
            total_timesteps: Total environment steps.
            eval_freq: Evaluate every this many steps.
            save_path: If set, save final model (and VecNormalize stats) here.
            tb_log_name: Run name shown in TensorBoard.

        Returns:
            Dict with training metadata.
        """
        if self.model is None:
            raise RuntimeError("Call setup() before train().")

        total_timesteps = int(total_timesteps)
        eval_freq = int(eval_freq)

        best_dir = None
        save_zip = None
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            save_zip = str(p.with_suffix("")) + ".zip"
            best_dir = str(p.parent)

        cb = EvalCallback(
            self.eval_env,
            best_model_save_path=best_dir,
            log_path=best_dir,
            eval_freq=eval_freq,
            n_eval_episodes=20,
            deterministic=True,
            render=False,
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            tb_log_name=tb_log_name,
        )

        if save_zip:
            self.model.save(save_zip)
            # Save VecNormalize stats alongside the model if applicable
            if isinstance(self.env, VecNormalize):
                stats_path = save_zip.replace(".zip", "_vecnorm.pkl")
                self.env.save(stats_path)
                print(f"VecNormalize stats saved to: {stats_path}")
            print(f"Model saved to: {save_zip}")

        return {
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "save_path": save_zip,
        }

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(self, n_episodes: int = 20) -> dict:
        """Evaluate the trained PPO agent.

        Args:
            n_episodes: Number of deterministic evaluation episodes.

        Returns:
            Dict with mean_reward, std_reward, mean_length.
        """
        if self.model is None:
            raise RuntimeError("Call setup() and train() before evaluate().")

        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=True,
        )

        # Measure episode lengths with deterministic rollout
        lengths = []
        for _ in range(n_episodes):
            obs = self.eval_env.reset()
            done = False
            steps = 0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, dones, _ = self.eval_env.step(action)
                done = bool(dones[0])
                steps += 1
            lengths.append(steps)

        return {
            "mean_reward": float(mean_reward),
            "std_reward": float(std_reward),
            "mean_length": float(np.mean(lengths)),
        }
        
# VecNormalize stats saved to: checkpoints/rl/baseline_ppo_vecnorm.pkl
# Model saved to: checkpoints/rl/baseline_ppo.zip

# ==================================================
# Final Evaluation
# ==================================================
# Mean reward: -3.80 +/- 1.53
# Mean episode length: 50.0