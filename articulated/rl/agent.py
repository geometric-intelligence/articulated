"""
RL agents for Reacher benchmark (PPO only).

Supports training with:
- Raw observations (baseline)
- Embedded observations (from Team Estimation)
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
from stable_baselines3.common.vec_env import DummyVecEnv

from articulated.estimation.model import StateEstimationModel
from articulated.rl.environment import ReacherWithEmbedding


class RLAgent:
    """PPO agent for Reacher benchmark."""

    def __init__(
        self,
        algorithm: str = "ppo",  # accepted for config-compatibility; PPO is enforced
        use_embedding: bool = False,
        embedding_model_path: Optional[str] = None,
        learning_rate: float = 3e-4,
        seed: Optional[int] = None,
        history_length: int = 10,
        device: str = "cpu",
        n_steps: int = 2048,
        batch_size: int = 64,
    ):
        self.algorithm = "ppo"  # force PPO
        self.use_embedding = bool(use_embedding)
        self.embedding_model_path = embedding_model_path
        self.learning_rate = float(learning_rate)
        self.seed = seed
        self.history_length = int(history_length)
        self.device = device
        self.n_steps = int(n_steps)
        self.batch_size = int(batch_size)

        self.env: Optional[gym.Env] = None
        self.eval_env: Optional[gym.Env] = None
        self.model: Optional[PPO] = None
        self.embedding_model = None

    def setup(self) -> None:
        """Set up the environment and PPO model."""
        # 1) Load embedding model if needed
        if self.use_embedding:
            if not self.embedding_model_path:
                raise ValueError("use_embedding=True but embedding_model_path is None")
            self.embedding_model = StateEstimationModel.load_for_embedding(
                self.embedding_model_path
            )
            # Move to device if possible (LightningModule supports .to)
            try:
                self.embedding_model.to(self.device)
            except Exception:
                pass

        # 2) Create envs
        def make_env(render_mode=None):
            env = ReacherWithEmbedding(
                embedding_model=self.embedding_model,
                use_embedding=self.use_embedding,
                history_length=self.history_length,
                render_mode=render_mode,
                device=self.device,
            )
            env = Monitor(env)
            return env

        self.env = DummyVecEnv([lambda: make_env(render_mode=None)])
        self.eval_env = DummyVecEnv([lambda: make_env(render_mode=None)])

        # 3) Create PPO model
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.learning_rate,
            seed=self.seed,
            verbose=1,
            tensorboard_log="logs/rl",   # <-- ADD THIS
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            device=self.device,
        )


    def train(
        self,
        total_timesteps: int = 100_000,
        eval_freq: int = 10_000,
        save_path: Optional[str] = None,
    ) -> dict:
        """Train the PPO agent."""
        if self.model is None or self.env is None or self.eval_env is None:
            raise RuntimeError("Call setup() before train().")

        total_timesteps = int(total_timesteps)
        eval_freq = int(eval_freq)

        # set up save paths
        save_zip = None
        best_dir = None
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            save_zip = str(p.with_suffix(".zip")) if p.suffix != ".zip" else str(p)
            best_dir = str(p.parent)

        cb = EvalCallback(
            self.eval_env,
            best_model_save_path=best_dir,  # saves best_model.zip in this dir
            log_path=None,
            eval_freq=eval_freq,
            n_eval_episodes=20,
            deterministic=True,
            render=False,
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            tb_log_name="baseline",   # <-- ADD (name shows up in TensorBoard)
        )


        if save_zip:
            self.model.save(save_zip)

        return {
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "save_path": save_zip,
        }

    def evaluate(self, n_episodes: int = 10) -> dict:
        """Evaluate the trained PPO agent."""
        if self.model is None or self.eval_env is None:
            raise RuntimeError("Call setup() and train() before evaluate().")

        n_episodes = int(n_episodes)
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=True,
        )

        # mean episode length (deterministic rollout)
        lengths = []
        for _ in range(n_episodes):
            obs = self.eval_env.reset()
            done = False
            steps = 0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, dones, infos = self.eval_env.step(action)
                done = bool(dones[0])
                steps += 1
            lengths.append(steps)

        return {
            "mean_reward": float(mean_reward),
            "std_reward": float(std_reward),
            "mean_length": float(np.mean(lengths)),
        }
