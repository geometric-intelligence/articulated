"""Environment wrappers for RL experiments.

Tasks:
1. Set up Reacher-v5 environment
2. Create wrapper that integrates embeddings from Team Estimation
3. Provide both raw and embedded observation modes
"""

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch


class ReacherWithEmbedding(gym.Wrapper):
    """Wrapper for Reacher-v5 that can use learned embeddings."""

    def __init__(
        self,
        embedding_model: Optional[Any] = None,
        use_embedding: bool = False,
        history_length: int = 10,
        render_mode: Optional[str] = None,
        device: str = "cpu",
    ):
        env = gym.make("Reacher-v5", render_mode=render_mode)
        super().__init__(env)

        self.embedding_model = embedding_model
        self.use_embedding = use_embedding
        self.history_length = int(history_length)
        self.device = torch.device(device)

        self._obs_history: list[np.ndarray] = []

        if self.use_embedding:
            if self.embedding_model is None:
                raise ValueError("use_embedding=True but embedding_model is None")

            # Team Estimation LightningModule exposes hidden_size
            embedding_dim = int(self.embedding_model.hidden_size)
            self.observation_space = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(embedding_dim,),
                dtype=np.float32,
            )

            # Ensure model is ready
            self.embedding_model.eval()
            self.embedding_model.to(self.device)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._obs_history = []
        if self.use_embedding:
            obs = self._get_embedded_observation(obs)
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.use_embedding:
            obs = self._get_embedded_observation(obs)
        return obs, reward, terminated, truncated, info

    def _extract_angular_velocities(self, obs: np.ndarray) -> np.ndarray:
        """Extract 2 joint velocities (qvel) from Reacher observation.

        Gymnasium Reacher observation contains qvel for the 2 joints.
        We slice robustly from the end: [..., qvel(2), fingertip_pos(2)] => qvel = obs[-4:-2]
        """
        obs = np.asarray(obs, dtype=np.float32).ravel()
        if obs.shape[0] < 8:
            raise ValueError(f"Unexpected Reacher obs shape {obs.shape}; cannot extract qvel.")
        qvel = obs[-4:-2].astype(np.float32)
        if qvel.shape != (2,):
            raise ValueError(f"Expected qvel shape (2,), got {qvel.shape}")
        return qvel

    def _qvel2_to_so3xso3_w6(self, qvel2: np.ndarray) -> np.ndarray:
        """Map Reacher's 2D joint velocity to 6D angular velocity for SO(3)xSO(3).

        Team Estimation expects 6D (3 for joint1 angular velocity, 3 for joint2).
        We embed each scalar velocity as rotation about z-axis: [0,0,qdot].
        """
        qdot1, qdot2 = float(qvel2[0]), float(qvel2[1])
        return np.array([0.0, 0.0, qdot1, 0.0, 0.0, qdot2], dtype=np.float32)

    @torch.no_grad()
    def _get_embedded_observation(self, raw_obs: np.ndarray) -> np.ndarray:
        """Convert raw observation to embedding using Team Estimation model."""
        if self.embedding_model is None:
            raise RuntimeError("use_embedding=True but embedding_model is None")

        qvel2 = self._extract_angular_velocities(raw_obs)   # (2,)
        w6 = self._qvel2_to_so3xso3_w6(qvel2)               # (6,)

        # history buffer
        self._obs_history.append(w6)
        if len(self._obs_history) > self.history_length:
            self._obs_history = self._obs_history[-self.history_length :]

        hist = np.stack(self._obs_history, axis=0).astype(np.float32)  # (k,6)

        # pad to fixed length
        if hist.shape[0] < self.history_length:
            pad_n = self.history_length - hist.shape[0]
            pad = np.repeat(hist[:1], repeats=pad_n, axis=0)
            hist = np.concatenate([pad, hist], axis=0)  # (T,6)

        x = torch.from_numpy(hist).unsqueeze(0).to(self.device)  # (1,T,6)

        # Team Estimation API: returns (batch, hidden_size)
        emb = self.embedding_model.get_embedding(x)
        emb_np = emb.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return emb_np
