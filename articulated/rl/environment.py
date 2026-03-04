"""Environment wrappers for RL experiments.

Reacher-v5 observation layout (10-dim):
  [0:2]  cos(theta1), cos(theta2)
  [2:4]  sin(theta1), sin(theta2)
  [4:6]  target position (x, y)
  [6:8]  joint angular velocities qvel[0:2]   <-- used as RNN input
  [8:10] fingertip-to-target vector (x, y)

Two modes
---------
Raw (use_embedding=False):
    Passes the full 10-dim observation directly to the policy.

Embedded (use_embedding=True):
    Concatenates the GRU hidden state h_t (body-state representation)
    with the task-relevant raw features: target position [4:6] and
    fingertip-to-target vector [8:10].

    Final obs = [h_t (256,) | target_pos (2,) | fingertip_vec (2,)]
              = (hidden_size + 4,) dimensional vector.

    Rationale: h_t encodes joint configuration from velocity history.
    But the policy also needs to know WHERE the target is and how far
    the fingertip is from it — this info is not in the velocity signal.
"""

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch


class ReacherWithEmbedding(gym.Wrapper):
    """Reacher-v5 wrapper supporting raw or RNN-embedded observations."""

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

            embedding_dim = int(self.embedding_model.hidden_size)
            # obs = h_t + cos/sin joints (4) + target_pos (2) + fingertip_vec (2)
            total_dim = embedding_dim + 8
            self.observation_space = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(total_dim,),
                dtype=np.float32,
            )
            self.embedding_model.eval()
            self.embedding_model.to(self.device)

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_angular_velocities(self, obs: np.ndarray) -> np.ndarray:
        """Extract qvel [qdot1, qdot2] from obs[6:8]."""
        obs = np.asarray(obs, dtype=np.float32).ravel()
        if obs.shape[0] < 8:
            raise ValueError(f"Unexpected obs shape {obs.shape}")
        return obs[6:8].copy()  # (2,)

    def _extract_task_features(self, obs: np.ndarray) -> np.ndarray:
        """Extract task-relevant features not encoded in velocity signal.

        Returns:
            Array of shape (8,):
            [cos(θ1), sin(θ1), cos(θ2), sin(θ2),  -- joint angles
             target_x, target_y,                    -- target position
             finger_dx, finger_dy]                  -- fingertip-to-target
        """
        obs = np.asarray(obs, dtype=np.float32).ravel()
        joint_angles = obs[0:4]    # (4,) cos/sin of both joints
        target_pos = obs[4:6]      # (2,) target position
        fingertip_vec = obs[8:10]  # (2,) fingertip-to-target
        return np.concatenate([joint_angles, target_pos, fingertip_vec])  # (8,)

    @torch.no_grad()
    def _get_embedded_observation(self, raw_obs: np.ndarray) -> np.ndarray:
        """Build policy observation: [h_t | target_pos | fingertip_vec].

        Args:
            raw_obs: Raw Reacher-v5 observation, shape (10,).

        Returns:
            Concatenated observation of shape (hidden_size + 4,).
        """
        qvel = self._extract_angular_velocities(raw_obs)  # (2,)
        task_feats = self._extract_task_features(raw_obs)  # (8,)

        # Update rolling buffer
        self._obs_history.append(qvel)
        if len(self._obs_history) > self.history_length:
            self._obs_history = self._obs_history[-self.history_length:]

        # Stack and left-pad
        hist = np.stack(self._obs_history, axis=0).astype(np.float32)  # (k, 2)
        if hist.shape[0] < self.history_length:
            pad_n = self.history_length - hist.shape[0]
            pad = np.repeat(hist[:1], repeats=pad_n, axis=0)
            hist = np.concatenate([pad, hist], axis=0)                  # (T, 2)

        # (1, T, 2) → GRU → (1, hidden_size)
        x = torch.from_numpy(hist).unsqueeze(0).to(self.device)
        emb = self.embedding_model.get_embedding(x)                    # (1, hidden_size)
        emb_np = emb.squeeze(0).cpu().numpy().astype(np.float32)       # (hidden_size,)

        # Concatenate: [h_t | cos/sin joints | target_pos | fingertip_vec]
        return np.concatenate([emb_np, task_feats])                    # (hidden_size+8,)