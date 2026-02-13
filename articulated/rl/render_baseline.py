import gymnasium as gym
import imageio
import numpy as np

OUTFILE = "random_smooth_10s.mp4"
FPS = 30
SECONDS = 10
N_FRAMES = FPS * SECONDS
ALPHA = 0.9  # higher = smoother

env = gym.make("Reacher-v5", render_mode="rgb_array")
obs, _ = env.reset()
frames = []

a = np.zeros(env.action_space.shape, dtype=np.float32)

for _ in range(N_FRAMES):
    frames.append(env.render())

    a_new = env.action_space.sample().astype(np.float32)
    a = ALPHA * a + (1 - ALPHA) * a_new
    a = np.clip(a, env.action_space.low, env.action_space.high)

    obs, reward, terminated, truncated, _ = env.step(a)

    if terminated or truncated:
        obs, _ = env.reset()
        a[:] = 0

env.close()
imageio.mimsave(OUTFILE, frames, fps=FPS)
print(f"Saved video to {OUTFILE}")
