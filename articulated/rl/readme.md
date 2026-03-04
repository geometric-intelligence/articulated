Team RL – Baseline PPO Results (Raw Observations)
Overview

This experiment evaluates reinforcement learning performance on Reacher-v5 using raw joint observations (baseline).
The goal is to establish a strong PPO benchmark before integrating learned embeddings from Team Estimation.

Environment

Environment: Reacher-v5 (Gymnasium MuJoCo)
Episode length: 50 steps (TimeLimit truncated)
Reward structure: Negative by design (distance + control penalty)
Theoretical maximum reward: 0

Training : python -m articulated.rl.train --config articulated/configs/rl/baseline.yaml

Key parameters:

Algorithm: PPO (Stable-Baselines3)
Learning rate: 3e-4
n_steps: 2048
Batch size: 64
Clip range: 0.2
Total timesteps: 100,000
Evaluation frequency: 10,000 steps
Deterministic evaluation

Training Progress:

Initial performance (~20k steps):
Eval mean reward ≈ -38
Mid training (~60k steps):
Eval mean reward ≈ -52 → -39 range
Clear upward trend
Late training (~80k steps):
Eval mean reward ≈ -29.9
Final evaluation (100k steps):
    Mean reward: -11.64 ± 2.02
    Mean episode length: 50.0

Key Result:

After 100k timesteps, PPO achieved:
Final eval/mean_reward ≈ -11.6
Since Reacher rewards are negative and 0 is optimal, this indicates the arm is consistently reaching close to the target within 50 steps.

