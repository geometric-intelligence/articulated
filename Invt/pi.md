# Reacher Pipeline


## Quick Start

### 1. Collect Trajectory Data

```bash
# Option A: Full pipeline (train PPO + collect)
./collect_dataset.sh

# Option B: Skip PPO training (use existing checkpoint)
./collect_dataset.sh --skip-training

# Option C: Pure OU exploration (no policy needed)
python trajectory_collector.py \
    --mode ou \
    --n_trajectories 10000 \
    --output data/trajectories/reacher_ou_10000.pt
```

**Data mixing options** (edit `trajectory_collector.py` line ~320):
- `{"deterministic": 1.0}` — Pure expert 
- `{"ou": 1.0}` — Pure OU (broad coverage)
- `{"deterministic": 0.7, "stochastic": 0.2, "ou": 0.1}` — Mixed

### 2. Train RNN/GRU

```bash
python train_reacher_rnn.py \
    --data_path data/trajectories/reacher_deterministic_10000.pt \
    --model_type gru \
    --hidden_size 128 \
    --epochs 100 \
    --num_workers 0
```

Output: `logs/reacher_estimation/gru/final_model.ckpt`

### 3. Analyze Representations (PCA)

```bash
# Static plots
python analyze_reacher_representation.py \
    logs/reacher_estimation/gru/final_model.ckpt \
    --data_path data/trajectories/reacher_deterministic_10000.pt

# Interactive 3D visualization
python visualize_3d_pca.py \
    logs/reacher_estimation/gru/final_model.ckpt \
    --data_path data/trajectories/reacher_deterministic_10000.pt
```

Output: 
- `representation_analysis.png` — PCA, tuning curves
- `interactive_3d_pca.html` — Rotatable 3D plot (open in browser)

### 4. Offline RL Comparison

```bash
python train_offline_rl.py \
    --mode both \
    --data_path data/trajectories/reacher_deterministic_10000.pt \
    --rnn_checkpoint logs/reacher_estimation/gru/final_model.ckpt \
    --algorithm cql \
    --n_steps 50000
```

Compares:
- **Baseline**: Raw observations (10D)
- **Embedding**: GRU hidden states (128D)

Output: `logs/offline_rl/results.txt`

---

## File Structure

```
articulated
├── /invt/trajectory_collector.py    # Data collection
├── /invt/collect_dataset.sh         # Collection script
├── /invt/reacher_datamodule.py      # PyTorch Lightning DataModule
├── /invt/reacher_model.py           # GRU/RNN/LSTM models
├── /invt/train_reacher_rnn.py       # RNN training
├── /invt/analyze_reacher_representation.py  # PCA analysis
├── /invt/visualize_3d_pca.py        # Interactive 3D plots
├── /invt/train_offline_rl.py        # Offline RL (CQL/IQL)
└── /data/trajectories/         # Collected datasets
```

---

## Requirements

```bash
pip install torch lightning gymnasium stable-baselines3 d3rlpy scikit-learn plotly
```