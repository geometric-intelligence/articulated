#!/bin/bash

# Usage:
#   ./collect_dataset.sh                    # Full pipeline with baseline training
#   ./collect_dataset.sh --skip-training    # Skip training, use existing checkpoint
#   ./collect_dataset.sh --no-policy        # Pure OU/random collection (no policy)

set -e 

SEED=42
N_TRAJECTORIES=10000
MAX_STEPS=100

TRAIN_TIMESTEPS=200000
ALGORITHM="ppo"

CHECKPOINT_DIR="checkpoints/rl"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/baseline_for_collection"
VECNORM_PATH="${CHECKPOINT_PATH}_vecnormalize.pkl"
OUTPUT_PATH="data/trajectories/reacher_mixed_${N_TRAJECTORIES}.pt"

# OU noise parameters
OU_THETA=0.15
OU_SIGMA=0.3

SKIP_TRAINING=false
NO_POLICY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-training)
            SKIP_TRAINING=true
            shift
            ;;
        --no-policy)
            NO_POLICY=true
            shift
            ;;
        --n-trajectories)
            N_TRAJECTORIES="$2"
            OUTPUT_PATH="data/trajectories/reacher_mixed_${N_TRAJECTORIES}.pt"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --output)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "$(dirname ${OUTPUT_PATH})"

if [ "$NO_POLICY" = false ] && [ "$SKIP_TRAINING" = false ]; then
    echo "Training baseline PPO policy"
    echo "  Timesteps: ${TRAIN_TIMESTEPS}"
    echo "  Output: ${CHECKPOINT_PATH}.zip"
    echo ""
    
    cat > /tmp/baseline_config.yaml << EOF
seed: ${SEED}

agent:
  algorithm: "${ALGORITHM}"
  use_embedding: false
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  clip_range: 0.2
  device: "auto"
  tensorboard_log: "logs/rl"
  normalize_observations: true
  normalize_rewards: false
  clip_obs: 10.0

training:
  total_timesteps: ${TRAIN_TIMESTEPS}
  eval_freq: 50000
  save_path: "${CHECKPOINT_PATH}"
EOF

    python -m articulated.rl.train --config /tmp/baseline_config.yaml
    
    echo ""
    echo "Baseline training complete!"
    echo ""
fi

echo "Collecting trajectories"
echo "  N trajectories: ${N_TRAJECTORIES}"
echo "  Max steps: ${MAX_STEPS}"
echo "  Seed: ${SEED}"
echo "  Output: ${OUTPUT_PATH}"
echo ""

if [ "$NO_POLICY" = true ]; then
    echo "  Mode: OU + random (no policy)"
    echo ""
    
    python trajectory_collector.py \
        --n_trajectories ${N_TRAJECTORIES} \
        --max_steps ${MAX_STEPS} \
        --mode mixed \
        --ou_theta ${OU_THETA} \
        --ou_sigma ${OU_SIGMA} \
        --seed ${SEED} \
        --output ${OUTPUT_PATH}
else
    echo "  Mode: mixed (policy + OU + random)"
    echo "  Checkpoint: ${CHECKPOINT_PATH}.zip"
    echo ""
    
    if [ ! -f "${CHECKPOINT_PATH}.zip" ]; then
        echo "ERROR: Checkpoint not found at ${CHECKPOINT_PATH}.zip"
        echo "Run without --skip-training or use --no-policy"
        exit 1
    fi
    
    CMD="python trajectory_collector.py \
        --checkpoints ${CHECKPOINT_PATH}.zip \
        --algorithm ${ALGORITHM} \
        --n_trajectories ${N_TRAJECTORIES} \
        --max_steps ${MAX_STEPS} \
        --mode mixed \
        --ou_theta ${OU_THETA} \
        --ou_sigma ${OU_SIGMA} \
        --seed ${SEED} \
        --output ${OUTPUT_PATH}"
    
    if [ -f "${VECNORM_PATH}" ]; then
        CMD="${CMD} --vecnorm ${VECNORM_PATH}"
    fi
    
    eval ${CMD}
fi
