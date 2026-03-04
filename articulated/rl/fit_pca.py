"""Fit PCA on GRU embeddings and save for use in RL environment.

Usage:
    python fit_pca.py \
        --checkpoint checkpoints/estimation_gru/best.ckpt \
        --n_components 32 \
        --out checkpoints/estimation_gru/pca.pkl
"""

import argparse
import pickle
import numpy as np
import torch
from sklearn.decomposition import PCA

from articulated.estimation.model import StateEstimationModel
from articulated.estimation.datamodule import EstimationDataModule


def fit_pca(checkpoint_path: str, n_components: int, out_path: str):
    # Load model
    print(f"Loading model from {checkpoint_path}...")
    model = StateEstimationModel.load_for_embedding(checkpoint_path)
    model.eval()

    # Generate random velocity sequences to collect embeddings
    print("Generating embeddings...")
    dm = EstimationDataModule(
        manifold="so2",
        batch_size=256,
        seq_length=50,
        n_trajectories_train=2000,
        n_trajectories_val=100,
        provide_init_pos=True,
        seed=0,
    )
    dm.setup()

    embeddings = []
    with torch.no_grad():
        for batch in dm.train_dataloader():
            velocities = batch[0]           # (B, T, 2)
            emb = model.get_embedding(velocities)  # (B, 256)
            embeddings.append(emb.cpu().numpy())
        for batch in dm.val_dataloader():
            velocities = batch[0]
            emb = model.get_embedding(velocities)
            embeddings.append(emb.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)  # (N, 256)
    print(f"Collected {embeddings.shape[0]} embeddings of dim {embeddings.shape[1]}")

    # Fit PCA
    print(f"Fitting PCA with {n_components} components...")
    pca = PCA(n_components=n_components, whiten=True)  # whiten=True normalises variance
    pca.fit(embeddings)

    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"Explained variance with {n_components} components: {explained:.3f}")

    # Save
    with open(out_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"PCA saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n_components", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    fit_pca(args.checkpoint, args.n_components, args.out)


if __name__ == "__main__":
    main()