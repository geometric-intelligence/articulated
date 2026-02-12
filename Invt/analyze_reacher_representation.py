"""Analyze learned representations from trained Reacher state estimation model.

Generates comprehensive PCA visualizations and tuning curve plots.

Usage:
    python analyze_reacher_representation.py logs/reacher_estimation/gru/final_model.ckpt
    python analyze_reacher_representation.py path/to/checkpoint.ckpt --n_traj 500
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA

from reacher_model import ReacherStateEstimationModel
from trajectory_collector import TrajectoryDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Reacher learned representations")
    parser.add_argument("checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument(
        "--data_path", type=str,
        default="data/trajectories/reacher_mixed_10000.pt",
        help="Path to trajectory dataset"
    )
    parser.add_argument("--n_traj", type=int, default=500, help="Number of trajectories to analyze")
    parser.add_argument("--output", type=str, default=None, help="Output path (default: next to ckpt)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def find_selective_neurons(hidden_flat: np.ndarray, variable: np.ndarray, top_k: int = 3):
    """Find neurons most correlated with a variable."""
    correlations = []
    for i in range(hidden_flat.shape[1]):
        corr = np.corrcoef(hidden_flat[:, i], variable)[0, 1]
        correlations.append(np.abs(corr) if not np.isnan(corr) else 0.0)
    correlations = np.array(correlations)
    top_idx = np.argsort(correlations)[::-1][:top_k]
    return top_idx, correlations[top_idx]


def plot_tuning_curve(ax, activations, angles, title, xlabel, color):
    """Plot binned tuning curve with scatter and confidence band."""
    n_bins = 50
    bins = np.linspace(angles.min(), angles.max(), n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_means = np.zeros(n_bins)
    bin_stds = np.zeros(n_bins)
    
    for b in range(n_bins):
        mask = (angles >= bins[b]) & (angles < bins[b + 1])
        if mask.sum() > 0:
            bin_means[b] = activations[mask].mean()
            bin_stds[b] = activations[mask].std()
    
    ax.fill_between(
        bin_centers, bin_means - bin_stds, bin_means + bin_stds,
        alpha=0.2, color=color
    )
    ax.plot(bin_centers, bin_means, "-", linewidth=2, color=color)
    
    # Subsample scatter
    n_show = min(2000, len(angles))
    idx = np.random.default_rng(0).choice(len(angles), n_show, replace=False)
    ax.scatter(angles[idx], activations[idx], s=1, alpha=0.08, color="gray")
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Activation")
    ax.set_title(title)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    
    print(f"Loading checkpoint: {args.checkpoint}")
    model = ReacherStateEstimationModel.load_from_checkpoint(
        args.checkpoint, map_location="cpu"
    )
    model.eval()
    hidden_size = model.hidden_size
    
    print(f"Loading data: {args.data_path}")
    dataset = TrajectoryDataset.load(args.data_path)
    
    n_traj = min(args.n_traj, dataset.observations.shape[0])
    angular_velocities = dataset.angular_velocities[:n_traj]  # (N, T, 2)
    joint_angles = dataset.joint_angles[:n_traj]              # (N, T, 2)
    seq_len = angular_velocities.shape[1]
    
    # Compute initial place cells for model
    # Simple approximation: uniform place cells
    n_place_cells = model.output_size
    n_per_joint = n_place_cells // 2
    centers = np.linspace(-np.pi, np.pi, n_per_joint, endpoint=False)
    
    def compute_init_pc(angles):
        """Compute place cell activations for initial angles."""
        kappa = 1.0 / (0.3 ** 2)
        theta1, theta2 = angles[:, 0:1], angles[:, 1:2]
        
        diff1 = theta1 - centers
        logits1 = kappa * np.cos(diff1)
        logits1 -= logits1.max(axis=1, keepdims=True)
        pc1 = np.exp(logits1) / np.exp(logits1).sum(axis=1, keepdims=True)
        
        diff2 = theta2 - centers
        logits2 = kappa * np.cos(diff2)
        logits2 -= logits2.max(axis=1, keepdims=True)
        pc2 = np.exp(logits2) / np.exp(logits2).sum(axis=1, keepdims=True)
        
        return np.concatenate([pc1, pc2], axis=1).astype(np.float32)
    
    init_angles = joint_angles[:, 0, :]
    init_pcs = compute_init_pc(init_angles)
    
    # Forward pass to get hidden states
    print(f"Running inference on {n_traj} trajectories...")
    with torch.no_grad():
        vel_tensor = torch.from_numpy(angular_velocities).float()
        init_pc_tensor = torch.from_numpy(init_pcs).float()
        hidden_states = model.get_hidden_states(vel_tensor, init_pc_tensor)
    
    hidden_flat = hidden_states.numpy().reshape(-1, hidden_size)  # (N*T, hidden)
    n_points = hidden_flat.shape[0]
    print(f"Hidden states: {n_points} points x {hidden_size} dims")
    
    # Flatten joint angles for coloring
    j1_angles = joint_angles[:, :, 0].reshape(-1)  # (N*T,)
    j2_angles = joint_angles[:, :, 1].reshape(-1)
    
    # PCA
    print("Running PCA...")
    n_pca_components = min(50, hidden_size)
    pca = PCA(n_components=n_pca_components)
    hidden_pca = pca.fit_transform(hidden_flat)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.searchsorted(cumvar, 0.95) + 1)
    n99 = int(np.searchsorted(cumvar, 0.99) + 1) if len(cumvar) > 0 else n_pca_components

    print(f"PCA: {n95} components for 95% variance, {n99} for 99%")
    print(f"Top 3 PCs: {cumvar[2]*100:.1f}%")
    print(f"Top 6 PCs: {cumvar[5]*100:.1f}% (if available)")

    # Find selective neurons
    j1_selective, j1_corr = find_selective_neurons(hidden_flat, j1_angles, top_k=3)
    j2_selective, j2_corr = find_selective_neurons(hidden_flat, j2_angles, top_k=3)
    print(f"Most J1-selective neurons: {j1_selective} (r={j1_corr})")
    print(f"Most J2-selective neurons: {j2_selective} (r={j2_corr})")

    # Analyze PC loadings for top neurons
    top_pcs = min(6, n_pca_components)
    pc_loadings = pca.components_[:top_pcs]  # (top_pcs, hidden_size)
    
    # ===== PLOT =====
    n_plot = min(3000, n_points)
    plot_idx = np.random.choice(n_points, n_plot, replace=False)
    
    fig = plt.figure(figsize=(18, 22))
    gs = GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    model_type = model.hparams.get("model_type", "unknown").upper()
    fig.suptitle(
        f"Reacher {model_type} Representation Analysis (hidden={hidden_size})",
        fontsize=14, fontweight="bold", y=0.98
    )
    
    # ── Row 1: PCA spectrum ──
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(range(min(20, len(pca.explained_variance_ratio_))),
           pca.explained_variance_ratio_[:20], color="steelblue")
    ax.set_xlabel("PC Index")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("(A) PCA Spectrum")
    
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(range(1, min(31, len(cumvar) + 1)), cumvar[:30], "o-", color="steelblue", markersize=4)
    ax.axhline(y=0.95, color="red", linestyle="--", alpha=0.7, label="95%")
    ax.axhline(y=0.99, color="orange", linestyle="--", alpha=0.7, label="99%")
    ax.axvline(x=n95, color="red", linestyle=":", alpha=0.7)
    ax.axvline(x=n99, color="orange", linestyle=":", alpha=0.7)
    ax.set_xlabel("Number of PCs")
    ax.set_ylabel("Cumulative Variance")
    ax.set_title(f"(B) Cumulative Variance ({n95} PCs→95%, {n99}→99%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    variance_top3 = cumvar[2] if len(cumvar) > 2 else 0
    variance_top6 = cumvar[5] if len(cumvar) > 5 else 0
    variance_top10 = cumvar[9] if len(cumvar) > 9 else 0

    ax.text(0.5, 0.5,
        f"Model: {model_type} (hidden={hidden_size})\n"
        f"Output: {model.output_size} place cells\n"
        f"Data: {n_traj} trajectories × {seq_len} steps\n"
        f"Total points: {n_points:,}\n\n"
        f"PCA Variance:\n"
        f"  PC1:     {pca.explained_variance_ratio_[0]*100:5.1f}%\n"
        f"  Top-3:   {variance_top3*100:5.1f}%\n"
        f"  Top-6:   {variance_top6*100:5.1f}%\n"
        f"  Top-10:  {variance_top10*100:5.1f}%\n"
        f"  95%:     {n95} PCs\n"
        f"  99%:     {n99} PCs\n\n"
        f"J1-selective: {list(j1_selective)}\n"
        f"  r = [{', '.join(f'{c:.3f}' for c in j1_corr)}]\n"
        f"J2-selective: {list(j2_selective)}\n"
        f"  r = [{', '.join(f'{c:.3f}' for c in j2_corr)}]",
        transform=ax.transAxes, fontsize=9,
        verticalalignment="center", horizontalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    )
    ax.set_title("Summary")
    ax.axis("off")
    
    # ── Row 2: PCA colored by joint angles ──
    ax = fig.add_subplot(gs[1, 0])
    sc = ax.scatter(hidden_pca[plot_idx, 0], hidden_pca[plot_idx, 1],
                    c=j1_angles[plot_idx], cmap="hsv", s=2, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="θ₁ (rad)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("(C) PC1 vs PC2 - Joint 1 angle")
    
    ax = fig.add_subplot(gs[1, 1])
    sc = ax.scatter(hidden_pca[plot_idx, 0], hidden_pca[plot_idx, 1],
                    c=j2_angles[plot_idx], cmap="hsv", s=2, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="θ₂ (rad)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("(D) PC1 vs PC2 - Joint 2 angle")
    
    # 3D PCA visualization
    ax = fig.add_subplot(gs[1, 2], projection='3d')
    sc = ax.scatter(hidden_pca[plot_idx, 0], hidden_pca[plot_idx, 1], hidden_pca[plot_idx, 2],
                    c=j1_angles[plot_idx], cmap="hsv", s=1, alpha=0.4)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("(E) 3D PCA - Joint 1 angle")
    plt.colorbar(sc, ax=ax, label="θ₁ (rad)", shrink=0.5, pad=0.1)

    # ── Row 3: More PCA projections ──
    ax = fig.add_subplot(gs[2, 0])
    sc = ax.scatter(hidden_pca[plot_idx, 1], hidden_pca[plot_idx, 2],
                    c=j2_angles[plot_idx], cmap="hsv", s=2, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="θ₂ (rad)")
    ax.set_xlabel("PC2")
    ax.set_ylabel("PC3")
    ax.set_title("(F) PC2 vs PC3 - Joint 2 angle")

    ax = fig.add_subplot(gs[2, 1])
    sc = ax.scatter(hidden_pca[plot_idx, 0], hidden_pca[plot_idx, 2],
                    c=j2_angles[plot_idx], cmap="hsv", s=2, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="θ₂ (rad)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC3")
    ax.set_title("(G) PC1 vs PC3 - Joint 2 angle")

    # PC loadings heatmap for top selective neurons
    ax = fig.add_subplot(gs[2, 2])
    # Get top neurons (union of J1 and J2 selective)
    top_neurons = np.unique(np.concatenate([j1_selective[:3], j2_selective[:3]]))
    loadings_subset = pc_loadings[:, top_neurons].T  # (neurons, PCs)

    im = ax.imshow(loadings_subset, aspect='auto', cmap='RdBu_r',
                   vmin=-np.abs(loadings_subset).max(), vmax=np.abs(loadings_subset).max())
    ax.set_xlabel("PC Index")
    ax.set_ylabel("Neuron Index")
    ax.set_yticks(range(len(top_neurons)))
    ax.set_yticklabels([f"N{i}" for i in top_neurons])
    ax.set_xticks(range(top_pcs))
    ax.set_xticklabels([f"PC{i+1}" for i in range(top_pcs)])
    ax.set_title(f"(H) PC Loadings - Top Selective Neurons")
    plt.colorbar(im, ax=ax, label="Loading")
    
    # ── Row 4: Tuning curves ──
    for i, (neuron_idx, corr) in enumerate(zip(j1_selective[:2], j1_corr[:2])):
        ax = fig.add_subplot(gs[3, i])
        plot_tuning_curve(
            ax, hidden_flat[:, neuron_idx], j1_angles,
            f"Neuron {neuron_idx} vs θ₁ (r={corr:.3f})",
            "Joint 1 angle (rad)", "blue"
        )
    
    ax = fig.add_subplot(gs[3, 2])
    neuron_idx, corr = j2_selective[0], j2_corr[0]
    plot_tuning_curve(
        ax, hidden_flat[:, neuron_idx], j2_angles,
        f"Neuron {neuron_idx} vs θ₂ (r={corr:.3f})",
        "Joint 2 angle (rad)", "red"
    )
    
    # Save
    if args.output:
        output_path = args.output
    else:
        output_path = str(Path(args.checkpoint).parent / "representation_analysis.png")
    
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved to {output_path}")
    
    # Also save numerical summary
    summary_path = str(Path(output_path).with_suffix(".txt"))
    with open(summary_path, "w") as f:
        f.write(f"Reacher Representation Analysis\n")
        f.write(f"=" * 60 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Model: {model_type}, hidden={hidden_size}\n")
        f.write(f"Data: {n_traj} trajectories × {seq_len} steps = {n_points:,} points\n\n")

        f.write(f"PCA Results:\n")
        f.write(f"{'-' * 60}\n")
        f.write(f"  Total PCA components: {n_pca_components}\n")
        f.write(f"  PCs for 95% variance: {n95}\n")
        f.write(f"  PCs for 99% variance: {n99}\n\n")

        f.write(f"  Individual PC variance:\n")
        for i in range(min(10, len(pca.explained_variance_ratio_))):
            f.write(f"    PC{i+1:2d}: {pca.explained_variance_ratio_[i]*100:6.2f}%\n")

        f.write(f"\n  Cumulative variance:\n")
        f.write(f"    Top-3:  {cumvar[2]*100:6.2f}%\n" if len(cumvar) > 2 else "")
        f.write(f"    Top-6:  {cumvar[5]*100:6.2f}%\n" if len(cumvar) > 5 else "")
        f.write(f"    Top-10: {cumvar[9]*100:6.2f}%\n" if len(cumvar) > 9 else "")
        f.write(f"    Top-20: {cumvar[19]*100:6.2f}%\n\n" if len(cumvar) > 19 else "\n")

        f.write(f"Selective Neurons:\n")
        f.write(f"{'-' * 60}\n")
        f.write(f"  Joint 1 selective neurons:\n")
        for i, (neuron, corr) in enumerate(zip(j1_selective, j1_corr)):
            f.write(f"    #{i+1}: Neuron {neuron:3d}, r = {corr:.4f}\n")

        f.write(f"\n  Joint 2 selective neurons:\n")
        for i, (neuron, corr) in enumerate(zip(j2_selective, j2_corr)):
            f.write(f"    #{i+1}: Neuron {neuron:3d}, r = {corr:.4f}\n")

        f.write(f"\n  PC Loadings (top {top_pcs} PCs on selective neurons):\n")
        top_neurons = np.unique(np.concatenate([j1_selective[:3], j2_selective[:3]]))
        for neuron_idx in top_neurons:
            f.write(f"    Neuron {neuron_idx:3d}: ")
            loadings_str = ", ".join([f"PC{i+1}:{pc_loadings[i, neuron_idx]:6.3f}"
                                      for i in range(top_pcs)])
            f.write(f"{loadings_str}\n")

    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()