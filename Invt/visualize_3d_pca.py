"""Interactive 3D PCA visualization for Reacher representations.

Generates an HTML file with rotatable 3D scatter plots.

Usage:
    python visualize_3d_pca.py logs/reacher_estimation/gru/final_model.ckpt
    python visualize_3d_pca.py checkpoint.ckpt --data_path data/trajectories/xxx.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    raise ImportError("plotly not installed. Run: pip install plotly")

from reacher_model import ReacherStateEstimationModel
from trajectory_collector import TrajectoryDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive 3D PCA visualization")
    parser.add_argument("checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument(
        "--data_path", type=str,
        default="data/trajectories/reacher_deterministic_10000.pt",
        help="Path to trajectory dataset"
    )
    parser.add_argument("--n_traj", type=int, default=300, help="Number of trajectories")
    parser.add_argument("--n_points", type=int, default=5000, help="Max points to plot")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def compute_init_pc(angles, n_place_cells=64, place_cell_std=0.3):
    """Compute initial place cell activations."""
    n_per_joint = n_place_cells // 2
    centers = np.linspace(-np.pi, np.pi, n_per_joint, endpoint=False)
    kappa = 1.0 / (place_cell_std ** 2)
    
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


def main():
    args = parse_args()
    np.random.seed(args.seed)
    
    print(f"Loading model: {args.checkpoint}")
    model = ReacherStateEstimationModel.load_from_checkpoint(
        args.checkpoint, map_location="cpu"
    )
    model.eval()
    
    print(f"Loading data: {args.data_path}")
    dataset = TrajectoryDataset.load(args.data_path)
    
    n_traj = min(args.n_traj, dataset.observations.shape[0])
    angular_velocities = dataset.angular_velocities[:n_traj]
    joint_angles = dataset.joint_angles[:n_traj]
    
    # Compute embeddings
    print("Computing hidden states...")
    init_angles = joint_angles[:, 0, :]
    init_pcs = compute_init_pc(init_angles)
    
    with torch.no_grad():
        vel_tensor = torch.from_numpy(angular_velocities).float()
        init_pc_tensor = torch.from_numpy(init_pcs).float()
        hidden_states = model.get_hidden_states(vel_tensor, init_pc_tensor)
    
    hidden_flat = hidden_states.numpy().reshape(-1, model.hidden_size)
    j1_angles = joint_angles[:, :, 0].reshape(-1)
    j2_angles = joint_angles[:, :, 1].reshape(-1)
    
    # Subsample for performance
    n_total = hidden_flat.shape[0]
    n_plot = min(args.n_points, n_total)
    idx = np.random.choice(n_total, n_plot, replace=False)
    
    hidden_sub = hidden_flat[idx]
    j1_sub = j1_angles[idx]
    j2_sub = j2_angles[idx]
    
    # PCA
    print("Running PCA...")
    pca = PCA(n_components=6)
    hidden_pca = pca.fit_transform(hidden_sub)
    
    # Create interactive plots
    print("Creating interactive visualization...")
    
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        subplot_titles=('Colored by Joint 1 (θ₁)', 'Colored by Joint 2 (θ₂)'),
        horizontal_spacing=0.05
    )
    
    # Plot 1: Colored by θ₁
    fig.add_trace(
        go.Scatter3d(
            x=hidden_pca[:, 0],
            y=hidden_pca[:, 1],
            z=hidden_pca[:, 2],
            mode='markers',
            marker=dict(
                size=2,
                color=j1_sub,
                colorscale='HSV',
                colorbar=dict(title='θ₁ (rad)', x=0.45),
                opacity=0.7
            ),
            name='θ₁',
            hovertemplate='PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>PC3: %{z:.2f}<br>θ₁: %{marker.color:.2f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Plot 2: Colored by θ₂
    fig.add_trace(
        go.Scatter3d(
            x=hidden_pca[:, 0],
            y=hidden_pca[:, 1],
            z=hidden_pca[:, 2],
            mode='markers',
            marker=dict(
                size=2,
                color=j2_sub,
                colorscale='HSV',
                colorbar=dict(title='θ₂ (rad)', x=1.0),
                opacity=0.7
            ),
            name='θ₂',
            hovertemplate='PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>PC3: %{z:.2f}<br>θ₂: %{marker.color:.2f}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # Update layout
    var_explained = pca.explained_variance_ratio_
    fig.update_layout(
        title=dict(
            text=f'Interactive 3D PCA of GRU Hidden States<br>'
                 f'<sub>PC1: {var_explained[0]*100:.1f}%, PC2: {var_explained[1]*100:.1f}%, PC3: {var_explained[2]*100:.1f}% '
                 f'(Total: {sum(var_explained[:3])*100:.1f}%)</sub>',
            x=0.5
        ),
        showlegend=False,
        width=1400,
        height=700,
    )
    
    # Update 3D axes
    for i in range(1, 3):
        fig.update_scenes(
            dict(
                xaxis_title='PC1',
                yaxis_title='PC2',
                zaxis_title='PC3',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                )
            ),
            row=1, col=i
        )
    
    # Save
    if args.output:
        output_path = args.output
    else:
        output_path = str(Path(args.checkpoint).parent / "interactive_3d_pca.html")
    
    fig.write_html(output_path)
    print(f"\nSaved to: {output_path}")
    print("Open in browser to interact (drag to rotate, scroll to zoom)")


if __name__ == "__main__":
    main()