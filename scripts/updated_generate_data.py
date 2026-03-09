"""Pre-generate trajectory data for state estimation training.

Generates training and validation trajectories on SO(3)xSO(3) or SO(2)xSO(2)
and saves them to a .pt file for fast, reproducible loading during training.


SO(2) mode supports two place cell layouts:
  - "product": N1 x N2 grid on the torus T^2 (joint 2D supervision, recommended)
  - "factored": N/2 per joint, independent softmax (legacy, two S^1 tasks)

Usage:
    python scripts/generate_data.py --manifold so2 --pc_layout product --n_place_cells 256 --seq_length 500
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from articulated.shared.robot_arm import RobotArm2DKinematics, RobotArmKinematics

# ── SO(3) functions


def _worker_init_so3(
    pc_quats1, pc_quats2, place_cell_kappa, seq_length, dt, vel_sigma, vel_theta
):
    global _w_centers_R1, _w_centers_R2, _w_kappa, _w_seq_length, _w_dt
    global _w_vel_sigma, _w_vel_theta, _w_kinematics
    _w_centers_R1 = Rotation.from_quat(pc_quats1)
    _w_centers_R2 = Rotation.from_quat(pc_quats2)
    _w_kappa = place_cell_kappa
    _w_seq_length = seq_length
    _w_dt = dt
    _w_vel_sigma = vel_sigma
    _w_vel_theta = vel_theta
    _w_kinematics = RobotArmKinematics()


def _generate_one_so3(seed):
    rng = np.random.default_rng(seed)
    config = _w_kinematics.sample_random_configuration(rng)
    init_pc = _compute_pc_so3(config)

    n_total = len(_w_centers_R1) + len(_w_centers_R2)
    decay = np.exp(-_w_vel_theta * _w_dt)
    noise_scale = _w_vel_sigma * np.sqrt(1.0 - decay**2)

    velocities = np.zeros((_w_seq_length, 6))
    targets = np.zeros((_w_seq_length, n_total))
    omega = np.zeros(6)

    for t in range(_w_seq_length):
        omega = decay * omega + noise_scale * rng.standard_normal(6)
        velocities[t] = omega
        config = _w_kinematics.integrate_velocity(config, omega, _w_dt)
        targets[t] = _compute_pc_so3(config)

    return velocities, targets, init_pc, None


def _compute_pc_so3(config):
    R1_cur, R2_cur = config
    kappa = _w_kappa

    d1 = (R1_cur.inv() * _w_centers_R1).magnitude()
    d2 = (R2_cur.inv() * _w_centers_R2).magnitude()

    logits1 = kappa * np.cos(d1)
    logits1 -= logits1.max()
    exp1 = np.exp(logits1)
    pc1 = exp1 / exp1.sum()

    logits2 = kappa * np.cos(d2)
    logits2 -= logits2.max()
    exp2 = np.exp(logits2)
    pc2 = exp2 / exp2.sum()

    return np.concatenate([pc1, pc2])


# ── SO(2) functions


def _worker_init_so2(
    pc_centers,
    place_cell_kappa,
    seq_length,
    dt,
    vel_sigma,
    vel_theta,
    pc_layout,
    pc_kernel,
    kappa_excite,
    kappa_inhib,
):
    """Initialize worker process for SO(2).

    """
    global _w_pc_centers, _w_kappa, _w_seq_length, _w_dt
    global _w_vel_sigma, _w_vel_theta, _w_kinematics, _w_pc_layout
    global _w_pc_kernel, _w_kappa_excite, _w_kappa_inhib
    _w_pc_centers = pc_centers
    _w_kappa = place_cell_kappa
    _w_seq_length = seq_length
    _w_dt = dt
    _w_vel_sigma = vel_sigma
    _w_vel_theta = vel_theta
    _w_kinematics = RobotArm2DKinematics()
    _w_pc_layout = pc_layout
    _w_pc_kernel = pc_kernel
    _w_kappa_excite = kappa_excite
    _w_kappa_inhib = kappa_inhib


def _generate_one_so2(seed):
    rng = np.random.default_rng(seed)
    config = _w_kinematics.sample_random_configuration(rng)

    theta1, theta2 = config
    init_angles = np.array([
        np.cos(theta1), np.sin(theta1),
        np.cos(theta2), np.sin(theta2),
    ])

    if _w_pc_layout == "product":
        n_total = len(_w_pc_centers)
    else:
        n_total = len(_w_pc_centers[0]) + len(_w_pc_centers[1])

    decay = np.exp(-_w_vel_theta * _w_dt)
    noise_scale = _w_vel_sigma * np.sqrt(1.0 - decay**2)

    velocities = np.zeros((_w_seq_length, 2))
    targets = np.zeros((_w_seq_length, n_total))
    true_angles = np.zeros((_w_seq_length, 2))
    omega = np.zeros(2)

    for t in range(_w_seq_length):
        omega = decay * omega + noise_scale * rng.standard_normal(2)
        velocities[t] = omega
        config = _w_kinematics.integrate_velocity(config, omega, _w_dt)
        targets[t] = _compute_pc_so2(config)
        true_angles[t] = [config[0], config[1]]

    return velocities, targets, init_angles, true_angles


def _compute_pc_so2(config):
    """Compute place cell activations on SO(2)xSO(2).
    """
    theta1, theta2 = config
    kappa = _w_kappa
    TWO_PI = 2.0 * np.pi

    if _w_pc_layout == "product":
        centers = _w_pc_centers  # (N, 2)
        delta1 = np.abs(theta1 - centers[:, 0])
        d1 = np.minimum(delta1, TWO_PI - delta1)
        delta2 = np.abs(theta2 - centers[:, 1])
        d2 = np.minimum(delta2, TWO_PI - delta2)

        if (
            hasattr(globals(), "_w_pc_kernel")
            and _w_pc_kernel == "dos"
            and _w_kappa_excite is not None
            and _w_kappa_inhib is not None
        ):
            # Signed centre-surround activation
            dsum = np.cos(d1) + np.cos(d2)
            excit = np.exp(_w_kappa_excite * dsum)
            inhib = np.exp(_w_kappa_inhib * dsum)
            y = excit - inhib
            y = y - y.mean()
            y = y / (y.std() + 1e-8)
            return y
        else:
            # Separable von Mises kernel: kappa * (cos(d1) + cos(d2))
            logits = kappa * (np.cos(d1) + np.cos(d2))
            logits -= logits.max()
            exp_logits = np.exp(logits)
            return exp_logits / exp_logits.sum()
    else:
        # Factored layout: per-joint softmax
        angles1, angles2 = _w_pc_centers
        delta1 = np.abs(theta1 - angles1)
        d1 = np.minimum(delta1, TWO_PI - delta1)
        delta2 = np.abs(theta2 - angles2)
        d2 = np.minimum(delta2, TWO_PI - delta2)

        logits1 = kappa * np.cos(d1)
        logits1 -= logits1.max()
        exp1 = np.exp(logits1)
        pc1 = exp1 / exp1.sum()

        logits2 = kappa * np.cos(d2)
        logits2 -= logits2.max()
        exp2 = np.exp(logits2)
        pc2 = exp2 / exp2.sum()

        return np.concatenate([pc1, pc2])


def generate_parallel(
    n_trajectories,
    base_seed,
    manifold,
    pc_data,
    place_cell_kappa,
    seq_length,
    n_place_cells,
    dt,
    vel_sigma,
    vel_theta,
    n_workers,
    pc_layout="product",
    pc_kernel: str = "vonmises",
    kappa_excite: float | None = None,
    kappa_inhib: float | None = None,
):
    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(0, 2**31, size=n_trajectories)

    vel_dim = 2 if manifold == "so2" else 6
    init_dim = 4 if manifold == "so2" else n_place_cells

    velocities = np.zeros((n_trajectories, seq_length, vel_dim))
    targets = np.zeros((n_trajectories, seq_length, n_place_cells))
    init_data = np.zeros((n_trajectories, init_dim))
    true_angles = np.zeros((n_trajectories, seq_length, 2)) if manifold == "so2" else None

    if manifold == "so2":
        initializer = _worker_init_so2
        worker_fn = _generate_one_so2
        initargs = (
            pc_data,
            place_cell_kappa,
            seq_length,
            dt,
            vel_sigma,
            vel_theta,
            pc_layout,
            pc_kernel,
            kappa_excite,
            kappa_inhib,
        )
    else:
        initializer = _worker_init_so3
        worker_fn = _generate_one_so3
        pc_quats1, pc_quats2 = pc_data
        initargs = (
            pc_quats1,
            pc_quats2,
            place_cell_kappa,
            seq_length,
            dt,
            vel_sigma,
            vel_theta,
        )

    with Pool(n_workers, initializer=initializer, initargs=initargs) as pool:
        results = pool.imap(worker_fn, seeds, chunksize=64)
        for i, (vel, tgt, init, angles) in enumerate(
            tqdm(results, total=n_trajectories, desc="Generating trajectories")
        ):
            velocities[i] = vel
            targets[i] = tgt
            init_data[i] = init
            if true_angles is not None and angles is not None:
                true_angles[i] = angles

    return velocities, targets, init_data, true_angles


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-generate trajectory data")

    parser.add_argument(
        "--manifold", type=str, default="so2", choices=["so3", "so2"],
    )
    parser.add_argument(
        "--pc_layout", type=str, default="product", choices=["product", "factored"],
        help="'product' = 2D grid on T^2 (recommended), 'factored' = per-joint (legacy)",
    )
    parser.add_argument("--n_train", type=int, default=100000)
    parser.add_argument("--n_val", type=int, default=5000)
    parser.add_argument("--seq_length", type=int, default=500, help="Steps per trajectory (500+ recommended)")
    parser.add_argument(
        "--n_place_cells", type=int, default=256,
        help="Total place cells. For 'product': must be perfect square (e.g. 256=16x16).",
    )
    parser.add_argument("--place_cell_kappa", type=float, default=5.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output", type=str, default=None)

    parser.add_argument("--pc_kernel", type=str, default="vonmises", choices=["vonmises", "dos"])
    parser.add_argument("--kappa_excite", type=float, default=None, help="Excitatory kappa for dos kernel")
    parser.add_argument("--kappa_inhib", type=float, default=None, help="Inhibitory kappa for dos kernel")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.output is None:
        if args.manifold == "so2":
            args.output = "/mldata/rohankoshy/trajectories/trajectories_so2_diff_kappa.pt"
        else:
            args.output = "/mldata/rohankoshy/trajectories/trajectories.pt"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    if args.manifold == "so2":
        if args.pc_layout == "product":
            n_side = int(np.round(np.sqrt(args.n_place_cells)))
            assert n_side * n_side == args.n_place_cells, (
                f"n_place_cells must be a perfect square for product layout. "
                f"Got {args.n_place_cells}, nearest: {n_side**2}"
            )
            a1 = np.linspace(0, 2 * np.pi, n_side, endpoint=False)
            a2 = np.linspace(0, 2 * np.pi, n_side, endpoint=False)
            g1, g2 = np.meshgrid(a1, a2)
            pc_data = np.stack([g1.ravel(), g2.ravel()], axis=1)  # (N, 2)
            n_cells = args.n_place_cells
            print(f"Place cells: {n_side}x{n_side} = {n_cells} product grid on T^2")
        else:
            n_per_joint = args.n_place_cells // 2
            angles1 = rng.uniform(0, 2 * np.pi, size=n_per_joint)
            angles2 = rng.uniform(0, 2 * np.pi, size=n_per_joint)
            pc_data = (angles1, angles2)
            n_cells = args.n_place_cells
            print(f"Place cells: {n_per_joint} + {n_per_joint} factored (legacy)")
    else:
        n_per_joint = args.n_place_cells // 2
        centers_R1 = Rotation.random(n_per_joint, random_state=int(rng.integers(0, 2**31)))
        centers_R2 = Rotation.random(n_per_joint, random_state=int(rng.integers(0, 2**31)))
        pc_data = (centers_R1.as_quat(), centers_R2.as_quat())
        n_cells = args.n_place_cells

    print(f"Generating {args.n_train} train + {args.n_val} val ({args.manifold})")
    print(f"  seq_length={args.seq_length}, n_place_cells={n_cells}, kappa={args.place_cell_kappa}")
    print(f"  layout={args.pc_layout if args.manifold == 'so2' else 'factored (SO3)'}")
    print()

    common = dict(
        manifold=args.manifold,
        pc_data=pc_data,
        place_cell_kappa=args.place_cell_kappa,
        seq_length=args.seq_length,
        n_place_cells=n_cells,
        dt=args.dt,
        vel_sigma=1.0,
        vel_theta=2.0,
        n_workers=args.workers,
        pc_layout=args.pc_layout if args.manifold == "so2" else "factored",
        pc_kernel=args.pc_kernel,
        kappa_excite=args.kappa_excite,
        kappa_inhib=args.kappa_inhib,
    )

    print("Generating training data...")
    t0 = time.time()
    train_vel, train_tgt, train_init, train_true = generate_parallel(
        args.n_train, base_seed=rng.integers(0, 2**31), **common,
    )
    t_train = time.time() - t0
    print(f"  Done in {t_train:.1f}s ({t_train / args.n_train * 1000:.1f}ms/traj)")

    print("Generating validation data...")
    t0 = time.time()
    val_vel, val_tgt, val_init, val_true = generate_parallel(
        args.n_val, base_seed=rng.integers(0, 2**31), **common,
    )
    t_val = time.time() - t0
    print(f"  Done in {t_val:.1f}s")

    data = {
        "train_velocities": torch.from_numpy(train_vel).float(),
        "train_targets": torch.from_numpy(train_tgt).float(),
        "val_velocities": torch.from_numpy(val_vel).float(),
        "val_targets": torch.from_numpy(val_tgt).float(),
        "metadata": {
            "manifold": args.manifold,
            "n_train": args.n_train,
            "n_val": args.n_val,
            "seq_length": args.seq_length,
            "n_place_cells": n_cells,
            "place_cell_kappa": args.place_cell_kappa,
            "dt": args.dt,
            "seed": args.seed,
            "pc_layout": args.pc_layout if args.manifold == "so2" else "factored",
        },
    }

    if args.manifold == "so2":
        data["train_init_angles"] = torch.from_numpy(train_init).float()
        data["val_init_angles"] = torch.from_numpy(val_init).float()
        data["train_true_angles"] = torch.from_numpy(train_true).float()
        data["val_true_angles"] = torch.from_numpy(val_true).float()

        if args.pc_layout == "product":
            data["place_cell_centers"] = torch.from_numpy(pc_data).float()
        else:
            data["place_cell_angles1"] = torch.from_numpy(pc_data[0]).float()
            data["place_cell_angles2"] = torch.from_numpy(pc_data[1]).float()
    else:
        pc_quats1, pc_quats2 = pc_data
        data["train_init_pcs"] = torch.from_numpy(train_init).float()
        data["val_init_pcs"] = torch.from_numpy(val_init).float()
        data["place_cell_quats1"] = torch.from_numpy(pc_quats1).float()
        data["place_cell_quats2"] = torch.from_numpy(pc_quats2).float()

    print(f"\nSaving to {output_path}...")
    torch.save(data, output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved! File size: {size_mb:.1f} MB")
    print(f"Total time: {t_train + t_val:.1f}s")


if __name__ == "__main__":
    main()
