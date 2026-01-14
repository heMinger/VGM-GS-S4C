#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from s4c.scripts.benchmarks.sscbench.point_utils import get_fov_mask


def _idx_to_xyz(idx_xyz: np.ndarray, *, origin: np.ndarray, voxel_size: float) -> np.ndarray:
    # Use voxel centers for better interpretability
    return origin[None] + (idx_xyz.astype(np.float64) + 0.5) * float(voxel_size)


def _summarize_mask(name: str, mask: np.ndarray, *, origin: np.ndarray, voxel_size: float) -> None:
    n = int(np.count_nonzero(mask))
    if n == 0:
        print(f"{name}: N=0")
        return
    idx = np.argwhere(mask)  # (N,3) in (x,y,z) index order
    xyz = _idx_to_xyz(idx, origin=origin, voxel_size=voxel_size)
    mean = xyz.mean(axis=0)
    med = np.median(xyz, axis=0)
    mn = xyz.min(axis=0)
    mx = xyz.max(axis=0)
    print(f"{name}: N={n:,}")
    print(f"  mean_xyz={mean}  median_xyz={med}")
    print(f"  min_xyz={mn}  max_xyz={mx}")

    # Z-slice histogram (top-5 bins)
    z = idx[:, 2]
    h = np.bincount(z, minlength=32).astype(np.int64)
    top = np.argsort(h)[-5:][::-1]
    print(f"  z_top5={[(int(i), int(h[i])) for i in top]}")


def main() -> None:
    ap = argparse.ArgumentParser("Analyze GT vs predicted voxel alignment from saved debug npy files")
    ap.add_argument("--dir", type=str, required=True, help="Directory containing sigmas.npy and gt_voxels.npy")
    ap.add_argument("--sigma_thr", type=float, default=0.01)
    ap.add_argument("--use_fov", type=int, default=1, choices=[0, 1])
    args = ap.parse_args()

    d = Path(args.dir)
    sig_p = d / "sigmas.npy"
    gt_p = d / "gt_voxels.npy"
    if not sig_p.exists() or not gt_p.exists():
        raise FileNotFoundError(f"Missing {sig_p} or {gt_p}")

    sig = np.load(sig_p)  # (256,256,32) float
    gt = np.load(gt_p)  # (256,256,32) int
    if sig.shape != gt.shape:
        raise ValueError(f"Shape mismatch: sig={sig.shape}, gt={gt.shape}")

    origin = np.array([0.0, -25.6, -2.0], dtype=np.float64)
    voxel_size = 0.2

    valid = (gt != 255)
    if int(args.use_fov) == 1:
        fov = get_fov_mask().reshape(256, 256, 32).astype(bool)
        valid = valid & fov

    thr = float(args.sigma_thr)
    pred_occ = (sig > thr) & valid
    gt_occ = (gt > 0) & valid

    TP = pred_occ & gt_occ
    FP = pred_occ & (~gt_occ)
    FN = (~pred_occ) & gt_occ

    # Global counts
    valid_n = int(np.count_nonzero(valid))
    gt_n = int(np.count_nonzero(gt_occ))
    pred_n = int(np.count_nonzero(pred_occ))
    tp = int(np.count_nonzero(TP))
    fp = int(np.count_nonzero(FP))
    fn = int(np.count_nonzero(FN))
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    print(f"[counts] valid={valid_n:,} gt_occ={gt_n:,} pred_occ={pred_n:,} tp={tp:,} fp={fp:,} fn={fn:,}")
    print(f"[metrics] thr={thr:g} prec={prec:.4f} rec={rec:.4f} iou={iou:.4f}")

    # Spatial summaries
    _summarize_mask("GT", gt_occ, origin=origin, voxel_size=voxel_size)
    _summarize_mask("PRED", pred_occ, origin=origin, voxel_size=voxel_size)
    _summarize_mask("TP", TP, origin=origin, voxel_size=voxel_size)
    _summarize_mask("FP", FP, origin=origin, voxel_size=voxel_size)
    _summarize_mask("FN", FN, origin=origin, voxel_size=voxel_size)


if __name__ == "__main__":
    main()

