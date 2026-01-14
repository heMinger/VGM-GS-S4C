#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from s4c.scripts.benchmarks.sscbench.point_utils import get_fov_mask


def main() -> None:
    npz = Path("/home/lmh/KITTI-mini/mapanything_cache_eval_keyed2/00000000.npz")
    if not npz.exists():
        raise FileNotFoundError(npz)
    data = np.load(npz)
    pts = data["points_velo"].astype(np.float64)  # (N,3)
    print(f"init_points_velo N={pts.shape[0]}")
    print(f"  z[min,max,mean]={pts[:,2].min():.3f},{pts[:,2].max():.3f},{pts[:,2].mean():.3f}")

    origin = np.array([0.0, -25.6, -2.0], dtype=np.float64)
    vs = 0.2
    X, Y, Z = 256, 256, 32
    idx = np.floor((pts - origin[None]) / vs).astype(np.int64)
    inside = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < X)
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < Y)
        & (idx[:, 2] >= 0)
        & (idx[:, 2] < Z)
    )
    idx_in = idx[inside]
    z = idx_in[:, 2]
    h = np.bincount(z, minlength=32)
    top = np.argsort(h)[-8:][::-1]
    print("  init z_top8:", [(int(i), int(h[i])) for i in top])

    # Compare to GT occupancy distribution (same sample0 debug output)
    gt_p = Path("/home/lmh/VGM-GS-S4C/debug_eval_step61200_sample0/gt_voxels.npy")
    if gt_p.exists():
        gt = np.load(gt_p)
        fov = get_fov_mask().reshape(256, 256, 32).astype(bool)
        valid = (gt != 255) & fov
        gt_occ = (gt > 0) & valid
        z_gt = np.argwhere(gt_occ)[:, 2]
        hg = np.bincount(z_gt, minlength=32)
        topg = np.argsort(hg)[-8:][::-1]
        print("  GT  z_top8:", [(int(i), int(hg[i])) for i in topg])


if __name__ == "__main__":
    main()

