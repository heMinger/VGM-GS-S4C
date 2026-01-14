#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from s4c.datasets.kitti_360.kitti_360_dataset import Kitti360Dataset

from ssc_gs.ff.scene_model import FFSceneModel, FFSceneConfig
from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec
from ssc_gs.initialize.mapanything_init import MapAnythingInitConfig, MapAnythingInitializer


def _grid_bounds(grid: VoxelGridSpec) -> Tuple[np.ndarray, np.ndarray]:
    origin = np.array(grid.origin, dtype=np.float32)
    dims = np.array(grid.dims_xyz, dtype=np.float32)
    max_xyz = origin + dims * float(grid.voxel_size)
    return origin, max_xyz


def _stats_points(name: str, pts: torch.Tensor, grid: VoxelGridSpec) -> None:
    pts_np = pts.detach().cpu().numpy()
    origin, max_xyz = _grid_bounds(grid)

    inside = (
        (pts_np[:, 0] >= origin[0])
        & (pts_np[:, 0] < max_xyz[0])
        & (pts_np[:, 1] >= origin[1])
        & (pts_np[:, 1] < max_xyz[1])
        & (pts_np[:, 2] >= origin[2])
        & (pts_np[:, 2] < max_xyz[2])
    )

    print(f"\n=== {name} ===")
    print(f"count={pts_np.shape[0]}")
    print(f"X [{pts_np[:,0].min():.2f}, {pts_np[:,0].max():.2f}]   expected [{origin[0]:.2f}, {max_xyz[0]:.2f}]")
    print(f"Y [{pts_np[:,1].min():.2f}, {pts_np[:,1].max():.2f}]   expected [{origin[1]:.2f}, {max_xyz[1]:.2f}]")
    print(f"Z [{pts_np[:,2].min():.2f}, {pts_np[:,2].max():.2f}]   expected [{origin[2]:.2f}, {max_xyz[2]:.2f}]")
    print(f"inside_grid={inside.mean()*100:.1f}% ({inside.sum()}/{inside.shape[0]})")
    if pts_np.shape[0] > 0:
        qs = np.quantile(pts_np[:, 2], [0.0, 0.5, 0.9, 0.99]).astype(np.float64)
        print(f"Z quantile: p0={qs[0]:.2f} p50={qs[1]:.2f} p90={qs[2]:.2f} p99={qs[3]:.2f}")


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser("Check Gaussian initialization positions (MapAnything vs DINO)")
    p.add_argument("--kitti360_data_path", type=str, default="/home/lmh/KITTI-mini")
    p.add_argument("--kitti360_pose_path", type=str, default="/home/lmh/KITTI-mini/poses")
    p.add_argument("--pseudo_seg_path", type=str, default="/home/lmh/KITTI-mini/mask2former_cityscapes_swinl")
    p.add_argument("--pseudo_seg_subfolder", type=str, default="data_rect")
    p.add_argument("--split_file", type=str, default="/home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_panoptic_deeplab_train_files.txt")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=192)
    p.add_argument("--data_fc", type=int, default=3)
    p.add_argument("--dilation", type=int, default=1)
    p.add_argument("--sample_index", type=int, default=1, help="Dataset index for cache lookup (pick 1 to avoid missing 00000000.npz)")

    p.add_argument("--ckpt", type=str, default="", help="Optional FF model checkpoint (ff_train format). If empty, use random init.")

    # MapAnything
    p.add_argument("--mapanything_hf_model_name", type=str, default="/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything")
    p.add_argument("--mapanything_cache_dir", type=str, default="/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache")
    p.add_argument("--mapanything_cached_only", action="store_true", default=True)
    p.add_argument("--mapanything_local_files_only", action="store_true", default=True)

    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    grid = VoxelGridSpec()  # SSCBench grid (0,-25.6,-2), 0.2m, 256x256x32

    ds = Kitti360Dataset(
        data_path=args.kitti360_data_path,
        pose_path=args.kitti360_pose_path,
        split_path=args.split_file,
        target_image_size=(int(args.height), int(args.width)),
        return_stereo=False,
        return_depth=False,
        return_fisheye=False,
        return_segmentation=True,
        segmentation_mode="panoptic_deeplab",
        data_segmentation_path=args.pseudo_seg_path,
        segmentation_subfolder=args.pseudo_seg_subfolder,
        frame_count=int(args.data_fc),
        dilation=int(args.dilation),
        is_preprocessed=False,
    )

    i = int(args.sample_index)
    sample = ds[i]
    seq, frame_id, _is_right = ds._datapoints[i]
    print(f"dataset_idx={i} -> seq={seq} frame_id={frame_id}")

    imgs = [im.to(device) for im in sample["imgs"]]
    projs = [torch.as_tensor(K, dtype=torch.float32, device=device) for K in sample["projs"]]
    poses = [torch.as_tensor(P, dtype=torch.float32, device=device) for P in sample["poses"]]

    # calibs for velo/world transform (same as ff_train)
    calibs = ds._calibs
    T_cam_to_pose = torch.as_tensor(calibs["T_cam_to_pose"]["00"], dtype=torch.float32, device=device)
    T_velo_to_pose = torch.as_tensor(calibs["T_velo_to_pose"], dtype=torch.float32, device=device)
    T_velo_to_cam = torch.as_tensor(calibs["T_velo_to_cam"]["00"], dtype=torch.float32, device=device)

    enc_idx = 0
    c2w_key = poses[enc_idx]
    pose_to_world = c2w_key @ torch.linalg.inv(T_cam_to_pose)
    velo_to_world = pose_to_world @ T_velo_to_pose
    world_to_velo = torch.linalg.inv(velo_to_world)

    # (A) Load cached MapAnything points (preferred for checking init)
    map_cfg = MapAnythingInitConfig(
        hf_model_name=str(args.mapanything_hf_model_name),
        cache_dir=str(args.mapanything_cache_dir),
        max_points=20_000,
        local_files_only=bool(args.mapanything_local_files_only),
    )
    map_init = MapAnythingInitializer(map_cfg, device=device)
    cached_pts = map_init.load_cached_points(i, world_to_velo=world_to_velo)
    if cached_pts is None:
        print(f"[WARN] cache missing: {map_init.cache_path(i)}")
    else:
        _stats_points("MapAnything cached init_points_velo", cached_pts, grid)

    # (B) Run model forward: self-encoding vs mapanything-init
    model = FFSceneModel(FFSceneConfig(init_opacity=0.1)).to(device)
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device)
        if "model" in payload:
            model.load_state_dict(payload["model"], strict=False)
            print(f"Loaded model weights from: {args.ckpt} (global_step={payload.get('global_step')})")
        else:
            print(f"[WARN] ckpt format not recognized (missing 'model'): {args.ckpt}")
    model.eval()

    out_dino = model(
        imgs_m11_chw=imgs,
        Ks_norm=projs,
        camtoworlds=poses,
        encoder_index=enc_idx,
        supervise_indices=[],
        init_points_velo=None,
        velo_to_world=velo_to_world,
        T_velo_to_cam=T_velo_to_cam,
        voxel_grid=grid,
    )
    _stats_points("Model output means_velo (DINO self-encoding init)", out_dino["means_velo"], grid)

    if cached_pts is not None:
        out_ma = model(
            imgs_m11_chw=imgs,
            Ks_norm=projs,
            camtoworlds=poses,
            encoder_index=enc_idx,
            supervise_indices=[],
            init_points_velo=cached_pts,
            velo_to_world=velo_to_world,
            T_velo_to_cam=T_velo_to_cam,
            voxel_grid=grid,
        )
        _stats_points("Model output means_velo (MapAnything init)", out_ma["means_velo"], grid)


if __name__ == "__main__":
    main()

