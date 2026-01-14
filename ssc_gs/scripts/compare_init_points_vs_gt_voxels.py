from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from datasets.kitti_360.kitti_360_dataset import Kitti360Dataset
from ssc_gs.data.kitti360_split import ensure_kitti360_split_file
from ssc_gs.data.s4c_kitti360 import S4CKitti360KeyframeDataset


def _voxel_params() -> Tuple[np.ndarray, float, Tuple[int, int, int]]:
    # Must match ssc_gs/scripts/eval_voxel_iou.py
    origin = np.array([0.0, -25.6, -2.0], dtype=np.float32)
    voxel_size = 0.2
    dims = (256, 256, 32)
    return origin, voxel_size, dims


def _qstats(x: np.ndarray, name: str) -> str:
    if x.size == 0:
        return f"{name}: (empty)"
    qs = np.quantile(x, [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]).astype(np.float64)
    return (
        f"{name}: min/q01/q10/q50/q90/q99/max="
        + ", ".join([f"{float(v):.4f}" for v in qs])
    )


def _bbox_edges_from_points(points_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mn = points_xyz.min(axis=0)
    mx = points_xyz.max(axis=0)
    return mn.astype(np.float64), mx.astype(np.float64)


def _bbox_edges_from_mask(mask_xyz: np.ndarray, *, origin: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.argwhere(mask_xyz)
    mn = idx.min(axis=0)
    mx = idx.max(axis=0)
    # Convert voxel index bbox to coordinate edges [min_edge, max_edge]
    mn_edge = origin + voxel_size * mn.astype(np.float32)
    mx_edge = origin + voxel_size * (mx.astype(np.float32) + 1.0)
    return mn_edge.astype(np.float64), mx_edge.astype(np.float64)


def _load_gt(voxel_root: Path, *, sequence: str, frame_id: int) -> np.ndarray:
    p = voxel_root / sequence / f"{frame_id:06d}_1_1.npy"
    if not p.exists():
        raise FileNotFoundError(str(p))
    arr = np.load(str(p))
    return arr


def _build_dataset(args: argparse.Namespace) -> Tuple[Kitti360Dataset, S4CKitti360KeyframeDataset]:
    split_file = args.split_file
    if split_file == "":
        repo_root = Path(__file__).resolve().parents[2]
        split_file = ensure_kitti360_split_file(
            pseudo_seg_root=args.pseudo_seg_path,
            pose_root=args.kitti360_pose_path,
            out_path=str(repo_root / "ssc_gs" / "splits" / "kitti360_panoptic_deeplab_eval_files.txt"),
        )

    base = Kitti360Dataset(
        data_path=args.kitti360_data_path,
        pose_path=args.kitti360_pose_path,
        split_path=split_file,
        target_image_size=(192, 640),
        return_stereo=False,
        return_fisheye=False,
        return_segmentation=True,
        segmentation_mode="panoptic_deeplab",
        data_segmentation_path=args.pseudo_seg_path,
        frame_count=1,
        is_preprocessed=False,
    )
    ds = S4CKitti360KeyframeDataset(base, keyframe_idx=0, has_pseudo_sem=False)
    return base, ds


def _world_to_velo_for_index(base: Kitti360Dataset, sample) -> Tuple[str, int, torch.Tensor]:
    # map dataset index -> (sequence, frame)
    seq, frame_id, _is_right = base._datapoints[sample.index]

    calibs = base._calibs
    T_cam_to_pose = torch.as_tensor(calibs["T_cam_to_pose"]["00"], dtype=torch.float32)
    T_velo_to_pose = torch.as_tensor(calibs["T_velo_to_pose"], dtype=torch.float32)

    camtoworld = sample.camtoworld.to(torch.float32)
    pose_to_world = camtoworld @ torch.linalg.inv(T_cam_to_pose)

    velo_to_world = pose_to_world @ T_velo_to_pose
    world_to_velo = torch.linalg.inv(velo_to_world)
    return str(seq), int(frame_id), world_to_velo


def _transform_world_points_to_velo(points_world: np.ndarray, world_to_velo: torch.Tensor) -> np.ndarray:
    pts = torch.from_numpy(points_world.astype(np.float32))
    ones = torch.ones((pts.shape[0], 1), dtype=torch.float32)
    pts_h = torch.cat([pts, ones], dim=1)  # (N,4)
    out = (world_to_velo.to(torch.float32) @ pts_h.t()).t()[:, :3]
    return out.cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_npz", type=str, required=True, help="Path to MapAnything cache .npz containing points_world")
    p.add_argument("--cache_key", type=str, default="points_world", help="Key inside npz")

    p.add_argument("--voxel_gt_root", type=str, default="/data/lmh_data/KITTI360/s4c_labels")

    # data
    p.add_argument("--kitti360_data_path", type=str, default="/data/lmh_data/KITTI360")
    p.add_argument("--kitti360_pose_path", type=str, default="/data/lmh_data/KITTI360/poses")
    p.add_argument(
        "--pseudo_seg_path",
        type=str,
        default="/data/lmh_data/KITTI360/panoptic_deeplab_R101_os32_cityscapes_hr",
    )
    p.add_argument("--split_file", type=str, default="")

    p.add_argument("--max_points", type=int, default=200000, help="Optional cap for init points")
    p.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    cache_path = Path(args.cache_npz)
    if not cache_path.exists():
        raise FileNotFoundError(str(cache_path))

    # Extract dataset index from cache filename if possible: e.g. 00000000.npz
    try:
        cache_index = int(cache_path.stem)
    except Exception as e:
        raise ValueError(f"Cannot parse cache index from filename stem: {cache_path.stem}") from e

    base, ds = _build_dataset(args)

    sample = ds[cache_index]
    seq, frame_id, world_to_velo = _world_to_velo_for_index(base, sample)

    npz = np.load(str(cache_path))
    if args.cache_key not in npz:
        raise KeyError(f"npz has keys {list(npz.keys())}, missing '{args.cache_key}'")
    points_world = np.asarray(npz[args.cache_key]).reshape(-1, 3).astype(np.float32)

    if args.max_points > 0 and points_world.shape[0] > args.max_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(points_world.shape[0], size=int(args.max_points), replace=False)
        points_world = points_world[idx]

    points_velo = _transform_world_points_to_velo(points_world, world_to_velo)

    origin, voxel_size, dims = _voxel_params()
    X, Y, Z = dims
    max_edge = origin + voxel_size * np.array([X, Y, Z], dtype=np.float32)

    # inside-grid ratio for init points in velodyne frame
    inside = (
        (points_velo[:, 0] >= origin[0])
        & (points_velo[:, 0] < max_edge[0])
        & (points_velo[:, 1] >= origin[1])
        & (points_velo[:, 1] < max_edge[1])
        & (points_velo[:, 2] >= origin[2])
        & (points_velo[:, 2] < max_edge[2])
    )

    gt = _load_gt(Path(args.voxel_gt_root), sequence=seq, frame_id=frame_id)
    gt_int = gt.astype(np.int32, copy=False)
    ignore = gt_int == 255
    observed = ~ignore
    occupied = observed & (gt_int > 0)

    print("=== Compare init points vs GT voxels (common frame: Velodyne) ===")
    print(f"cache_npz={cache_path}")
    print(f"dataset_index={cache_index} -> seq={seq} frame={frame_id}")
    print(f"voxel_grid: origin={origin.tolist()} voxel_size={voxel_size} dims={dims} edges_max={max_edge.tolist()}")

    print("\n[Init points: velodyne]")
    print(f"  N={points_velo.shape[0]} inside_grid={inside.mean():.4f}")
    mn, mx = _bbox_edges_from_points(points_velo)
    print(f"  bbox(min)={mn.tolist()} bbox(max)={mx.tolist()}")
    for i, ax in enumerate("xyz"):
        print("  " + _qstats(points_velo[:, i], f"  {ax}"))

    print("\n[GT voxels: labels]")
    uniq = np.unique(gt_int)
    print(f"  shape={gt.shape} dtype={gt.dtype} uniq_count={len(uniq)} min={int(uniq.min())} max={int(uniq.max())}")
    print(f"  rates: observed={observed.mean():.4f} ignore={ignore.mean():.4f} occupied(label>0)={occupied.mean():.4f}")

    if observed.any():
        mn_e, mx_e = _bbox_edges_from_mask(observed, origin=origin, voxel_size=voxel_size)
        print(f"  observed_bbox_velo_edges(min)={mn_e.tolist()} max={mx_e.tolist()}")
    else:
        print("  observed_bbox_velo_edges: (none)")

    if occupied.any():
        mn_e, mx_e = _bbox_edges_from_mask(occupied, origin=origin, voxel_size=voxel_size)
        print(f"  occupied_bbox_velo_edges(min)={mn_e.tolist()} max={mx_e.tolist()}")
    else:
        print("  occupied_bbox_velo_edges: (none)")


if __name__ == "__main__":
    main()
