from __future__ import annotations

import argparse
import logging
import sys
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

# Workaround: some Python environments install a top-level package named `scripts` (site-packages),
# which can shadow S4C's `s4c/scripts` folder used by SSCBench utilities.
# Ensure we resolve `scripts.*` from the vendored S4C tree.
_s4c_root = _REPO_ROOT / "s4c"
_mod_scripts = sys.modules.get("scripts")
if _mod_scripts is not None:
    mod_file = getattr(_mod_scripts, "__file__", "") or ""
    if "site-packages" in mod_file and (str(_s4c_root) in sys.path):
        sys.modules.pop("scripts", None)
        import importlib

        importlib.invalidate_caches()

# Reuse SSCBench utilities from S4C
from s4c.scripts.benchmarks.sscbench.point_utils import get_fov_mask
from s4c.scripts.benchmarks.sscbench.sscbench_dataset import SSCBenchDataset

from ssc_gs.ff.scene_model import FFSceneModel, FFSceneConfig
from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec, splat_gaussians_to_voxels_gaussian_kernel

from ssc_gs.initialize.mapanything_init import MapAnythingInitConfig, MapAnythingInitializer

# Reuse evaluation logic (metrics + voxelization) from our S4C-compatible evaluator
from ssc_gs.scripts.evaluate_model_sscbench import (
    SIZES,
    _load_label_maps,
    _load_kitti360_poses,
    _nearest_pose,
    compute_occupancy_numbers,
    compute_occupancy_numbers_segmentation,
    convert_voxels,
    identify_additional_invalids,
    voxelize_gaussians_to_sscbench,
)


def _unique_sorted_thresholds(vals: Optional[list[float]]) -> list[float]:
    if not vals:
        return []
    out: list[float] = []
    for v in vals:
        fv = float(v)
        if fv <= 0:
            continue
        out.append(fv)
    # unique while preserving order, then sort
    out = list(dict.fromkeys(out))
    out.sort()
    return out


def _accumulate_occ_sweep(
    *,
    sigmas_xyz: np.ndarray,
    target_xyz: np.ndarray,
    fov_xyz: np.ndarray,
    thresholds: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast per-sample occupancy counts for multiple sigma thresholds.

    Returns arrays (tp, fp, tn, fn) with shape (T,).
    """
    if len(thresholds) == 0:
        raise ValueError("thresholds must be non-empty")

    mask = (target_xyz != 255) & (fov_xyz.astype(bool))
    if not np.any(mask):
        T = len(thresholds)
        z = np.zeros((T,), dtype=np.int64)
        return z, z, z, z

    sig = np.asarray(sigmas_xyz, dtype=np.float32)[mask]
    occ_true = (target_xyz[mask] > 0)

    pos_true = int(np.count_nonzero(occ_true))
    total = int(sig.shape[0])
    neg_true = total - pos_true

    Tn = len(thresholds)
    tp = np.zeros((Tn,), dtype=np.int64)
    fp = np.zeros((Tn,), dtype=np.int64)
    tn = np.zeros((Tn,), dtype=np.int64)
    fn = np.zeros((Tn,), dtype=np.int64)

    # NOTE: thresholds is small (typically <= 10), so looping is fine.
    # We avoid recomputing mask/flattening repeatedly.
    for k, thr in enumerate(thresholds):
        occ_pred = sig > float(thr)
        _tp = int(np.count_nonzero(occ_pred & occ_true))
        _pred_pos = int(np.count_nonzero(occ_pred))
        _fp = _pred_pos - _tp
        _fn = pos_true - _tp
        _tn = neg_true - _fp

        tp[k] = _tp
        fp[k] = _fp
        tn[k] = _tn
        fn[k] = _fn

    return tp, fp, tn, fn


def _resolve_checkpoint_path(cp_arg: str) -> Path:
    p = Path(cp_arg)
    if p.is_file():
        return p
    if p.is_dir():
        latest = p / "latest.pt"
        if latest.exists():
            return latest
        pts = sorted(p.glob("*.pt"))
        if pts:
            return pts[-1]
    raise FileNotFoundError(cp_arg)


def _try_load_processed_img(
    dataset: SSCBenchDataset,
    *,
    seq: str,
    frame_id: int,
) -> Optional[torch.Tensor]:
    """Load+process a single SSCBench image into (3,H,W) [-1,1]."""
    try:
        imgs = dataset.load_images(seq, [int(frame_id)])
        if not imgs:
            return None
        img = dataset.process_img(imgs[0], color_aug_fn=None)
        if not torch.is_tensor(img):
            img = torch.tensor(img)
        return img
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser("SSCBenchmark evaluation (feed-forward GS->voxel)")
    parser.add_argument("--sscbench_data_root", "-ssc", type=str, required=True)
    parser.add_argument("--voxel_gt_path", "-vgt", type=str, required=True)
    parser.add_argument("--checkpoint", "-cp", type=str, required=True, help="FF model checkpoint (dir or .pt)")

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--full", "-f", action="store_true")
    parser.add_argument(
        "--sequences",
        type=int,
        nargs="+",
        default=[9],
        help="KITTI-360 drive ids to evaluate (e.g. 5, 9).",
    )
    parser.add_argument("--resolution", type=int, nargs=2, default=[192, 640])
    parser.add_argument("--native_resolution", action="store_true", help="Use native image resolution (disable resizing). Overrides --resolution.")

    # Optional MapAnything init (recommended; matches ff_train default).
    parser.add_argument(
        "--disable_mapanything_init",
        action="store_true",
        help="Disable MapAnything initialization (fallback to token-grid self-encoding). MapAnything init is ON by default.",
    )
    parser.add_argument(
        "--mapanything_hf_model_name",
        type=str,
        default="facebook/map-anything-apache",
        help="HuggingFace model id or local path for MapAnything.from_pretrained",
    )
    parser.add_argument("--mapanything_cache_dir", type=str, default="mapanything_cache_sscbench", help="Cache directory for MapAnything inferred point clouds")
    parser.add_argument("--mapanything_max_points", type=int, default=38_400, help="Max points (global) returned by MapAnything initializer. GaussianFormer uses 38400 for KITTI-360.")
    parser.add_argument(
        "--mapanything_n_views",
        type=int,
        default=3,
        help="How many temporal views to provide to MapAnything for initialization (default: 3).",
    )
    parser.add_argument(
        "--mapanything_dilation",
        type=int,
        default=1,
        help="Frame step between MapAnything init views (default: 1).",
    )
    parser.add_argument("--mapanything_force_recompute", action="store_true", help="Ignore cached MapAnything results and recompute")
    parser.add_argument(
        "--mapanything_local_files_only",
        action="store_true",
        help="Do not access the network when loading MapAnything weights (requires local HF cache)",
    )
    parser.add_argument(
        "--mapanything_cached_only",
        action="store_true",
        help="Never load MapAnything weights; require cached points to exist",
    )

    parser.add_argument(
        "--init_opacity",
        type=float,
        default=0.1,
        help="Initial opacity used when initializing from external points (probability in (0,1)).",
    )

    # Keep defaults aligned with S4C-compatible evaluator.
    parser.add_argument("--sigma_cutoff", type=float, default=0.25)
    parser.add_argument(
        "--sigma_sweep",
        type=float,
        nargs="*",
        default=None,
        help=(
            "If provided, evaluates occupancy IoU for multiple sigma thresholds in one run. "
            "This reuses the same voxelization output, so it does NOT rerun the model per threshold. "
            "Example: --sigma_sweep 0.25 0.1 0.05 0.02 0.01 0.005"
        ),
    )
    parser.add_argument("--pred_sem_channels", type=int, default=20)
    parser.add_argument("--use_additional_invalids", action="store_true", default=True)

    parser.add_argument(
        "--voxel_mode",
        type=str,
        default="gaussian_kernel",
        choices=("gaussian_kernel", "opacity_sum"),
        help=(
            "How to convert predicted Gaussians into SSCBench voxels. "
            "'gaussian_kernel' (default) spreads each Gaussian to a local voxel neighborhood using its scale. "
            "'opacity_sum' assigns each Gaussian only to its containing voxel (S4C-compatible fallback), "
            "which can be much sparser."
        ),
    )

    parser.add_argument("--voxel_max_radius", type=int, default=3)

    parser.add_argument(
        "--sanity_hard_voxelize",
        action="store_true",
        default=False,
        help=(
            "Sanity check: ignore Gaussian kernel splatting and sigma_cutoff. "
            "Hard-voxelize Gaussian centers into the SSCBench velodyne grid and compute occupancy IoU. "
            "This helps detect coordinate/transform issues (off-grid, wrong frame)."
        ),
    )

    parser.add_argument(
        "--debug_stats",
        action="store_true",
        default=False,
        help="Print per-sample diagnostic stats (ranges, inside-grid ratios, sigma quantiles).",
    )
    parser.add_argument(
        "--debug_first_n",
        type=int,
        default=0,
        help="If >0, only run first N samples and print debug stats for them.",
    )
    parser.add_argument(
        "--clip_init_points_to_grid",
        action="store_true",
        default=False,
        help=(
            "If set, clips MapAnything init_points_velo to the SSCBench voxel grid bounds before feeding the model. "
            "This can help when MapAnything returns many points outside the 51.2m x 51.2m x 6.4m evaluation volume."
        ),
    )

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--strict", type=int, default=1, choices=[0, 1], help="1=strict checkpoint load (default), 0=allow missing/unexpected keys")

    parser.add_argument(
        "--pose_source",
        type=str,
        default="kitti360",
        choices=("kitti360", "none"),
        help="How to get per-frame cam-to-world poses. 'kitti360' loads poses.txt; 'none' uses identity poses.",
    )
    parser.add_argument(
        "--pose_root",
        type=str,
        default=None,
        help="Root containing KITTI-360 pose folders (default: <voxel_gt_path>/../poses).",
    )

    args = parser.parse_args()

    sweep_thresholds = _unique_sorted_thresholds(list(args.sigma_sweep) if args.sigma_sweep is not None else None)
    if sweep_thresholds:
        print(f"[sigma_sweep] thresholds={sweep_thresholds}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    map_init: Optional[MapAnythingInitializer] = None
    if not bool(getattr(args, "disable_mapanything_init", False)):
        map_cfg = MapAnythingInitConfig(
            hf_model_name=str(args.mapanything_hf_model_name),
            cache_dir=str(args.mapanything_cache_dir),
            max_points=int(args.mapanything_max_points),
            local_files_only=bool(args.mapanything_local_files_only),
        )
        map_init = MapAnythingInitializer(map_cfg, device=device)

    pose_root = Path(args.pose_root) if args.pose_root else (Path(args.voxel_gt_path).resolve().parent / "poses")
    poses_cache: Dict[str, Dict[int, np.ndarray]] = {}

    label_maps = _load_label_maps()

    target_res = tuple(args.resolution)
    if args.native_resolution:
        target_res = None

    dataset = SSCBenchDataset(
        data_path=args.sscbench_data_root,
        voxel_gt_path=args.voxel_gt_path,
        sequences=tuple(int(s) for s in args.sequences),
        target_image_size=target_res,
        return_stereo=False,
        frame_count=1,
        color_aug=False,
    )

    fov_mask = get_fov_mask().reshape(256, 256, 32)

    ckpt_path = _resolve_checkpoint_path(args.checkpoint)
    logging.info(f"Loading FF checkpoint: {ckpt_path}")
    payload = torch.load(str(ckpt_path), map_location=device)

    global_step = int(payload.get("global_step", -1))
    if global_step == 0:
        logging.warning(
            "Checkpoint global_step=0 (likely untrained). Expect near-empty predictions and very low IoU. "
            "Double-check --checkpoint points to a trained run."
        )

    model = FFSceneModel(FFSceneConfig(init_opacity=float(args.init_opacity))).to(device)
    strict = bool(int(getattr(args, "strict", 1)) != 0)
    missing, unexpected = model.load_state_dict(payload["model"], strict=strict)
    if (missing or unexpected) and (not strict):
        print(f"[load] non-strict load: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    grid = VoxelGridSpec()

    # Calibration for world<->velo
    calibs = dataset._calibs
    T_cam_to_pose = torch.as_tensor(calibs["T_cam_to_pose"]["00"], dtype=torch.float32)
    T_velo_to_pose = torch.as_tensor(calibs["T_velo_to_pose"], dtype=torch.float32)
    T_velo_to_cam = torch.as_tensor(calibs["T_velo_to_cam"]["00"], dtype=torch.float32)
    cam_to_velo = torch.linalg.inv(T_velo_to_cam)

    thresholds = sweep_thresholds if sweep_thresholds else [float(args.sigma_cutoff)]

    results = {}
    for size in SIZES:
        results[size] = {
            # occupancy counts per threshold
            "tp": np.zeros((len(thresholds),), dtype=np.int64),
            "fp": np.zeros((len(thresholds),), dtype=np.int64),
            "tn": np.zeros((len(thresholds),), dtype=np.int64),
            "fn": np.zeros((len(thresholds),), dtype=np.int64),
            # segmentation counts (computed only for args.sigma_cutoff)
            "tp_seg": np.zeros(15),
            "fp_seg": np.zeros(15),
            "tn_seg": np.zeros(15),
            "fn_seg": np.zeros(15),
        }

    results_hard = None
    if bool(args.sanity_hard_voxelize):
        results_hard = {size: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for size in SIZES}

    eval_len = len(dataset) if args.full else min(len(dataset), int(args.max_samples) if args.max_samples else len(dataset))
    if int(args.debug_first_n) > 0:
        eval_len = min(eval_len, int(args.debug_first_n))
    pbar = tqdm(range(eval_len))

    for i in pbar:
        seq, frame_id, _is_right = dataset._datapoints[i]
        data = dataset[i]
        
        # Skip if image doesn't exist (e.g., ID=0 in KITTI-mini)
        if data is None:
            continue

        # GT: sscbench ids -> label ids
        target = convert_voxels(data["voxel_gt"][0].astype(int), label_maps["sscbench_to_label"])
        if args.use_additional_invalids:
            invalids = identify_additional_invalids(target)
            target[invalids == 1] = 255

        # Pose: pose->world (KITTI-360 poses.txt)
        if args.pose_source == "none":
            pose_to_world_np = np.eye(4, dtype=np.float32)
        else:
            if seq not in poses_cache:
                poses_cache[seq] = _load_kitti360_poses(pose_root, seq)
            pose_to_world_np = _nearest_pose(poses_cache[seq], int(frame_id))
            if pose_to_world_np is None:
                pose_to_world_np = np.eye(4, dtype=np.float32)

        pose_to_world = torch.as_tensor(pose_to_world_np, dtype=torch.float32)
        velo_to_world = pose_to_world @ T_velo_to_pose
        world_to_velo_pose = torch.linalg.inv(velo_to_world).to(device)

        cam_to_world = (pose_to_world @ T_cam_to_pose).to(device)

        # Predict Gaussians from the single image (feed-forward)
        img0 = data["imgs"][0]
        if not torch.is_tensor(img0):
            img0 = torch.tensor(img0)
        img0 = img0.to(device)

        K0 = torch.as_tensor(data["projs"][0], dtype=torch.float32, device=device)

        init_points_velo = None
        if map_init is not None:
            # Build a small temporal window to help MapAnything recover metric scale from known motion.
            n_views = max(int(getattr(args, "mapanything_n_views", 1)), 1)
            dilation = max(int(getattr(args, "mapanything_dilation", 1)), 1)

            imgs_win: list[torch.Tensor] = []
            Ks_win: list[torch.Tensor] = []
            c2w_win: list[torch.Tensor] = []
            img_paths_win: list[str] = []

            for k in range(n_views):
                fid = int(frame_id) + k * dilation
                # IMPORTANT: run MapAnything on the raw rectified image file (data_rect).
                # The SSCBenchDataset "imgs" are resized to (192,640) with aspect distortion, which can
                # severely harm MapAnything's metric depth/scale. Using raw files matches MapAnything's
                # intended preprocessing path (load_images).
                seq_name = str(seq)
                if "drive_" not in seq_name:
                    seq_name = f"2013_05_28_drive_{int(seq):04d}_sync"
                img_path = Path(args.sscbench_data_root) / "data_2d_raw" / seq_name / "image_00" / "data_rect" / f"{int(fid):06d}.png"
                if not img_path.exists():
                    continue

                # pose -> world (nearest available), then cam->world
                if args.pose_source == "none":
                    pose_to_world_k = np.eye(4, dtype=np.float32)
                else:
                    pose_to_world_k = _nearest_pose(poses_cache.get(str(seq), {}), int(fid))
                    if pose_to_world_k is None:
                        if str(seq) not in poses_cache:
                            poses_cache[str(seq)] = _load_kitti360_poses(pose_root, str(seq))
                        pose_to_world_k = _nearest_pose(poses_cache[str(seq)], int(fid))
                    if pose_to_world_k is None:
                        pose_to_world_k = np.eye(4, dtype=np.float32)

                c2w_k = (torch.as_tensor(pose_to_world_k, dtype=torch.float32) @ T_cam_to_pose).to(device)

                # Keep tensor window only as a fallback; MapAnything init uses img_paths_win.
                imgk = _try_load_processed_img(dataset, seq=str(seq), frame_id=fid)
                if imgk is not None:
                    imgs_win.append(imgk.to(device))
                Ks_win.append(K0)
                c2w_win.append(c2w_k)
                img_paths_win.append(str(img_path))

            if len(imgs_win) == 0:
                imgs_win = [img0]
                Ks_win = [K0]
                c2w_win = [cam_to_world]
            if len(img_paths_win) == 0:
                # As a last resort, fall back to processed tensors (may degrade MapAnything scale).
                img_paths_win = []

            # Stable cache key per (sequence, frame_id).
            #
            # IMPORTANT:
            # - Training (`ff_train.py`) uses the KITTI-360 dataset index as sample_index.
            # - Evaluation (`SSCBenchDataset`) uses a DIFFERENT datapoint ordering and length.
            #   Therefore, reusing "dataset index i" here is high-risk: changing --start/--max_samples,
            #   sequences, or even dataset versions can silently cause cache mismatches (wrong frame's
            #   MapAnything points reused for the current frame).
            #
            # To make evaluation caches robust, we key them by (sequence_id, frame_id) instead.
            if isinstance(seq, (int, np.integer)):
                seq_id_int = int(seq)
            else:
                seq_id_int = 0
                m = re.search(r"drive_(\d{4})_sync", str(seq))
                if m is not None:
                    seq_id_int = int(m.group(1))
                else:
                    # fallback: extract last group of digits if present
                    m2 = re.search(r"(\d+)$", str(seq))
                    if m2 is not None:
                        try:
                            seq_id_int = int(m2.group(1))
                        except Exception:
                            seq_id_int = 0

            # frame_id is <= 999999 in KITTI-360, so 1_000_000 spacing is safe.
            sample_index = int(seq_id_int) * 1_000_000 + int(frame_id)

            if bool(args.debug_stats):
                cache_path = map_init.cache_path(sample_index)
                print(
                    f"[debug] mapanything_cache sample_index={sample_index} file={cache_path} exists={cache_path.exists()} "
                    f"(dataset_idx={i}, seq_id_int={seq_id_int} frame_id={int(frame_id)})"
                )

            # Use raw images from dataset if available (avoids resizing issues)
            images_raw_01_chw = []
            if "imgs_raw" in data:
                # data["imgs_raw"] is a list of tensors
                for img in data["imgs_raw"]:
                    if torch.is_tensor(img):
                        images_raw_01_chw.append(img.to(device))
            
            # If we have raw images, prefer them over paths (which might trigger default resizing in load_images)
            if len(images_raw_01_chw) > 0:
                img_paths_win = []

            init_points_velo = map_init.infer_points_from_window(
                images_m11_chw=imgs_win,
                images_raw_01_chw=images_raw_01_chw if len(images_raw_01_chw) > 0 else None,
                K_norm_list=Ks_win,
                camtoworld_list=c2w_win,
                world_to_velo=world_to_velo_pose,  # Convert to velodyne coordinates
                image_paths=img_paths_win,
                sample_index=sample_index,
                force_recompute=bool(args.mapanything_force_recompute),
                cached_only=bool(args.mapanything_cached_only),
            )

            # Optional: clip init points to SSCBench grid bounds to maximize useful points.
            if bool(args.clip_init_points_to_grid) and (init_points_velo is not None) and torch.is_tensor(init_points_velo):
                g = grid
                origin = torch.tensor(g.origin, device=init_points_velo.device, dtype=init_points_velo.dtype)
                voxel = float(g.voxel_size)
                X, Y, Z = map(int, g.dims_xyz)
                maxs = origin + torch.tensor([X * voxel, Y * voxel, Z * voxel], device=init_points_velo.device, dtype=init_points_velo.dtype)
                inside = (
                    (init_points_velo[:, 0] >= origin[0])
                    & (init_points_velo[:, 0] < maxs[0])
                    & (init_points_velo[:, 1] >= origin[1])
                    & (init_points_velo[:, 1] < maxs[1])
                    & (init_points_velo[:, 2] >= origin[2])
                    & (init_points_velo[:, 2] < maxs[2])
                )
                before_n = int(init_points_velo.shape[0])
                init_points_velo = init_points_velo[inside]
                after_n = int(init_points_velo.shape[0])
                if bool(args.debug_stats):
                    print(f"[debug] clip_init_points_to_grid: before={before_n} after={after_n} kept_ratio={(after_n/max(1,before_n)):.3f}")

            if bool(args.debug_stats) and (init_points_velo is not None) and torch.is_tensor(init_points_velo):
                # Diagnose whether the MapAnything init itself is already out-of-grid.
                # This helps separate "bad init points" from "model moved points out of grid".
                ip = init_points_velo.detach()
                # Expected SSCBench velodyne grid bounds (51.2m cube at 0.2m, z from -2 to 4.4).
                ip_inside = (
                    (ip[:, 0] >= 0.0)
                    & (ip[:, 0] < 51.2)
                    & (ip[:, 1] >= -25.6)
                    & (ip[:, 1] < 25.6)
                    & (ip[:, 2] >= -2.0)
                    & (ip[:, 2] < 4.4)
                )
                ip_inside_ratio = float(ip_inside.float().mean().item()) if ip.numel() > 0 else 0.0
                print(
                    f"[debug] init_points_velo N={ip.shape[0]} "
                    f"range_x=[{float(ip[:,0].min()):.2f},{float(ip[:,0].max()):.2f}] "
                    f"range_y=[{float(ip[:,1].min()):.2f},{float(ip[:,1].max()):.2f}] "
                    f"range_z=[{float(ip[:,2].min()):.2f},{float(ip[:,2].max()):.2f}] "
                    f"inside_grid={ip_inside_ratio:.3f}"
                )

        with torch.no_grad():
            out = model(
                imgs_m11_chw=[img0],
                Ks_norm=[K0],
                camtoworlds=[cam_to_world],
                encoder_index=0,
                supervise_indices=[],
                init_points_velo=init_points_velo,
                velo_to_world=velo_to_world,  # For rendering
                T_velo_to_cam=T_velo_to_cam.to(device),  # For voxel interaction
                voxel_grid=grid,  # Voxel grid spec for 3D CNN
            )

            # Gaussians are now directly in velodyne coordinates
            means_velo = out["means_velo"]
            means_world = out["means_world"]  # Also available for debugging
            opacities = out["opacities"].clamp(0, 1)
            sem_logits = out["sem_logits"]

            # ========== DEBUG: 关键输出检查 ==========
            if i < 3:  # 只打印前3个样本
                print(f"\n{'='*60}")
                print(f"[DEBUG] Sample {i}: seq={seq}, frame={frame_id}")
                print(f"{'='*60}")
                
                # 计算 grid 内的高斯 mask（用于过滤有效高斯）
                g = grid
                origin_dbg = torch.tensor(g.origin, device=device, dtype=means_velo.dtype)
                voxel_dbg = float(g.voxel_size)
                X_dbg, Y_dbg, Z_dbg = map(int, g.dims_xyz)
                maxs_dbg = origin_dbg + torch.tensor([X_dbg * voxel_dbg, Y_dbg * voxel_dbg, Z_dbg * voxel_dbg], device=device, dtype=means_velo.dtype)
                inside_grid_mask = (
                    (means_velo[:, 0] >= origin_dbg[0]) & (means_velo[:, 0] < maxs_dbg[0]) &
                    (means_velo[:, 1] >= origin_dbg[1]) & (means_velo[:, 1] < maxs_dbg[1]) &
                    (means_velo[:, 2] >= origin_dbg[2]) & (means_velo[:, 2] < maxs_dbg[2])
                )
                
                # 1. 检查 Gaussian 数量（区分 grid 内外）
                n_total = len(means_velo)
                n_inside = inside_grid_mask.sum().item()
                print(f"\n[1] Gaussian Count: {n_total} total, {n_inside} inside grid ({n_inside/n_total*100:.1f}%)")
                
                # 2. 检查 opacity 分布 (只统计 grid 内的高斯!)
                op = opacities.detach()
                op_inside = op[inside_grid_mask]
                print(f"\n[2] Opacity Distribution (仅 grid 内高斯, n={len(op_inside)}):")
                if len(op_inside) > 0:
                    print(f"    min={op_inside.min():.6f}, max={op_inside.max():.6f}, mean={op_inside.mean():.6f}")
                    print(f"    >0.1: {(op_inside > 0.1).sum().item()} ({(op_inside > 0.1).float().mean()*100:.1f}%)")
                    print(f"    >0.3: {(op_inside > 0.3).sum().item()} ({(op_inside > 0.3).float().mean()*100:.1f}%)")
                    print(f"    >0.5: {(op_inside > 0.5).sum().item()} ({(op_inside > 0.5).float().mean()*100:.1f}%)")
                else:
                    print(f"    ⚠️  没有高斯落在 grid 内!")
                
                # 3. 检查点的位置范围（grid 内高斯）
                mv = means_velo.detach()
                mv_inside = mv[inside_grid_mask]
                print(f"\n[3] means_velo 坐标范围 (仅 grid 内高斯):")
                if len(mv_inside) > 0:
                    print(f"    X: [{mv_inside[:, 0].min():.1f}, {mv_inside[:, 0].max():.1f}]  (grid: [0, 51.2])")
                    print(f"    Y: [{mv_inside[:, 1].min():.1f}, {mv_inside[:, 1].max():.1f}]  (grid: [-25.6, 25.6])")
                    print(f"    Z: [{mv_inside[:, 2].min():.1f}, {mv_inside[:, 2].max():.1f}]  (grid: [-2, 4.4])")
                else:
                    print(f"    ⚠️  没有高斯落在 grid 内!")
                    print(f"    全部高斯范围: X[{mv[:, 0].min():.1f}, {mv[:, 0].max():.1f}] Y[{mv[:, 1].min():.1f}, {mv[:, 1].max():.1f}] Z[{mv[:, 2].min():.1f}, {mv[:, 2].max():.1f}]")
                
                # 4. 检查 scales（grid 内高斯）
                sc = out["scales"].detach()
                sc_inside = sc[inside_grid_mask]
                print(f"\n[4] Scales (仅 grid 内高斯):")
                if len(sc_inside) > 0:
                    print(f"    min={sc_inside.min():.4f}, max={sc_inside.max():.4f}, mean={sc_inside.mean():.4f}")
                else:
                    print(f"    ⚠️  没有高斯落在 grid 内!")
                
                # 5. 检查语义预测分布（grid 内高斯）
                sem_pred = torch.softmax(sem_logits, dim=-1).argmax(dim=-1)
                sem_pred_inside = sem_pred[inside_grid_mask]
                print(f"\n[5] Semantic 预测分布 (仅 grid 内高斯, top 5):")
                if len(sem_pred_inside) > 0:
                    unique, counts = torch.unique(sem_pred_inside, return_counts=True)
                    sorted_idx = counts.argsort(descending=True)[:5]
                    for idx in sorted_idx:
                        cls, cnt = unique[idx].item(), counts[idx].item()
                        print(f"    class {cls}: {cnt} ({cnt/len(sem_pred_inside)*100:.1f}%)")
                else:
                    print(f"    ⚠️  没有高斯落在 grid 内!")
                
                # 5.5 检查高斯与 GT 占用体素的位置重叠度
                gt_occ_mask_dbg = (target > 0) & (target != 255)
                mv_inside = mv[inside_grid_mask.cpu().numpy()]
                if len(mv_inside) > 0:
                    # 将高斯位置转为体素索引
                    origin_np = np.array(g.origin)
                    voxel_size = g.voxel_size
                    # 将 CUDA tensor 转换为 numpy 数组
                    mv_inside_np = mv_inside.cpu().numpy() if isinstance(mv_inside, torch.Tensor) else mv_inside
                    ijk = np.floor((mv_inside_np - origin_np) / voxel_size).astype(np.int64)
                    X_g, Y_g, Z_g = g.dims_xyz
                    valid_idx = (
                        (ijk[:, 0] >= 0) & (ijk[:, 0] < X_g) &
                        (ijk[:, 1] >= 0) & (ijk[:, 1] < Y_g) &
                        (ijk[:, 2] >= 0) & (ijk[:, 2] < Z_g)
                    )
                    ijk_valid = ijk[valid_idx]
                    
                    # 检查这些高斯所在的体素是否在 GT 占用中
                    n_gaussian_in_gt = 0
                    for idx in range(len(ijk_valid)):
                        ix, iy, iz = ijk_valid[idx]
                        if gt_occ_mask_dbg[ix, iy, iz]:
                            n_gaussian_in_gt += 1
                    
                    overlap_rate = n_gaussian_in_gt / max(len(ijk_valid), 1)
                    print(f"\n[5.5] 高斯-GT重叠分析 (关键!):")
                    print(f"    Grid内有效高斯: {len(ijk_valid)}")
                    print(f"    位于GT占用体素内的高斯: {n_gaussian_in_gt} ({overlap_rate*100:.1f}%)")
                    print(f"    GT占用体素总数: {gt_occ_mask_dbg.sum()}")
                    if overlap_rate < 0.1:
                        print(f"    ⚠️  重叠率极低! 高斯位置与GT占用区域不匹配!")
            # ========== END DEBUG ==========

            # No coordinate conversion needed! means_velo is directly in velodyne frame.
            # Compute inside-grid ratio for diagnostics
            g = grid
            origin = torch.tensor(g.origin, device=device, dtype=means_velo.dtype)
            voxel = float(g.voxel_size)
            X, Y, Z = map(int, g.dims_xyz)
            maxs = origin + torch.tensor([X * voxel, Y * voxel, Z * voxel], device=device, dtype=means_velo.dtype)

            inside_grid = (
                (means_velo[:, 0] >= origin[0])
                & (means_velo[:, 0] < maxs[0])
                & (means_velo[:, 1] >= origin[1])
                & (means_velo[:, 1] < maxs[1])
                & (means_velo[:, 2] >= origin[2])
                & (means_velo[:, 2] < maxs[2])
            )

            inside_ratio = float(inside_grid.float().mean().item())
            
            # Keep legacy variables for downstream compatibility
            inside_ratio_pose = inside_ratio
            inside_ratio_cam = inside_ratio
            use_cam_frame = False  # No longer needed with velodyne-native coordinates
            world_to_velo = world_to_velo_pose  # For voxelization functions
            means_velo_common = means_velo

            pred_occ_hard = None
            if results_hard is not None:
                origin_t = torch.tensor(g.origin, device=device, dtype=means_velo_common.dtype)
                voxel = float(g.voxel_size)
                X, Y, Z = map(int, g.dims_xyz)

                ijk = torch.floor((means_velo_common - origin_t[None]) / voxel).to(torch.int64)
                ix, iy, iz = ijk[:, 0], ijk[:, 1], ijk[:, 2]
                inside = (ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) & (iz >= 0) & (iz < Z)
                occ_flat = torch.zeros((X * Y * Z,), device=device, dtype=torch.bool)
                if inside.any():
                    flat = (ix[inside] * (Y * Z) + iy[inside] * Z + iz[inside]).to(torch.int64)
                    occ_flat[flat] = True
                pred_occ_hard = occ_flat.view(X, Y, Z).detach().cpu().numpy()

            if str(args.voxel_mode) == "opacity_sum":
                # NOTE: This is intentionally sparse (hard assignment to the containing voxel).
                sigmas, segs_city = voxelize_gaussians_to_sscbench(
                    means_world=means_world,
                    opacities=opacities,
                    sem_logits=sem_logits,
                    world_to_velo=world_to_velo,
                    sigma_cutoff=float(args.sigma_cutoff),
                    pred_sem_channels=int(args.pred_sem_channels),
                    device=device,
                )
            else:
                # Default: scale-aware Gaussian kernel splat (denser, closer to continuous sigma fields).
                scales = out["scales"]
                sem_probs = torch.softmax(sem_logits, dim=-1)

                means_velo = means_velo_common

                if bool(args.debug_stats):
                    mv = means_velo.detach().cpu().numpy()
                    mw = means_world.detach().cpu().numpy()
                    op_all = opacities.detach().cpu().numpy().reshape(-1)
                    sc_all = out["scales"].detach().cpu().numpy()
                    
                    # 使用 inside_grid mask 过滤，只统计 grid 内的高斯
                    inside_mask_np = inside_grid.detach().cpu().numpy()
                    op = op_all[inside_mask_np] if inside_mask_np.any() else op_all
                    sc = sc_all[inside_mask_np] if inside_mask_np.any() else sc_all
                    n_inside = int(inside_mask_np.sum())
                    n_total = len(op_all)
                    
                    pd = out.get("pred_depth")
                    if pd is not None:
                        pd_np = pd.detach().cpu().numpy().reshape(-1)
                        pd_s = f"pred_depth[min/med/max]={pd_np.min():.2f}/{np.median(pd_np):.2f}/{pd_np.max():.2f}"
                    else:
                        pd_s = "pred_depth[n/a]"

                    c2w_t = cam_to_world.detach().cpu().numpy()

                    print(
                        f"[debug] seq={seq} frame={frame_id} P={n_total} inside_grid={n_inside}({inside_ratio:.3f}) "
                        f"(velodyne-native coordinates)\n"
                        f"        means_world[min]={mw.min(axis=0)} max={mw.max(axis=0)}\n"
                        f"        means_velo[min]={mv.min(axis=0)} max={mv.max(axis=0)}\n"
                        f"        cam_to_world[t]={c2w_t[:3, 3]}\n"
                        f"        opacity(inside)[min/med/mean/p30/p90/max]={op.min():.4g}/{np.median(op):.4g}/{op.mean():.4g}/{np.quantile(op,0.3):.4g}/{np.quantile(op,0.9):.4g}/{op.max():.4g} "
                        f"scales(inside)[m med max]={np.min(sc):.3g}/{np.median(sc):.3g}/{np.max(sc):.3g} {pd_s}"
                    )

                _sigma_sum, sigma, sem_vox = splat_gaussians_to_voxels_gaussian_kernel(
                    means_xyz=means_velo,
                    opacities=opacities.view(-1, 1),
                    scales_xyz=scales,
                    sem_probs=sem_probs,
                    grid=grid,
                    max_radius=int(args.voxel_max_radius),
                )

                # Our splatter returns (Z,Y,X). SSCBench evaluator expects (X,Y,Z).
                sigma_sum_xyz = _sigma_sum.permute(2, 1, 0).contiguous()  # (X,Y,Z)
                sigma_xyz = sigma.permute(2, 1, 0).contiguous()  # (X,Y,Z)
                sigmas = sigma_xyz.detach().cpu().numpy().astype(np.float32)
                occ = sigmas > float(args.sigma_cutoff)

                # ========== DEBUG: 体素化结果检查 (仅 valid_mask 内) ==========
                if i < 3:
                    # 构建有效体素 mask: (target != 255) & fov_mask
                    valid_voxel_mask = (target != 255) & (fov_mask.astype(bool))
                    n_valid_voxels = valid_voxel_mask.sum()
                    n_total_voxels = sigmas.size
                    
                    # 只统计有效体素内的 sigma
                    sigmas_valid = sigmas[valid_voxel_mask]
                    sigma_sum_np = sigma_sum_xyz.detach().cpu().numpy().astype(np.float32)
                    sigma_sum_valid = sigma_sum_np[valid_voxel_mask]
                    
                    print(f"\n[6] 体素化结果 (仅 valid_mask 内, n={n_valid_voxels:,}/{n_total_voxels:,}):")
                    if len(sigmas_valid) > 0:
                        print(f"    sigma: min={sigmas_valid.min():.6f}, max={sigmas_valid.max():.6f}, mean={sigmas_valid.mean():.6f}")
                        print(f"    sigma_sum: min={sigma_sum_valid.min():.6f}, max={sigma_sum_valid.max():.6f}, mean={sigma_sum_valid.mean():.6f}")
                        # sigma 分位数
                        qs = np.quantile(sigmas_valid, [0.5, 0.9, 0.95, 0.99, 0.999])
                        print(f"    sigma quantiles [50/90/95/99/99.9%]: {qs[0]:.4f}/{qs[1]:.4f}/{qs[2]:.4f}/{qs[3]:.4f}/{qs[4]:.4f}")
                    else:
                        print(f"    ⚠️  没有有效体素!")
                    
                    # 不同阈值下的占用体素数（仅 valid_mask 内）
                    print(f"\n[7] 占用体素数 (仅 valid_mask 内, 不同阈值):")
                    for thresh in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]:
                        occ_count_valid = (sigmas_valid > thresh).sum() if len(sigmas_valid) > 0 else 0
                        occ_rate_valid = occ_count_valid / max(len(sigmas_valid), 1)
                        print(f"    σ > {thresh}: {occ_count_valid:,} voxels ({occ_rate_valid*100:.2f}%)")
                    
                    # GT 占用数对比（仅 valid_mask 内）
                    gt_occ_valid = (target > 0) & valid_voxel_mask
                    pred_occ_valid = (sigmas > float(args.sigma_cutoff)) & valid_voxel_mask
                    gt_n = gt_occ_valid.sum()
                    pred_n = pred_occ_valid.sum()
                    print(f"\n[8] 占用对比 (仅 valid_mask 内):")
                    print(f"    GT 占用: {gt_n:,} voxels ({gt_n/max(n_valid_voxels,1)*100:.2f}%)")
                    print(f"    预测占用 (σ > {args.sigma_cutoff}): {pred_n:,} voxels ({pred_n/max(n_valid_voxels,1)*100:.2f}%)")
                    print(f"    预测/GT 比例: {pred_n / max(gt_n, 1):.4f}")
                    
                    # 快速 TP/FP/FN 计算（valid_mask 内）
                    tp = (pred_occ_valid & gt_occ_valid).sum()
                    fp = (pred_occ_valid & ~gt_occ_valid).sum()
                    fn = (~pred_occ_valid & gt_occ_valid).sum()
                    iou = tp / max(tp + fp + fn, 1)
                    prec = tp / max(tp + fp, 1)
                    rec = tp / max(tp + fn, 1)
                    print(f"    TP={tp:,}, FP={fp:,}, FN={fn:,}")
                    print(f"    IoU={iou:.4f}, Precision={prec:.4f}, Recall={rec:.4f}")
                # ========== END DEBUG ==========

                # ========== DEBUG: 有效区域(valid mask)下的TP/FP/FN/Recall ==========
                # NOTE:
                # - 评估的mask是 (target!=255) & fov_mask
                # - FN高意味着：GT占用(>0)但预测σ<=阈值的体素很多（召回低）
                if bool(args.debug_stats):
                    valid_mask = (target != 255) & (fov_mask.astype(bool))
                    gt_occ_valid = ((target > 0) & valid_mask)
                    gt_occ_n = int(np.count_nonzero(gt_occ_valid))
                    valid_n = int(np.count_nonzero(valid_mask))
                    print(f"\n[debug] valid_mask voxels: {valid_n:,}  gt_occ_valid: {gt_occ_n:,}  gt_occ_rate={gt_occ_n/max(1,valid_n):.4f}")

                    # Compute TP/FP/FN per threshold on FULL grid (no size-crop) to diagnose 'empty vs misaligned'.
                    tp_v, fp_v, tn_v, fn_v = _accumulate_occ_sweep(
                        sigmas_xyz=sigmas,
                        target_xyz=target,
                        fov_xyz=fov_mask,
                        thresholds=thresholds,
                    )
                    # Also print predicted occupied voxel counts under valid mask.
                    sig_valid = sigmas[valid_mask]
                    for thr, tp1, fp1, fn1 in zip(thresholds, tp_v, fp_v, fn_v):
                        pred_occ_n = int(np.count_nonzero(sig_valid > float(thr)))
                        prec = float(tp1) / float(tp1 + fp1 + 1e-6)
                        rec = float(tp1) / float(tp1 + fn1 + 1e-6)
                        iou = float(tp1) / float(tp1 + fp1 + fn1 + 1e-6)
                        print(
                            f"[debug] thr={thr:<7g} pred_occ_valid={pred_occ_n:<8,} "
                            f"tp={int(tp1):<8,} fp={int(fp1):<8,} fn={int(fn1):<8,} "
                            f"prec={prec:.4f} rec={rec:.4f} iou={iou:.4f}"
                        )
                # ========== END DEBUG ==========

                if bool(args.debug_stats):
                    # 使用 valid_mask 过滤，只统计有效体素
                    valid_mask_stats = (target != 255) & (fov_mask.astype(bool))
                    s = sigmas[valid_mask_stats]  # 仅有效体素
                    if len(s) > 0:
                        qs = np.quantile(s, [0.0, 0.5, 0.9, 0.99, 0.999]).astype(np.float64)
                        occ_rate = float(np.mean(s > float(args.sigma_cutoff)))
                    else:
                        qs = np.zeros(5)
                        occ_rate = 0.0

                    # Also report pre-squash accumulation statistics (仅有效体素).
                    # sigma = 1 - exp(-sigma_sum)  =>  sigma > c  <=>  sigma_sum > -log(1-c)
                    ssum_full = sigma_sum_xyz.detach().cpu().numpy().astype(np.float32)
                    ssum = ssum_full[valid_mask_stats]  # 仅有效体素
                    if len(ssum) > 0:
                        qss = np.quantile(ssum, [0.0, 0.5, 0.9, 0.99, 0.999]).astype(np.float64)
                        cutoff = float(args.sigma_cutoff)
                        cutoff_sum = float(-np.log(max(1e-12, 1.0 - cutoff)))
                        occ_rate_sum = float(np.mean(ssum > cutoff_sum))
                    else:
                        qss = np.zeros(5)
                        cutoff = float(args.sigma_cutoff)
                        cutoff_sum = float(-np.log(max(1e-12, 1.0 - cutoff)))
                        occ_rate_sum = 0.0

                    # GT occupancy rate under valid mask.
                    gt_occ_mask = (target > 0) & valid_mask_stats
                    gt_occ = float(np.sum(gt_occ_mask) / max(1, np.sum(valid_mask_stats)))
                    print(
                        f"[debug] sigma(valid)[min/med/p90/p99/p99.9]={qs[0]:.3g}/{qs[1]:.3g}/{qs[2]:.3g}/{qs[3]:.3g}/{qs[4]:.3g} "
                        f"occ_rate@cut({args.sigma_cutoff})={occ_rate:.4f} gt_occ_rate(valid)={gt_occ:.4f}"
                    )
                    print(
                        f"[debug] sigma_sum(valid)[min/med/p90/p99/p99.9]={qss[0]:.3g}/{qss[1]:.3g}/{qss[2]:.3g}/{qss[3]:.3g}/{qss[4]:.3g} "
                        f"cut_sum(for sigma>{cutoff:g})={cutoff_sum:.3g} occ_rate_sum@cut_sum={occ_rate_sum:.4f}"
                    )

                sem_xyz = sem_vox.permute(0, 3, 2, 1).contiguous()  # (C,X,Y,Z)
                sem_vox_np = sem_xyz.detach().cpu().numpy()
                segs_city = np.argmax(sem_vox_np, axis=0).astype(np.int32)  # (X,Y,Z)
                # IMPORTANT: do not mark empty voxels as 255 (ignore), because SSCBench occupancy
                # metrics treat y_pred>0 as occupied. Use sky trainId=10 as the "empty" label.
                segs_city[~occ] = 10

        segs_city_int = segs_city.astype(int)

        # convert_voxels expects every value to exist in the mapping dict.
        # Our network can predict up to `pred_sem_channels` indices which may include
        # trainIds not present in the mapping (e.g., 19). Map unknowns to sky=10.
        mapping = label_maps["cityscapes_to_label"]
        keys = np.fromiter(mapping.keys(), dtype=np.int32)
        known = np.isin(segs_city_int, keys)

        # Track ignore voxels separately (should remain ignore=255).
        ignore_mask = segs_city_int == 255

        if (not known.all()) or ignore_mask.any():
            segs_city_int = segs_city_int.copy()
            segs_city_int[~known] = 10
            segs_city_int[ignore_mask] = 10

        segs = convert_voxels(segs_city_int, mapping)
        if ignore_mask.any():
            segs = segs.astype(np.int32, copy=False)
            segs[ignore_mask] = 255

        for size in SIZES:
            num_voxels = int(size // 0.2)

            _segs = segs[:num_voxels, (128 - num_voxels // 2) : (128 + num_voxels // 2), :]
            _target = target[:num_voxels, (128 - num_voxels // 2) : (128 + num_voxels // 2), :]
            _fov = fov_mask[:num_voxels, (128 - num_voxels // 2) : (128 + num_voxels // 2), :]
            _sigmas = sigmas[:num_voxels, (128 - num_voxels // 2) : (128 + num_voxels // 2), :]

            if results_hard is not None and pred_occ_hard is not None:
                _pred_occ = pred_occ_hard[:num_voxels, (128 - num_voxels // 2) : (128 + num_voxels // 2), :]
                _tp_h, _fp_h, _tn_h, _fn_h = compute_occupancy_numbers(
                    _pred_occ.astype(np.int32),
                    _target,
                    _fov,
                    occ_from="segs",
                )
                results_hard[size]["tp"] += int(_tp_h)
                results_hard[size]["fp"] += int(_fp_h)
                results_hard[size]["tn"] += int(_tn_h)
                results_hard[size]["fn"] += int(_fn_h)

            # Occupancy sweep: compute counts for all thresholds with a single mask extraction.
            _tp_v, _fp_v, _tn_v, _fn_v = _accumulate_occ_sweep(
                sigmas_xyz=_sigmas,
                target_xyz=_target,
                fov_xyz=_fov,
                thresholds=thresholds,
            )
            _tp_seg, _fp_seg, _tn_seg, _fn_seg = compute_occupancy_numbers_segmentation(
                _segs, _target, _fov, labels=label_maps["labels"]
            )

            results[size]["tp"] += _tp_v
            results[size]["fp"] += _fp_v
            results[size]["tn"] += _tn_v
            results[size]["fn"] += _fn_v

            results[size]["tp_seg"] += _tp_seg
            results[size]["fp_seg"] += _fp_seg
            results[size]["tn_seg"] += _tn_seg
            results[size]["fn_seg"] += _fn_seg

    # Print summary like S4C
    for size in SIZES:
        tp_v = results[size]["tp"].astype(np.float64)
        fp_v = results[size]["fp"].astype(np.float64)
        fn_v = results[size]["fn"].astype(np.float64)

        iou_occ_v = tp_v / (tp_v + fp_v + fn_v + 1e-6)
        if len(thresholds) == 1:
            print(
                f"size={size}m occ_iou={float(iou_occ_v[0]):.4f} "
                f"tp={int(tp_v[0])} fp={int(fp_v[0])} fn={int(fn_v[0])} "
                f"(sigma_cutoff={thresholds[0]})"
            )
        else:
            best_idx = int(np.argmax(iou_occ_v))
            print(
                f"size={size}m best_occ_iou={float(iou_occ_v[best_idx]):.4f} "
                f"best_sigma={thresholds[best_idx]} "
                f"tp={int(tp_v[best_idx])} fp={int(fp_v[best_idx])} fn={int(fn_v[best_idx])}"
            )
            for thr, iou, tp1, fp1, fn1 in zip(thresholds, iou_occ_v, tp_v, fp_v, fn_v):
                print(f"  sigma={thr:<10g} occ_iou={float(iou):.4f} tp={int(tp1)} fp={int(fp1)} fn={int(fn1)}")

    # Also print semantic (mIoU) summary like SSCBench/S4C (15 classes, weighted & unweighted).
    labels = label_maps["labels"]
    label_ids = list(labels.keys())[1:]  # 1..15
    weights = label_maps.get("weights", {})
    weights_val = np.array([float(weights.get(int(i), 0.0)) for i in label_ids], dtype=np.float64)
    if float(np.sum(weights_val)) <= 0:
        # fallback to uniform
        weights_val = np.ones((len(label_ids),), dtype=np.float64)

    for size in SIZES:
        tp = results[size]["tp_seg"].astype(np.float64)
        fp = results[size]["fp_seg"].astype(np.float64)
        fn = results[size]["fn_seg"].astype(np.float64)

        denom = tp + fp + fn
        iou_seg = np.divide(tp, denom, out=np.zeros_like(tp), where=(denom > 0))

        mean_iou = float(np.mean(iou_seg)) if iou_seg.size else 0.0
        weighted_mean_iou = float(np.sum(weights_val * iou_seg) / np.sum(weights_val))

        print(f"size={size}m mIoU={mean_iou:.4f} w_mIoU={weighted_mean_iou:.4f}")

    if results_hard is not None:
        print("[sanity_hard_voxelize] Gaussian centers hard-voxelized occupancy")
        for size in SIZES:
            tp = float(results_hard[size]["tp"])
            fp = float(results_hard[size]["fp"])
            fn = float(results_hard[size]["fn"])
            iou = tp / (tp + fp + fn + 1e-6)
            print(f"size={size}m hard_occ_iou={iou:.4f} tp={int(tp)} fp={int(fp)} fn={int(fn)}")


if __name__ == "__main__":
    main()
