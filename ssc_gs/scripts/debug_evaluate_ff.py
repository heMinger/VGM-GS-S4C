#!/usr/bin/env python3
"""Debug script for FF model evaluation.

This script analyzes each step of the evaluation pipeline to identify
why IoU might be extremely low (10^-3 level).

Key checkpoints:
1. Model loading and checkpoint inspection
2. Input data (image, poses, calibration)
3. MapAnything initialization points
4. Model output (Gaussians: position, opacity, semantics)
5. Coordinate transformations (world -> velodyne)
6. Voxelization process
7. Comparison with ground truth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ssc_gs.bootstrap import bootstrap_workspace
bootstrap_workspace()

from s4c.scripts.benchmarks.sscbench.point_utils import get_fov_mask
from s4c.scripts.benchmarks.sscbench.sscbench_dataset import SSCBenchDataset

from ssc_gs.ff.scene_model import FFSceneModel, FFSceneConfig
from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec, splat_gaussians_to_voxels_gaussian_kernel

from ssc_gs.initialize.mapanything_init import MapAnythingInitConfig, MapAnythingInitializer

from ssc_gs.scripts.evaluate_model_sscbench import (
    _load_label_maps,
    _load_kitti360_poses,
    _nearest_pose,
    convert_voxels,
)


def print_separator(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def analyze_tensor(name: str, t: torch.Tensor, show_histogram: bool = False):
    """Print detailed statistics about a tensor."""
    t_np = t.detach().cpu().numpy().flatten()
    print(f"\n  [{name}]")
    print(f"    Shape: {tuple(t.shape)}")
    print(f"    Dtype: {t.dtype}")
    print(f"    Range: [{t_np.min():.6g}, {t_np.max():.6g}]")
    print(f"    Mean:  {t_np.mean():.6g}")
    print(f"    Std:   {t_np.std():.6g}")
    
    if len(t_np) > 0:
        percentiles = [0, 10, 25, 50, 75, 90, 99, 100]
        pct_values = np.percentile(t_np, percentiles)
        pct_str = ", ".join([f"p{p}={v:.4g}" for p, v in zip(percentiles, pct_values)])
        print(f"    Percentiles: {pct_str}")
    
    # Check for NaN/Inf
    nan_count = np.isnan(t_np).sum()
    inf_count = np.isinf(t_np).sum()
    if nan_count > 0 or inf_count > 0:
        print(f"    ⚠️  WARNING: NaN={nan_count}, Inf={inf_count}")


def analyze_3d_points(name: str, points: torch.Tensor, grid: VoxelGridSpec):
    """Analyze 3D points and their coverage in the voxel grid."""
    pts = points.detach().cpu().numpy()
    
    print(f"\n  [{name}]")
    print(f"    Count: {len(pts)}")
    print(f"    X range: [{pts[:, 0].min():.2f}, {pts[:, 0].max():.2f}]")
    print(f"    Y range: [{pts[:, 1].min():.2f}, {pts[:, 1].max():.2f}]")
    print(f"    Z range: [{pts[:, 2].min():.2f}, {pts[:, 2].max():.2f}]")
    
    # Check grid coverage
    origin = np.array(grid.origin)
    dims = np.array(grid.dims_xyz)
    voxel_size = grid.voxel_size
    grid_max = origin + dims * voxel_size
    
    print(f"\n    Grid bounds: X[{origin[0]:.1f}, {grid_max[0]:.1f}], "
          f"Y[{origin[1]:.1f}, {grid_max[1]:.1f}], Z[{origin[2]:.1f}, {grid_max[2]:.1f}]")
    
    inside_x = (pts[:, 0] >= origin[0]) & (pts[:, 0] < grid_max[0])
    inside_y = (pts[:, 1] >= origin[1]) & (pts[:, 1] < grid_max[1])
    inside_z = (pts[:, 2] >= origin[2]) & (pts[:, 2] < grid_max[2])
    inside_all = inside_x & inside_y & inside_z
    
    print(f"    Inside grid: {inside_all.sum()} / {len(pts)} ({100*inside_all.mean():.1f}%)")
    print(f"    Inside X: {inside_x.mean()*100:.1f}%, Y: {inside_y.mean()*100:.1f}%, Z: {inside_z.mean()*100:.1f}%")
    
    if inside_all.sum() == 0:
        print("    ⚠️  WARNING: NO POINTS INSIDE GRID! Check coordinate transform.")


def visualize_voxel_comparison(pred_occ: np.ndarray, gt_occ: np.ndarray, fov: np.ndarray, 
                                save_path: str, title: str = ""):
    """Create visualization comparing predicted and GT occupancy."""
    # Take middle Z slice
    z_mid = pred_occ.shape[2] // 2
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Pred occupancy (BEV)
    pred_bev = pred_occ[:, :, z_mid]
    axes[0].imshow(pred_bev.T, origin='lower', cmap='Blues')
    axes[0].set_title(f'Predicted Occupancy\n(Z={z_mid}, occ={pred_bev.sum()})')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    
    # GT occupancy (BEV)
    gt_bev = (gt_occ[:, :, z_mid] > 0) & (gt_occ[:, :, z_mid] != 255)
    axes[1].imshow(gt_bev.T, origin='lower', cmap='Greens')
    axes[1].set_title(f'GT Occupancy\n(Z={z_mid}, occ={gt_bev.sum()})')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    
    # FOV mask
    fov_bev = fov[:, :, z_mid]
    axes[2].imshow(fov_bev.T, origin='lower', cmap='Grays')
    axes[2].set_title(f'FOV Mask\n(Z={z_mid})')
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    
    # Overlap
    overlap = np.zeros((*pred_bev.shape, 3))
    overlap[:, :, 0] = pred_bev.astype(float)  # Red: pred
    overlap[:, :, 1] = gt_bev.astype(float)    # Green: GT
    axes[3].imshow(np.transpose(overlap, (1, 0, 2)), origin='lower')
    axes[3].set_title('Overlap\n(Red=Pred, Green=GT, Yellow=TP)')
    axes[3].set_xlabel('X')
    axes[3].set_ylabel('Y')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"    Saved visualization to: {save_path}")


def main():
    parser = argparse.ArgumentParser("Debug FF evaluation pipeline")
    parser.add_argument("--sscbench_data_root", "-ssc", type=str, required=True)
    parser.add_argument("--voxel_gt_path", "-vgt", type=str, required=True)
    parser.add_argument("--checkpoint", "-cp", type=str, required=True)
    parser.add_argument("--sequences", type=int, nargs="+", default=[0])
    parser.add_argument("--resolution", type=int, nargs=2, default=[192, 640])
    parser.add_argument("--pose_root", type=str, default=None)
    parser.add_argument("--mapanything_cache_dir", type=str, default="")
    parser.add_argument("--mapanything_cached_only", action="store_true")
    parser.add_argument("--sample_idx", type=int, default=0, help="Which sample to analyze")
    parser.add_argument("--output_dir", type=str, default="debug_output")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--sigma_cutoff", type=float, default=0.25)
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # =========================================================================
    print_separator("1. CHECKPOINT INSPECTION")
    # =========================================================================
    
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"  ❌ Checkpoint not found: {ckpt_path}")
        return
    
    print(f"  Loading: {ckpt_path}")
    payload = torch.load(str(ckpt_path), map_location=device)
    
    print(f"  Keys in checkpoint: {list(payload.keys())}")
    print(f"  Global step: {payload.get('global_step', 'N/A')}")
    
    if 'extra' in payload and 'args' in payload['extra']:
        train_args = payload['extra']['args']
        print(f"\n  Training arguments:")
        important_args = ['lr', 'epochs', 'batch_size', 'free_space_lambda', 
                         'sem_lambda', 'smooth_lambda', 'voxel_reg_weight',
                         'init_opacity', 'width', 'height']
        for k in important_args:
            if k in train_args:
                print(f"    {k}: {train_args[k]}")
        
        # Check critical training settings
        if train_args.get('free_space_lambda', 0) == 0:
            print(f"\n  ⚠️  WARNING: free_space_lambda=0! This is critical for occupancy learning.")
    
    # Model loading
    model = FFSceneModel(FFSceneConfig(init_opacity=0.1)).to(device)
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    print(f"\n  Model loaded: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"    Missing keys (first 5): {missing[:5]}")
    model.eval()
    
    # =========================================================================
    print_separator("2. DATASET & CALIBRATION")
    # =========================================================================
    
    dataset = SSCBenchDataset(
        data_path=args.sscbench_data_root,
        voxel_gt_path=args.voxel_gt_path,
        sequences=tuple(int(s) for s in args.sequences),
        target_image_size=tuple(args.resolution),
        return_stereo=False,
        frame_count=1,
        color_aug=False,
    )
    
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Sequences: {args.sequences}")
    
    # Calibration
    calibs = dataset._calibs
    T_cam_to_pose = torch.as_tensor(calibs["T_cam_to_pose"]["00"], dtype=torch.float32)
    T_velo_to_pose = torch.as_tensor(calibs["T_velo_to_pose"], dtype=torch.float32)
    T_velo_to_cam = torch.as_tensor(calibs["T_velo_to_cam"]["00"], dtype=torch.float32)
    
    print(f"\n  Calibration matrices:")
    print(f"    T_cam_to_pose:\n{T_cam_to_pose.numpy()}")
    print(f"    T_velo_to_pose:\n{T_velo_to_pose.numpy()}")
    print(f"    T_velo_to_cam:\n{T_velo_to_cam.numpy()}")
    
    # =========================================================================
    print_separator("3. SAMPLE DATA")
    # =========================================================================
    
    sample_idx = min(args.sample_idx, len(dataset) - 1)
    seq, frame_id, _is_right = dataset._datapoints[sample_idx]
    data = dataset[sample_idx]
    
    print(f"  Sample index: {sample_idx}")
    print(f"  Sequence: {seq}, Frame: {frame_id}")
    
    if data is None:
        print("  ❌ Data is None! Sample may be invalid.")
        return
    
    # Image
    img0 = data["imgs"][0]
    if not torch.is_tensor(img0):
        img0 = torch.tensor(img0)
    print(f"\n  Image shape: {img0.shape}")
    print(f"  Image range: [{img0.min():.3f}, {img0.max():.3f}]")
    
    # Save input image
    img_vis = ((img0.permute(1, 2, 0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    plt.imsave(str(output_dir / "input_image.png"), img_vis)
    print(f"  Saved input image to: {output_dir / 'input_image.png'}")
    
    # Projection matrix
    K0 = torch.as_tensor(data["projs"][0], dtype=torch.float32, device=device)
    print(f"\n  Projection matrix K (normalized):\n{K0.cpu().numpy()}")
    
    # GT voxels
    label_maps = _load_label_maps()
    target = convert_voxels(data["voxel_gt"][0].astype(int), label_maps["sscbench_to_label"])
    fov_mask = get_fov_mask().reshape(256, 256, 32)
    
    gt_occ = (target > 0) & (target != 255) & fov_mask.astype(bool)
    print(f"\n  GT voxels shape: {target.shape}")
    print(f"  GT occupancy rate: {gt_occ.mean()*100:.2f}%")
    print(f"  GT occupied voxels: {gt_occ.sum()}")
    
    # =========================================================================
    print_separator("4. POSE & COORDINATE TRANSFORMS")
    # =========================================================================
    
    pose_root = Path(args.pose_root) if args.pose_root else (Path(args.voxel_gt_path).resolve().parent / "poses")
    poses_cache = _load_kitti360_poses(pose_root, str(seq))
    pose_to_world_np = _nearest_pose(poses_cache, int(frame_id))
    
    if pose_to_world_np is None:
        print("  ⚠️  WARNING: Pose not found, using identity!")
        pose_to_world_np = np.eye(4, dtype=np.float32)
    
    pose_to_world = torch.as_tensor(pose_to_world_np, dtype=torch.float32)
    velo_to_world = pose_to_world @ T_velo_to_pose
    world_to_velo = torch.linalg.inv(velo_to_world).to(device)
    cam_to_world = (pose_to_world @ T_cam_to_pose).to(device)
    
    print(f"  pose_to_world translation: {pose_to_world[:3, 3].numpy()}")
    print(f"  cam_to_world translation: {cam_to_world[:3, 3].cpu().numpy()}")
    print(f"  velo_to_world translation: {velo_to_world[:3, 3].numpy()}")
    
    # =========================================================================
    print_separator("5. MAPANYTHING INITIALIZATION")
    # =========================================================================
    
    grid = VoxelGridSpec()
    init_points_velo = None
    
    if args.mapanything_cache_dir:
        map_cfg = MapAnythingInitConfig(
            cache_dir=str(args.mapanything_cache_dir),
            max_points=20000,
        )
        map_init = MapAnythingInitializer(map_cfg, device=device)
        
        # Cache key
        import re
        if isinstance(seq, (int, np.integer)):
            seq_id_int = int(seq)
        else:
            m = re.search(r"drive_(\d{4})_sync", str(seq))
            seq_id_int = int(m.group(1)) if m else 0
        sample_index = seq_id_int * 1_000_000 + int(frame_id)
        
        cache_path = map_init.cache_path(sample_index)
        print(f"  Cache path: {cache_path}")
        print(f"  Cache exists: {cache_path.exists()}")
        
        if cache_path.exists():
            try:
                init_points_velo = map_init.infer_points_from_window(
                    images_m11_chw=[img0.to(device)],
                    K_norm_list=[K0],
                    camtoworld_list=[cam_to_world],
                    world_to_velo=world_to_velo,
                    sample_index=sample_index,
                    cached_only=args.mapanything_cached_only,
                )
                
                if init_points_velo is not None:
                    analyze_3d_points("MapAnything init points (velodyne)", init_points_velo, grid)
                else:
                    print("  ⚠️  MapAnything returned None!")
            except Exception as e:
                print(f"  ❌ MapAnything error: {e}")
        else:
            print("  ⚠️  Cache not found, skipping MapAnything init")
    else:
        print("  MapAnything cache not specified, using self-encoding")
    
    # =========================================================================
    print_separator("6. MODEL FORWARD PASS")
    # =========================================================================
    
    img0 = img0.to(device)
    
    with torch.no_grad():
        out = model(
            imgs_m11_chw=[img0],
            Ks_norm=[K0],
            camtoworlds=[cam_to_world],
            encoder_index=0,
            supervise_indices=[],
            init_points_velo=init_points_velo,
            velo_to_world=velo_to_world.to(device),
            T_velo_to_cam=T_velo_to_cam.to(device),
            voxel_grid=grid,
        )
    
    print(f"\n  Model output keys: {list(out.keys())}")
    
    # Analyze outputs
    analyze_tensor("means_velo (Gaussian centers)", out["means_velo"])
    analyze_3d_points("means_velo (in grid)", out["means_velo"], grid)
    
    analyze_tensor("means_world", out["means_world"])
    analyze_tensor("opacities", out["opacities"])
    analyze_tensor("scales", out["scales"])
    analyze_tensor("sem_logits", out["sem_logits"])
    
    # Semantic predictions
    sem_probs = torch.softmax(out["sem_logits"], dim=-1)
    pred_classes = sem_probs.argmax(dim=-1)
    unique_classes, counts = torch.unique(pred_classes, return_counts=True)
    print(f"\n  Predicted semantic classes distribution:")
    for cls, cnt in zip(unique_classes.cpu().numpy(), counts.cpu().numpy()):
        print(f"    Class {cls}: {cnt} ({100*cnt/len(pred_classes):.1f}%)")
    
    # Opacity distribution check
    opacities = out["opacities"]
    high_opacity = (opacities > 0.5).sum().item()
    low_opacity = (opacities < 0.1).sum().item()
    print(f"\n  Opacity distribution:")
    print(f"    High (>0.5): {high_opacity} ({100*high_opacity/len(opacities):.1f}%)")
    print(f"    Low (<0.1): {low_opacity} ({100*low_opacity/len(opacities):.1f}%)")
    
    # =========================================================================
    print_separator("7. VOXELIZATION")
    # =========================================================================
    
    means_velo = out["means_velo"]
    scales = out["scales"]
    opacities = out["opacities"].view(-1, 1)
    sem_probs = torch.softmax(out["sem_logits"], dim=-1)
    
    print(f"\n  Voxelizing {len(means_velo)} Gaussians...")
    print(f"  Grid spec: origin={grid.origin}, dims={grid.dims_xyz}, voxel_size={grid.voxel_size}")
    
    _sigma_sum, sigma, sem_vox = splat_gaussians_to_voxels_gaussian_kernel(
        means_xyz=means_velo,
        opacities=opacities,
        scales_xyz=scales,
        sem_probs=sem_probs,
        grid=grid,
        max_radius=3,
    )
    
    # Convert to (X, Y, Z) format
    sigma_xyz = sigma.permute(2, 1, 0).contiguous()
    sigmas = sigma_xyz.detach().cpu().numpy()
    
    analyze_tensor("sigma (voxel occupancy)", sigma_xyz)
    
    # Occupancy at different thresholds
    print(f"\n  Occupancy at different thresholds:")
    for thresh in [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        occ = sigmas > thresh
        print(f"    σ > {thresh}: {occ.sum()} voxels ({100*occ.mean():.4f}%)")
    
    # =========================================================================
    print_separator("8. IoU CALCULATION")
    # =========================================================================
    
    # Apply FOV mask
    pred_occ = sigmas > args.sigma_cutoff
    valid_mask = (target != 255) & fov_mask.astype(bool)
    
    gt_occ_valid = (target > 0) & valid_mask
    pred_occ_valid = pred_occ & valid_mask
    
    tp = (pred_occ_valid & gt_occ_valid).sum()
    fp = (pred_occ_valid & ~gt_occ_valid).sum()
    fn = (~pred_occ_valid & gt_occ_valid).sum()
    tn = (~pred_occ_valid & ~gt_occ_valid & valid_mask).sum()
    
    iou = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    
    print(f"\n  Occupancy IoU (σ > {args.sigma_cutoff}):")
    print(f"    TP: {tp}")
    print(f"    FP: {fp}")
    print(f"    FN: {fn}")
    print(f"    TN: {tn}")
    print(f"    IoU: {iou:.6f}")
    print(f"    Precision: {precision:.6f}")
    print(f"    Recall: {recall:.6f}")
    
    print(f"\n  GT occupied voxels (in valid mask): {gt_occ_valid.sum()}")
    print(f"  Pred occupied voxels (in valid mask): {pred_occ_valid.sum()}")
    
    if iou < 0.01:
        print(f"\n  ⚠️  IoU is extremely low! Possible causes:")
        
        if pred_occ_valid.sum() == 0:
            print("    - Predicted occupancy is ZERO (no voxels above threshold)")
            print("    - Try lowering sigma_cutoff or check model opacity output")
        
        inside_ratio = (out["means_velo"][:, 0] >= grid.origin[0]).float().mean()
        if inside_ratio < 0.1:
            print("    - Very few points inside grid, check coordinate transform")
        
        if out["opacities"].max() < 0.5:
            print("    - Max opacity is low, model may not have learned occupancy")
    
    # =========================================================================
    print_separator("9. VISUALIZATION")
    # =========================================================================
    
    visualize_voxel_comparison(
        pred_occ, target, fov_mask,
        str(output_dir / "voxel_comparison.png"),
        f"Sample {sample_idx} (seq={seq}, frame={frame_id})\nIoU={iou:.6f}"
    )
    
    # Save 3D points for visualization
    pts_np = out["means_velo"].detach().cpu().numpy()
    np.save(str(output_dir / "means_velo.npy"), pts_np)
    np.save(str(output_dir / "opacities.npy"), out["opacities"].detach().cpu().numpy())
    np.save(str(output_dir / "sigmas.npy"), sigmas)
    np.save(str(output_dir / "gt_voxels.npy"), target)
    print(f"\n  Saved debug data to: {output_dir}")
    
    # =========================================================================
    print_separator("10. DIAGNOSIS SUMMARY")
    # =========================================================================
    
    issues = []
    
    # Check training config
    if 'extra' in payload and 'args' in payload['extra']:
        train_args = payload['extra']['args']
        if train_args.get('free_space_lambda', 0) == 0:
            issues.append("❌ CRITICAL: free_space_lambda=0 during training")
    
    # Check model outputs
    if out["opacities"].max() < 0.3:
        issues.append(f"⚠️  Max opacity is very low ({out['opacities'].max():.4f})")
    
    if pred_occ.sum() == 0:
        issues.append("❌ No predicted occupied voxels!")
    
    # Check grid coverage
    pts = out["means_velo"].detach().cpu().numpy()
    origin = np.array(grid.origin)
    dims = np.array(grid.dims_xyz)
    grid_max = origin + dims * grid.voxel_size
    inside = ((pts[:, 0] >= origin[0]) & (pts[:, 0] < grid_max[0]) &
              (pts[:, 1] >= origin[1]) & (pts[:, 1] < grid_max[1]) &
              (pts[:, 2] >= origin[2]) & (pts[:, 2] < grid_max[2]))
    if inside.mean() < 0.1:
        issues.append(f"⚠️  Only {inside.mean()*100:.1f}% of points inside grid")
    
    if issues:
        print("\n  🔍 Issues detected:")
        for issue in issues:
            print(f"    {issue}")
    else:
        print("\n  ✓ No obvious issues detected")
    
    print("\n  📋 Recommended next steps:")
    print("    1. Check the visualization at debug_output/voxel_comparison.png")
    print("    2. If pred occupancy is zero/very sparse:")
    print("       - Retrain with --free_space_lambda 0.5")
    print("       - Check if MapAnything points are in correct coordinates")
    print("    3. If IoU is still low after retraining:")
    print("       - Run this debug script on training data")
    print("       - Check coordinate transform (world <-> velodyne)")
    

if __name__ == "__main__":
    main()
