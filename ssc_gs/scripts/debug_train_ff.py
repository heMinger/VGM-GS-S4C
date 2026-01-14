#!/usr/bin/env python3
"""Debug script for FF model training.

This script runs a single training step with detailed logging to identify
issues in the training pipeline.

Key checkpoints:
1. Data loading (images, poses, segmentation labels)
2. MapAnything initialization
3. Model forward pass
4. Loss computation breakdown
5. Gradient flow analysis
6. Rendered output analysis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, List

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

from s4c.datasets.kitti_360.kitti_360_dataset import Kitti360Dataset

from ssc_gs.losses import LossConfig, depth_smoothness, photo_l1_ssim, semantic_nll_from_probs, free_space_loss_depth_based
from ssc_gs.render.gsplat_renderer import GSplatRenderer
from ssc_gs.utils.camera import kitti360_normK_to_pixelK

from ssc_gs.ff.scene_model import FFSceneConfig, FFSceneModel
from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec
from ssc_gs.initialize.mapanything_init import MapAnythingInitConfig, MapAnythingInitializer


def print_separator(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def analyze_tensor(name: str, t: torch.Tensor, indent: int = 2):
    """Print detailed statistics about a tensor."""
    prefix = " " * indent
    t_np = t.detach().cpu().float().numpy().flatten()
    print(f"{prefix}[{name}]")
    print(f"{prefix}  Shape: {tuple(t.shape)}, Dtype: {t.dtype}")
    print(f"{prefix}  Range: [{t_np.min():.6g}, {t_np.max():.6g}], Mean: {t_np.mean():.6g}")
    
    # Check for NaN/Inf
    nan_count = np.isnan(t_np).sum()
    inf_count = np.isinf(t_np).sum()
    if nan_count > 0 or inf_count > 0:
        print(f"{prefix}  ⚠️  WARNING: NaN={nan_count}, Inf={inf_count}")


def visualize_training_step(
    input_img: torch.Tensor,
    gt_seg: torch.Tensor,
    rendered_rgb: torch.Tensor,
    rendered_sem: torch.Tensor,
    save_path: str,
):
    """Visualize one training step."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Input image
    img = ((input_img.permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis('off')
    
    # GT segmentation
    gt = gt_seg.cpu().numpy()
    gt_vis = np.zeros((*gt.shape, 3), dtype=np.uint8)
    # Simple colormap
    for c in range(20):
        mask = gt == c
        gt_vis[mask] = [(c * 37) % 256, (c * 83) % 256, (c * 127) % 256]
    gt_vis[gt == 255] = [0, 0, 0]
    axes[0, 1].imshow(gt_vis)
    axes[0, 1].set_title("GT Segmentation")
    axes[0, 1].axis('off')
    
    # Rendered RGB
    rgb = rendered_rgb.detach().cpu().numpy()
    rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
    axes[1, 0].imshow(rgb)
    axes[1, 0].set_title("Rendered RGB")
    axes[1, 0].axis('off')
    
    # Rendered semantics
    sem = rendered_sem.detach().argmax(dim=-1).cpu().numpy()
    sem_vis = np.zeros((*sem.shape, 3), dtype=np.uint8)
    for c in range(20):
        mask = sem == c
        sem_vis[mask] = [(c * 37) % 256, (c * 83) % 256, (c * 127) % 256]
    axes[1, 1].imshow(sem_vis)
    axes[1, 1].set_title("Rendered Semantics")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved visualization to: {save_path}")


def main():
    parser = argparse.ArgumentParser("Debug FF training pipeline")
    parser.add_argument("--kitti360_data_path", type=str, default="/home/lmh/KITTI-mini")
    parser.add_argument("--kitti360_pose_path", type=str, default="/home/lmh/KITTI-mini/poses")
    parser.add_argument("--pseudo_seg_path", type=str, default="/home/lmh/KITTI-mini/mask2former_cityscapes_swinl")
    parser.add_argument("--pseudo_seg_subfolder", type=str, default="data_rect")
    parser.add_argument("--mapanything_cache_dir", type=str, default="/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache")
    parser.add_argument("--mapanything_cached_only", action="store_true", default=True)
    
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="debug_train_output")
    parser.add_argument("--device", type=str, default="cuda")
    
    parser.add_argument("--checkpoint", type=str, default="", help="Optional: load existing checkpoint")
    parser.add_argument("--free_space_lambda", type=float, default=0.5)
    parser.add_argument("--free_space_num_samples", type=int, default=64)
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # =========================================================================
    print_separator("1. DATASET LOADING")
    # =========================================================================
    
    target_image_size = (args.height, args.width)
    
    # Auto-generate split file
    from ssc_gs.data.kitti360_split import ensure_kitti360_split_file
    repo_root = Path(__file__).resolve().parents[2]
    split_file = ensure_kitti360_split_file(
        pseudo_seg_root=args.pseudo_seg_path,
        pose_root=args.kitti360_pose_path,
        out_path=str(repo_root / "ssc_gs" / "splits" / "debug_split.txt"),
        # Match the pseudo label folder layout (e.g., data_rect for native-res labels).
        data_folder=str(args.pseudo_seg_subfolder),
    )
    
    ds = Kitti360Dataset(
        data_path=args.kitti360_data_path,
        pose_path=args.kitti360_pose_path,
        split_path=split_file,
        target_image_size=target_image_size,
        return_stereo=False,
        return_depth=False,
        return_fisheye=False,
        return_segmentation=True,
        segmentation_mode="panoptic_deeplab",
        data_segmentation_path=args.pseudo_seg_path,
        segmentation_subfolder=args.pseudo_seg_subfolder,
        frame_count=3,
        dilation=1,
        is_preprocessed=False,
    )
    
    print(f"  Dataset size: {len(ds)}")
    print(f"  Target resolution: {target_image_size}")
    
    # =========================================================================
    print_separator("2. SAMPLE DATA ANALYSIS")
    # =========================================================================
    
    sample_idx = min(args.sample_idx, len(ds) - 1)
    data = ds[sample_idx]
    
    print(f"  Sample index: {sample_idx}")
    print(f"  Data keys: {list(data.keys())}")
    
    imgs = data["imgs"]
    projs = data["projs"]
    poses = data["poses"]
    segs = data["segs_gt"]
    
    print(f"\n  Number of views: {len(imgs)}")
    
    for i, (img, seg) in enumerate(zip(imgs, segs)):
        print(f"\n  View {i}:")
        analyze_tensor(f"image", img)
        if seg is not None:
            seg_t = torch.tensor(seg) if not torch.is_tensor(seg) else seg
            unique_classes = torch.unique(seg_t)
            print(f"    Segmentation shape: {seg_t.shape}")
            print(f"    Segmentation classes: {unique_classes.tolist()}")
            print(f"    Ignore (255) pixels: {(seg_t == 255).sum().item()}")
        else:
            print(f"    ⚠️  Segmentation is None!")
    
    # Save first image
    img0 = imgs[0]
    img_vis = ((img0.permute(1, 2, 0).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    plt.imsave(str(output_dir / "input_view0.png"), img_vis)
    
    # =========================================================================
    print_separator("3. CALIBRATION & TRANSFORMS")
    # =========================================================================
    
    calibs = ds._calibs
    T_velo_to_cam = torch.tensor(calibs["T_velo_to_cam"]["00"], dtype=torch.float32, device=device)
    T_cam_to_pose = torch.tensor(calibs["T_cam_to_pose"]["00"], dtype=torch.float32, device=device)
    T_velo_to_pose = torch.tensor(calibs["T_velo_to_pose"], dtype=torch.float32, device=device)
    cam_to_velo = torch.inverse(T_velo_to_cam)
    
    print(f"  T_velo_to_cam:\n{T_velo_to_cam.cpu().numpy()}")
    
    # Build tensors
    imgs_t = [img.to(device) for img in imgs]
    Ks_t = [torch.tensor(K, dtype=torch.float32, device=device) for K in projs]
    c2w_t = [torch.tensor(P, dtype=torch.float32, device=device) for P in poses]
    
    enc_idx = 0
    c2w_key = c2w_t[enc_idx]
    pose_to_world = c2w_key @ torch.linalg.inv(T_cam_to_pose)
    velo_to_world = pose_to_world @ T_velo_to_pose
    world_to_velo = torch.linalg.inv(velo_to_world)
    
    print(f"\n  Camera 0 position (world): {c2w_key[:3, 3].cpu().numpy()}")
    
    # =========================================================================
    print_separator("4. MAPANYTHING INITIALIZATION")
    # =========================================================================
    
    grid = VoxelGridSpec(voxel_size=0.4, dims_xyz=(128, 128, 32))
    init_points_velo = None
    
    if args.mapanything_cache_dir:
        map_cfg = MapAnythingInitConfig(
            cache_dir=str(args.mapanything_cache_dir),
            max_points=20000,
        )
        map_init = MapAnythingInitializer(map_cfg, device=device)
        
        sample_index = data.get("index", sample_idx)
        if hasattr(sample_index, "__len__"):
            sample_index = int(sample_index[0])
        
        cache_path = map_init.cache_path(sample_index)
        print(f"  Cache path: {cache_path}")
        print(f"  Cache exists: {cache_path.exists()}")
        
        if cache_path.exists():
            try:
                init_points_velo = map_init.infer_points_from_window(
                    images_m11_chw=imgs_t[:3],
                    K_norm_list=Ks_t[:3],
                    camtoworld_list=c2w_t[:3],
                    world_to_velo=world_to_velo,
                    sample_index=sample_index,
                    cached_only=args.mapanything_cached_only,
                )
                
                if init_points_velo is not None:
                    analyze_tensor("MapAnything init points", init_points_velo)
                    print(f"    Point count: {len(init_points_velo)}")
                else:
                    print("  ⚠️  MapAnything returned None!")
            except Exception as e:
                print(f"  ❌ MapAnything error: {e}")
    
    # =========================================================================
    print_separator("5. MODEL INITIALIZATION")
    # =========================================================================
    
    model = FFSceneModel(FFSceneConfig(init_opacity=0.1)).to(device)
    
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"  Loading checkpoint: {args.checkpoint}")
        payload = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(payload["model"], strict=False)
        print(f"  Loaded from step {payload.get('global_step', 'N/A')}")
    else:
        print("  Using freshly initialized model")
    
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # =========================================================================
    print_separator("6. FORWARD PASS")
    # =========================================================================
    
    supervise_indices = [j for j in range(len(imgs_t)) if j != enc_idx]
    
    pred = model(
        imgs_m11_chw=imgs_t,
        Ks_norm=Ks_t,
        camtoworlds=c2w_t,
        encoder_index=enc_idx,
        supervise_indices=supervise_indices,
        init_points_velo=init_points_velo,
        velo_to_world=velo_to_world,
        T_velo_to_cam=T_velo_to_cam,
        voxel_grid=grid,
        voxel_max_radius=3,
    )
    
    print(f"\n  Output keys: {list(pred.keys())}")
    
    analyze_tensor("means_velo", pred["means_velo"])
    analyze_tensor("means_world", pred["means_world"])
    analyze_tensor("opacities", pred["opacities"])
    analyze_tensor("scales", pred["scales"])
    analyze_tensor("rgb", pred["rgb"])
    analyze_tensor("sem_logits", pred["sem_logits"])
    analyze_tensor("voxel_sigma_mean", pred["voxel_sigma_mean"])
    
    # Semantic prediction distribution
    sem_probs = torch.softmax(pred["sem_logits"], dim=-1)
    pred_classes = sem_probs.argmax(dim=-1)
    unique_classes, counts = torch.unique(pred_classes, return_counts=True)
    print(f"\n  Predicted class distribution:")
    for cls, cnt in sorted(zip(unique_classes.cpu().numpy(), counts.cpu().numpy()), key=lambda x: -x[1])[:5]:
        print(f"    Class {cls}: {cnt} ({100*cnt/len(pred_classes):.1f}%)")
    
    # =========================================================================
    print_separator("7. RENDERING & LOSS COMPUTATION")
    # =========================================================================
    
    renderer = GSplatRenderer(width=args.width, height=args.height, packed=True, antialiased=False)
    loss_cfg = LossConfig(ssim_lambda=0.2, sem_lambda=1.0, ignore_index=255)
    
    total_loss = torch.tensor(0.0, device=device)
    loss_photo = torch.tensor(0.0, device=device)
    loss_sem = torch.tensor(0.0, device=device)
    loss_smooth = torch.tensor(0.0, device=device)
    loss_free_space = torch.tensor(0.0, device=device)
    
    for j in supervise_indices:
        imgj = imgs_t[j]
        Hj, Wj = imgj.shape[-2:]
        gt_rgb = ((imgj + 1.0) * 0.5).clamp(0, 1)[None]  # (1,3,H,W)
        
        K_px = kitti360_normK_to_pixelK(Ks_t[j], width=Wj, height=Hj)
        
        renders = renderer.render(
            means=pred["means_world"],
            quats=pred["quats"],
            scales=pred["scales"],
            opacities=pred["opacities"].view(-1),
            rgb=pred["rgb"],
            camtoworld=c2w_t[j],
            K_px=K_px,
            sem_logits=torch.softmax(pred["sem_logits"], dim=-1),
            width=Wj,
            height=Hj,
        )
        
        print(f"\n  View {j} rendering:")
        if renders.rgb is not None:
            analyze_tensor("rendered RGB", renders.rgb, indent=4)
        if renders.depth is not None:
            analyze_tensor("rendered depth", renders.depth, indent=4)
        if renders.alpha is not None:
            analyze_tensor("rendered alpha", renders.alpha, indent=4)
            coverage = (renders.alpha > 0.5).float().mean()
            print(f"      Coverage (alpha > 0.5): {coverage.item()*100:.1f}%")
        if renders.sem_logits is not None:
            analyze_tensor("rendered sem_logits", renders.sem_logits, indent=4)
        
        # Photometric loss
        pred_rgb = renders.rgb.permute(2, 0, 1)[None]
        l_photo = photo_l1_ssim(pred_rgb, gt_rgb, ssim_lambda=loss_cfg.ssim_lambda)
        loss_photo = loss_photo + l_photo

        # Free-space loss (depth-based proxy, same as ff_train.py)
        if (renders.depth is not None) and (renders.alpha is not None) and (float(args.free_space_lambda) > 0):
            rendered_depth_b = renders.depth.permute(2, 0, 1)[None]  # (1,1,H,W)
            rendered_alpha_b = renders.alpha.permute(2, 0, 1)[None]  # (1,1,H,W)
            l_fs = free_space_loss_depth_based(
                rendered_depth=rendered_depth_b,
                rendered_alpha=rendered_alpha_b,
                mask=None,
                num_samples=int(args.free_space_num_samples),
            )
            loss_free_space = loss_free_space + l_fs
        
        # Semantic loss
        target_np = segs[j]
        if target_np is not None:
            if torch.is_tensor(target_np):
                target = target_np.to(device=device)
            else:
                target = torch.tensor(target_np, dtype=torch.int64, device=device)
            
            if target.shape[-2:] != (Hj, Wj):
                target = torch.nn.functional.interpolate(
                    target[None, None].float(), size=(Hj, Wj), mode="nearest"
                ).long()[0, 0]
            
            raw = renders.sem_logits
            if raw is not None:
                raw = raw.permute(2, 0, 1)[None].clamp(min=0)
                denom = raw.sum(dim=1, keepdim=True)
                pred_probs = raw / (denom + 1e-6)
                covered = denom.squeeze(1) > 1e-6
                
                if covered.any():
                    target_b = target[None]
                    target_masked = target_b.clone()
                    target_masked[~covered] = 255
                    
                    l_sem = semantic_nll_from_probs(pred_probs, target_masked, ignore_index=255)
                    loss_sem = loss_sem + l_sem
        
        # Save first supervision view visualization
        if j == supervise_indices[0]:
            visualize_training_step(
                imgj, target, renders.rgb, renders.sem_logits,
                str(output_dir / f"train_step_view{j}.png")
            )
    
    n_sup = len(supervise_indices)
    loss_photo = loss_photo / n_sup
    loss_sem = loss_sem / n_sup
    loss_free_space = loss_free_space / n_sup
    
    # Smoothness loss
    if pred.get("pred_depth") is not None:
        img0_01 = ((imgs_t[enc_idx][None] + 1.0) * 0.5).clamp(0, 1)
        loss_smooth = depth_smoothness(pred["pred_depth"], img0_01)
    
    voxel_reg = pred.get("voxel_sigma_mean", torch.tensor(0.0, device=device))
    
    total_loss = loss_photo + 1.0 * loss_sem + float(args.free_space_lambda) * loss_free_space + 0.01 * loss_smooth
    
    print(f"\n  Loss breakdown:")
    print(f"    Photometric: {loss_photo.item():.6f}")
    print(f"    Semantic:    {loss_sem.item():.6f}")
    print(f"    Free-space:  {loss_free_space.item():.6f} (lambda={float(args.free_space_lambda):g})")
    print(f"    Smoothness:  {loss_smooth.item():.6f}")
    print(f"    Voxel reg:   {voxel_reg.item():.6f}")
    print(f"    Total:       {total_loss.item():.6f}")
    
    # =========================================================================
    print_separator("8. BACKWARD PASS & GRADIENT ANALYSIS")
    # =========================================================================
    
    opt.zero_grad()
    total_loss.backward()
    
    print("\n  Gradient statistics by module:")
    
    grad_stats = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.detach()
            module = name.split('.')[0]
            if module not in grad_stats:
                grad_stats[module] = {'max': 0, 'min': float('inf'), 'mean': 0, 'count': 0}
            
            g_max = grad.abs().max().item()
            g_min = grad.abs().min().item()
            g_mean = grad.abs().mean().item()
            
            grad_stats[module]['max'] = max(grad_stats[module]['max'], g_max)
            grad_stats[module]['min'] = min(grad_stats[module]['min'], g_min)
            grad_stats[module]['mean'] += g_mean
            grad_stats[module]['count'] += 1
    
    for module, stats in sorted(grad_stats.items()):
        avg_mean = stats['mean'] / max(stats['count'], 1)
        status = "✓" if 1e-8 < avg_mean < 1.0 else "⚠️"
        print(f"    {status} {module}: max={stats['max']:.2e}, mean={avg_mean:.2e}")
    
    # Check for vanishing/exploding gradients
    issues = []
    for module, stats in grad_stats.items():
        avg_mean = stats['mean'] / max(stats['count'], 1)
        if avg_mean < 1e-10:
            issues.append(f"⚠️  {module}: vanishing gradients (mean={avg_mean:.2e})")
        elif stats['max'] > 10:
            issues.append(f"⚠️  {module}: potentially exploding gradients (max={stats['max']:.2e})")
    
    if issues:
        print(f"\n  Gradient issues:")
        for issue in issues:
            print(f"    {issue}")
    
    # =========================================================================
    print_separator("9. DIAGNOSIS SUMMARY")
    # =========================================================================
    
    all_issues = []
    
    # Check semantic supervision
    for i, seg in enumerate(segs):
        if seg is None:
            all_issues.append(f"❌ Segmentation for view {i} is None!")
    
    # Check rendering coverage
    if renders.alpha is not None:
        coverage = (renders.alpha > 0.1).float().mean().item()
        if coverage < 0.3:
            all_issues.append(f"⚠️  Low rendering coverage: {coverage*100:.1f}%")
    
    # Check opacity range
    if pred["opacities"].max().item() < 0.3:
        all_issues.append(f"⚠️  Max opacity very low: {pred['opacities'].max().item():.4f}")
    
    # Check loss magnitudes
    if loss_sem.item() < 1e-6:
        all_issues.append(f"⚠️  Semantic loss near zero: {loss_sem.item():.2e}")
    
    if all_issues:
        print("\n  🔍 Issues detected:")
        for issue in all_issues:
            print(f"    {issue}")
    else:
        print("\n  ✓ Training pipeline appears healthy")
    
    print("\n  📋 Key observations:")
    print(f"    - Model outputs {len(pred['means_velo'])} Gaussians")
    print(f"    - Opacity range: [{pred['opacities'].min().item():.4f}, {pred['opacities'].max().item():.4f}]")
    print(f"    - Semantic loss magnitude: {loss_sem.item():.4f}")
    print(f"    - Photometric loss magnitude: {loss_photo.item():.4f}")
    
    print(f"\n  Debug outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
