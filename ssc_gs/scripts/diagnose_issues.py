#!/usr/bin/env python3
"""
VGM-GS-S4C 问题诊断脚本

用于区分以下问题：
1. 坐标转换问题 - MapAnything 点云与 GT 不对齐
2. 训练不足问题 - 模型没有学会预测 opacity/语义
3. 配置问题 - 高斯体数量/refinement layers 不够

使用方法:
    python ssc_gs/scripts/diagnose_issues.py \
        --checkpoint /path/to/latest.pt \
        --sscbench_data_root /path/to/KITTI-mini \
        --voxel_gt_path /path/to/s4c_labels \
        --mapanything_cache_dir /path/to/cache \
        --num_samples 5
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Bootstrap workspace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ssc_gs.bootstrap import bootstrap_workspace
bootstrap_workspace()

from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec


def load_mapanything_cache(cache_dir: Path, sample_index: int) -> np.ndarray | None:
    """加载 MapAnything 缓存的点云"""
    cache_file = cache_dir / f"sample_{sample_index:08d}.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return data["points_velo"]
    return None


def analyze_point_cloud_vs_gt(
    points_velo: np.ndarray,
    gt_voxels: np.ndarray,
    grid: VoxelGridSpec,
) -> dict:
    """分析点云与 GT 的重叠度"""
    origin = np.array(grid.origin)
    voxel_size = grid.voxel_size
    dims = np.array(grid.dims_xyz)
    
    # 将点云转换为体素索引
    ijk = np.floor((points_velo - origin) / voxel_size).astype(np.int64)
    
    # 过滤有效索引
    valid = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < dims[0]) &
        (ijk[:, 1] >= 0) & (ijk[:, 1] < dims[1]) &
        (ijk[:, 2] >= 0) & (ijk[:, 2] < dims[2])
    )
    ijk_valid = ijk[valid]
    
    # 构建 GT 占用 mask
    gt_occ = (gt_voxels > 0) & (gt_voxels != 255)
    
    # 统计点云落在 GT 占用体素内的比例
    n_in_gt = 0
    for idx in range(len(ijk_valid)):
        ix, iy, iz = ijk_valid[idx]
        if gt_occ[ix, iy, iz]:
            n_in_gt += 1
    
    return {
        "total_points": len(points_velo),
        "points_in_grid": int(valid.sum()),
        "points_in_gt_occupied": n_in_gt,
        "overlap_rate": n_in_gt / max(int(valid.sum()), 1),
        "gt_occupied_voxels": int(gt_occ.sum()),
        "grid_coverage": int(valid.sum()) / max(int(gt_occ.sum()), 1),
    }


def diagnose_checkpoint(checkpoint_path: Path) -> dict:
    """分析 checkpoint 中的训练状态"""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    
    info = {
        "step": ckpt.get("step", "N/A"),
        "epoch": ckpt.get("epoch", "N/A"),
    }
    
    if "train_args" in ckpt:
        args = ckpt["train_args"]
        info["free_space_lambda"] = args.get("free_space_lambda", "N/A")
        info["lr"] = args.get("lr", "N/A")
        info["batch_size"] = args.get("batch_size", "N/A")
        info["epochs"] = args.get("epochs", "N/A")
        info["mapanything_max_points"] = args.get("mapanything_max_points", "N/A")
        info["init_opacity"] = args.get("init_opacity", "N/A")
        info["sem_lambda"] = args.get("sem_lambda", "N/A")
        info["smooth_lambda"] = args.get("smooth_lambda", "N/A")
    
    return info


def print_diagnosis_report(
    ckpt_info: dict,
    cache_stats: list[dict],
    issues: list[str],
    recommendations: list[str],
):
    """打印诊断报告"""
    print("\n" + "=" * 70)
    print("VGM-GS-S4C 问题诊断报告")
    print("=" * 70)
    
    print("\n📋 Checkpoint 信息:")
    for k, v in ckpt_info.items():
        print(f"    {k}: {v}")
    
    print("\n📊 MapAnything 点云与 GT 重叠分析:")
    if cache_stats:
        avg_overlap = np.mean([s["overlap_rate"] for s in cache_stats])
        avg_coverage = np.mean([s["grid_coverage"] for s in cache_stats])
        print(f"    平均重叠率: {avg_overlap*100:.1f}%")
        print(f"    平均覆盖率: {avg_coverage*100:.1f}%")
        print(f"    样本数: {len(cache_stats)}")
        
        for i, s in enumerate(cache_stats):
            print(f"\n    样本 {i}:")
            print(f"        点云总数: {s['total_points']}")
            print(f"        Grid 内点数: {s['points_in_grid']}")
            print(f"        落在 GT 占用内: {s['points_in_gt_occupied']} ({s['overlap_rate']*100:.1f}%)")
            print(f"        GT 占用体素数: {s['gt_occupied_voxels']}")
    else:
        print("    ⚠️  没有找到缓存数据")
    
    print("\n🔍 发现的问题:")
    if issues:
        for issue in issues:
            print(f"    ❌ {issue}")
    else:
        print("    ✅ 未发现明显问题")
    
    print("\n💡 建议:")
    for rec in recommendations:
        print(f"    → {rec}")
    
    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="VGM-GS-S4C 问题诊断")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sscbench_data_root", type=str, required=True)
    parser.add_argument("--voxel_gt_path", type=str, required=True)
    parser.add_argument("--mapanything_cache_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--sequence", type=str, default="2013_05_28_drive_0000_sync")
    args = parser.parse_args()
    
    # 1. 分析 checkpoint
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"❌ Checkpoint 不存在: {ckpt_path}")
        return
    
    ckpt_info = diagnose_checkpoint(ckpt_path)
    
    # 2. 分析 MapAnything 缓存与 GT 重叠
    cache_dir = Path(args.mapanything_cache_dir)
    gt_dir = Path(args.voxel_gt_path) / args.sequence
    
    grid = VoxelGridSpec(
        origin=(0.0, -25.6, -2.0),
        voxel_size=0.2,
        dims_xyz=(256, 256, 32),
    )
    
    cache_stats = []
    for i in range(args.num_samples):
        # 构建 sample_index (与评估脚本一致)
        seq_id = 0  # drive_0000_sync
        sample_index = seq_id * 1_000_000 + i
        
        points = load_mapanything_cache(cache_dir, sample_index)
        if points is None:
            continue
        
        # 加载 GT
        gt_file = gt_dir / f"{i:06d}_1_1.npy"
        if not gt_file.exists():
            continue
        gt = np.load(gt_file)
        
        stats = analyze_point_cloud_vs_gt(points, gt, grid)
        cache_stats.append(stats)
    
    # 3. 诊断问题
    issues = []
    recommendations = []
    
    # 检查 free_space_lambda
    if ckpt_info.get("free_space_lambda", 0) == 0:
        issues.append("free_space_lambda = 0，这是深度塌陷的根因！")
        recommendations.append("重新训练时设置 --free_space_lambda 0.5")
    
    # 检查训练步数
    step = ckpt_info.get("step", 0)
    if isinstance(step, int) and step < 5000:
        issues.append(f"训练步数较少 ({step})，模型可能未充分收敛")
        recommendations.append("增加训练 epochs（建议至少 50-100 epochs）")
    
    # 检查高斯体数量
    max_points = ckpt_info.get("mapanything_max_points", 20000)
    if isinstance(max_points, int) and max_points < 38400:
        issues.append(f"高斯体数量 ({max_points}) 低于 GaussianFormer 建议值 (38400)")
        recommendations.append("设置 --mapanything_max_points 38400")
    
    # 检查点云重叠率
    if cache_stats:
        avg_overlap = np.mean([s["overlap_rate"] for s in cache_stats])
        if avg_overlap < 0.1:
            issues.append(f"点云与 GT 重叠率极低 ({avg_overlap*100:.1f}%)，坐标可能有问题")
            recommendations.append("检查 MapAnything 点云的坐标转换是否正确")
            recommendations.append("检查 T_velo_to_cam 和 pose 是否正确加载")
        elif avg_overlap < 0.3:
            issues.append(f"点云与 GT 重叠率较低 ({avg_overlap*100:.1f}%)")
            recommendations.append("考虑增加 MapAnything 视角数量 (--mapanything_n_views)")
    
    # 通用建议
    if not recommendations:
        recommendations.append("如果 IoU 仍然低，考虑增加训练时间或调整学习率")
    
    recommendations.append("使用 --debug_stats 运行评估脚本查看详细统计信息")
    
    # 4. 输出报告
    print_diagnosis_report(ckpt_info, cache_stats, issues, recommendations)


if __name__ == "__main__":
    main()
