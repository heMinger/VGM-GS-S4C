#!/usr/bin/env python3
"""
测试脚本：统计高斯体体素化后的体素数量和覆盖率

分析内容：
1. 场景中有多少个高斯体
2. 体素化后覆盖了多少个体素
3. 占场景总体素数的比例
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from ssc_gs.ff.gaussian_to_voxel import VoxelGridSpec, splat_gaussians_to_voxels_gaussian_kernel
from ssc_gs.ff.scene_model import FFSceneModel, FFSceneConfig


def analyze_voxelization_stats(
    means_velo: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    sem_logits: torch.Tensor,
    grid: VoxelGridSpec,
    max_radius: int = 3,
) -> dict:
    """分析体素化统计信息
    
    Args:
        means_velo: (P, 3) 高斯体位置（velodyne 坐标系）
        scales: (P, 3) 高斯体尺度
        opacities: (P,) 不透明度
        sem_logits: (P, C) 语义 logits
        grid: 体素网格配置
        max_radius: 最大邻域半径
        
    Returns:
        统计信息字典
    """
    device = means_velo.device
    P = means_velo.shape[0]
    C = sem_logits.shape[1]
    
    # 转换为语义概率
    sem_probs = torch.softmax(sem_logits, dim=-1)
    
    # 执行体素化
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_gaussian_kernel(
        means_xyz=means_velo,
        opacities=opacities.view(-1, 1),
        scales_xyz=scales,
        sem_probs=sem_probs,
        grid=grid,
        max_radius=max_radius,
    )
    
    # 统计信息
    X, Y, Z = grid.dims_xyz
    total_voxels = X * Y * Z
    
    # 覆盖的体素（sigma_sum > 0）
    covered_voxels = (sigma_sum > 1e-6).sum().item()
    coverage_ratio = covered_voxels / total_voxels
    
    # 占用体素（sigma > 0.5，表示高置信度占用）
    occupied_voxels = (sigma > 0.5).sum().item()
    occupancy_ratio = occupied_voxels / total_voxels
    
    # 高斯体统计
    mean_scale = scales.mean(dim=0).cpu().numpy()
    median_scale = scales.median(dim=0).values.cpu().numpy()
    mean_opacity = opacities.mean().item()
    
    # 计算每个高斯体平均覆盖的体素数
    # 近似：根据 scale 计算邻域大小
    voxel_size = grid.voxel_size
    scales_vox = scales / voxel_size  # 转换为体素单位
    r_per_gaussian = torch.ceil(scales_vox.max(dim=1).values * 2.0).clamp(min=1, max=max_radius)
    avg_voxels_per_gaussian = ((2 * r_per_gaussian + 1) ** 3).float().mean().item()
    
    # 体素密度统计
    sigma_sum_flat = sigma_sum.flatten()
    sigma_flat = sigma.flatten()
    non_zero_sigma_sum = sigma_sum_flat[sigma_sum_flat > 1e-6]
    
    stats = {
        "num_gaussians": P,
        "total_voxels": total_voxels,
        "covered_voxels": covered_voxels,
        "coverage_ratio": coverage_ratio,
        "occupied_voxels": occupied_voxels,
        "occupancy_ratio": occupancy_ratio,
        "mean_scale": mean_scale,
        "median_scale": median_scale,
        "mean_opacity": mean_opacity,
        "avg_voxels_per_gaussian": avg_voxels_per_gaussian,
        "sigma_sum_mean": non_zero_sigma_sum.mean().item() if len(non_zero_sigma_sum) > 0 else 0.0,
        "sigma_sum_max": non_zero_sigma_sum.max().item() if len(non_zero_sigma_sum) > 0 else 0.0,
        "sigma_mean": sigma_flat[sigma_flat > 1e-6].mean().item() if (sigma_flat > 1e-6).any() else 0.0,
    }
    
    return stats


def test_from_checkpoint(checkpoint_path: str, grid: VoxelGridSpec, max_radius: int = 3):
    """从检查点加载模型并测试体素化统计"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model = FFSceneModel(FFSceneConfig()).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    
    print(f"✓ 已加载检查点: {checkpoint_path}")
    print(f"✓ 设备: {device}")
    print()
    
    # 注意：这里需要实际的输入数据来运行模型
    # 由于需要数据集，这里只展示如何分析体素化统计
    print("注意：需要提供实际的输入数据（图像、相机参数等）来运行模型")
    print("请使用 test_with_dummy_data() 或提供真实数据")


def test_with_dummy_data(
    num_gaussians: int = 20000,
    grid: VoxelGridSpec = None,
    max_radius: int = 3,
    seed: int = 42,
):
    """使用虚拟数据测试体素化统计"""
    if grid is None:
        grid = VoxelGridSpec(voxel_size=0.4, dims_xyz=(128, 128, 32))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    
    print("=" * 60)
    print("体素化统计测试（使用虚拟数据）")
    print("=" * 60)
    print(f"体素网格配置:")
    print(f"  - 体素大小: {grid.voxel_size}m")
    print(f"  - 网格尺寸: {grid.dims_xyz} (X, Y, Z)")
    print(f"  - 原点: {grid.origin}")
    print(f"  - 总体素数: {grid.dims_xyz[0] * grid.dims_xyz[1] * grid.dims_xyz[2]:,}")
    print()
    
    # 生成虚拟高斯体
    # 在体素网格范围内随机分布
    X, Y, Z = grid.dims_xyz
    origin = torch.tensor(grid.origin, device=device)
    voxel_size = grid.voxel_size
    
    # 计算网格范围
    x_range = (0, X * voxel_size)
    y_range = (origin[1], origin[1] + Y * voxel_size)
    z_range = (origin[2], origin[2] + Z * voxel_size)
    
    # 随机生成位置
    means_velo = torch.rand(num_gaussians, 3, device=device)
    means_velo[:, 0] = means_velo[:, 0] * (x_range[1] - x_range[0]) + x_range[0]
    means_velo[:, 1] = means_velo[:, 1] * (y_range[1] - y_range[0]) + y_range[0]
    means_velo[:, 2] = means_velo[:, 2] * (z_range[1] - z_range[0]) + z_range[0]
    
    # 随机生成尺度和不透明度
    scales = torch.rand(num_gaussians, 3, device=device) * 0.5 + 0.1  # 0.1-0.6m
    opacities = torch.rand(num_gaussians, device=device) * 0.5 + 0.3  # 0.3-0.8
    sem_logits = torch.randn(num_gaussians, 20, device=device)  # 20 类
    
    print(f"生成的高斯体:")
    print(f"  - 数量: {num_gaussians:,}")
    print(f"  - 尺度范围: {scales.min().item():.3f} - {scales.max().item():.3f}m")
    print(f"  - 不透明度范围: {opacities.min().item():.3f} - {opacities.max().item():.3f}")
    print()
    
    # 分析体素化统计
    stats = analyze_voxelization_stats(
        means_velo=means_velo,
        scales=scales,
        opacities=opacities,
        sem_logits=sem_logits,
        grid=grid,
        max_radius=max_radius,
    )
    
    # 打印结果
    print("=" * 60)
    print("体素化统计结果")
    print("=" * 60)
    print(f"高斯体数量: {stats['num_gaussians']:,}")
    print(f"总体素数: {stats['total_voxels']:,}")
    print()
    print(f"覆盖的体素数: {stats['covered_voxels']:,}")
    print(f"覆盖率: {stats['coverage_ratio'] * 100:.2f}%")
    print()
    print(f"占用体素数 (sigma > 0.5): {stats['occupied_voxels']:,}")
    print(f"占用率: {stats['occupancy_ratio'] * 100:.2f}%")
    print()
    print(f"每个高斯体平均覆盖体素数: {stats['avg_voxels_per_gaussian']:.1f}")
    print()
    print(f"高斯体尺度统计:")
    print(f"  - 平均尺度: {stats['mean_scale']}")
    print(f"  - 中位数尺度: {stats['median_scale']}")
    print(f"  - 平均不透明度: {stats['mean_opacity']:.3f}")
    print()
    print(f"体素密度统计:")
    print(f"  - sigma_sum 均值: {stats['sigma_sum_mean']:.4f}")
    print(f"  - sigma_sum 最大值: {stats['sigma_sum_max']:.4f}")
    print(f"  - sigma 均值: {stats['sigma_mean']:.4f}")
    print()
    
    return stats


def main():
    parser = argparse.ArgumentParser("测试体素化统计")
    parser.add_argument("--num_gaussians", type=int, default=20000, help="虚拟高斯体数量")
    parser.add_argument("--voxel_size", type=float, default=0.4, help="体素大小（米）")
    parser.add_argument("--dims_x", type=int, default=128, help="X 维度")
    parser.add_argument("--dims_y", type=int, default=128, help="Y 维度")
    parser.add_argument("--dims_z", type=int, default=32, help="Z 维度")
    parser.add_argument("--max_radius", type=int, default=3, help="最大邻域半径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    grid = VoxelGridSpec(
        voxel_size=args.voxel_size,
        dims_xyz=(args.dims_x, args.dims_y, args.dims_z),
    )
    
    test_with_dummy_data(
        num_gaussians=args.num_gaussians,
        grid=grid,
        max_radius=args.max_radius,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

