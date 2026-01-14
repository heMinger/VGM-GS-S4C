#!/usr/bin/env python3
"""
可视化演示：单个高斯如何投影到多个体素
展示 VGM-GS-S4C 中 gaussian-to-voxel 实现的一对多映射关系
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass
from typing import Tuple
import sys
import os

# 添加路径以便导入模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ssc_gs.ff.gaussian_to_voxel import (
    VoxelGridSpec,
    splat_gaussians_to_voxels_trilinear,
    splat_gaussians_to_voxels_gaussian_kernel,
)


def analyze_single_gaussian_trilinear(
    gaussian_pos: Tuple[float, float, float],
    opacity: float = 1.0,
    grid: VoxelGridSpec = None,
):
    """分析单个高斯在trilinear方法下激活的体素"""
    if grid is None:
        grid = VoxelGridSpec()
    
    device = torch.device("cpu")
    means_xyz = torch.tensor([gaussian_pos], dtype=torch.float32, device=device)
    opacities = torch.tensor([[opacity]], dtype=torch.float32, device=device)
    sem_probs = torch.tensor([[1.0]], dtype=torch.float32, device=device)  # 单类
    
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_trilinear(
        means_xyz=means_xyz,
        opacities=opacities,
        sem_probs=sem_probs,
        grid=grid,
    )
    
    # 找出所有非零体素
    active_mask = sigma_sum > 1e-6
    active_voxels = torch.nonzero(active_mask, as_tuple=False)
    active_weights = sigma_sum[active_mask]
    
    print(f"\n=== Trilinear 方法分析 ===")
    print(f"高斯位置: {gaussian_pos}")
    print(f"激活的体素数量: {len(active_voxels)}")
    print(f"权重总和: {active_weights.sum().item():.6f}")
    print(f"权重范围: [{active_weights.min().item():.6f}, {active_weights.max().item():.6f}]")
    
    # 转换为numpy用于可视化
    active_voxels_np = active_voxels.cpu().numpy()
    active_weights_np = active_weights.cpu().numpy()
    
    return active_voxels_np, active_weights_np, sigma_sum


def analyze_single_gaussian_gaussian_kernel(
    gaussian_pos: Tuple[float, float, float],
    scales: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    opacity: float = 1.0,
    max_radius: int = 3,
    grid: VoxelGridSpec = None,
):
    """分析单个高斯在高斯核方法下激活的体素"""
    if grid is None:
        grid = VoxelGridSpec()
    
    device = torch.device("cpu")
    means_xyz = torch.tensor([gaussian_pos], dtype=torch.float32, device=device)
    opacities = torch.tensor([[opacity]], dtype=torch.float32, device=device)
    scales_xyz = torch.tensor([scales], dtype=torch.float32, device=device)
    sem_probs = torch.tensor([[1.0]], dtype=torch.float32, device=device)  # 单类
    
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_gaussian_kernel(
        means_xyz=means_xyz,
        opacities=opacities,
        scales_xyz=scales_xyz,
        sem_probs=sem_probs,
        grid=grid,
        max_radius=max_radius,
    )
    
    # 找出所有非零体素
    active_mask = sigma_sum > 1e-6
    active_voxels = torch.nonzero(active_mask, as_tuple=False)
    active_weights = sigma_sum[active_mask]
    
    print(f"\n=== Gaussian Kernel 方法分析 ===")
    print(f"高斯位置: {gaussian_pos}")
    print(f"高斯尺度: {scales}")
    print(f"最大半径: {max_radius}")
    print(f"激活的体素数量: {len(active_voxels)}")
    print(f"权重总和: {active_weights.sum().item():.6f}")
    print(f"权重范围: [{active_weights.min().item():.6f}, {active_weights.max().item():.6f}]")
    
    # 转换为numpy用于可视化
    active_voxels_np = active_voxels.cpu().numpy()
    active_weights_np = active_weights.cpu().numpy()
    
    return active_voxels_np, active_weights_np, sigma_sum


def visualize_3d_splatting(
    active_voxels: np.ndarray,
    active_weights: np.ndarray,
    gaussian_pos: Tuple[float, float, float],
    grid: VoxelGridSpec,
    title: str = "Gaussian to Voxel Splatting",
    save_path: str = None,
):
    """3D可视化体素激活情况"""
    fig = plt.figure(figsize=(12, 5))
    
    # 转换为体素坐标
    origin = np.array(grid.origin)
    voxel_size = grid.voxel_size
    gaussian_voxel = (np.array(gaussian_pos) - origin) / voxel_size
    
    # 子图1: 3D散点图
    ax1 = fig.add_subplot(121, projection='3d')
    
    # 绘制激活的体素，颜色表示权重
    scatter = ax1.scatter(
        active_voxels[:, 2],  # Z
        active_voxels[:, 1],  # Y
        active_voxels[:, 0],  # X
        c=active_weights,
        cmap='hot',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidths=0.5,
    )
    
    # 标记高斯中心位置
    ax1.scatter(
        [gaussian_voxel[2]],
        [gaussian_voxel[1]],
        [gaussian_voxel[0]],
        c='blue',
        s=200,
        marker='*',
        label='Gaussian Center',
        edgecolors='white',
        linewidths=2,
    )
    
    ax1.set_xlabel('Z (voxel index)')
    ax1.set_ylabel('Y (voxel index)')
    ax1.set_zlabel('X (voxel index)')
    ax1.set_title(f'{title}\n激活体素数: {len(active_voxels)}')
    ax1.legend()
    plt.colorbar(scatter, ax=ax1, label='Weight')
    
    # 子图2: 权重分布直方图
    ax2 = fig.add_subplot(122)
    ax2.hist(active_weights, bins=min(20, len(active_weights)), edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Weight Value')
    ax2.set_ylabel('Voxel Count')
    ax2.set_title('权重分布直方图')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n可视化结果已保存到: {save_path}")
    else:
        plt.show()


def compare_methods(
    gaussian_pos: Tuple[float, float, float] = (10.0, 0.0, 0.0),
    scales: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    opacity: float = 1.0,
    max_radius: int = 3,
):
    """对比两种方法"""
    grid = VoxelGridSpec()
    
    print("=" * 60)
    print("单个高斯投影到体素网格的详细分析")
    print("=" * 60)
    
    # Trilinear方法
    voxels_tri, weights_tri, sigma_sum_tri = analyze_single_gaussian_trilinear(
        gaussian_pos=gaussian_pos,
        opacity=opacity,
        grid=grid,
    )
    
    # Gaussian Kernel方法
    voxels_gk, weights_gk, sigma_sum_gk = analyze_single_gaussian_gaussian_kernel(
        gaussian_pos=gaussian_pos,
        scales=scales,
        opacity=opacity,
        max_radius=max_radius,
        grid=grid,
    )
    
    # 可视化对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Gaussian-to-Voxel Splatting 方法对比', fontsize=16, fontweight='bold')
    
    origin = np.array(grid.origin)
    voxel_size = grid.voxel_size
    gaussian_voxel = (np.array(gaussian_pos) - origin) / voxel_size
    
    # Trilinear 3D可视化
    ax1 = fig.add_subplot(221, projection='3d')
    if len(voxels_tri) > 0:
        scatter1 = ax1.scatter(
            voxels_tri[:, 2], voxels_tri[:, 1], voxels_tri[:, 0],
            c=weights_tri, cmap='hot', s=50, alpha=0.6, edgecolors='black', linewidths=0.5
        )
        ax1.scatter(
            [gaussian_voxel[2]], [gaussian_voxel[1]], [gaussian_voxel[0]],
            c='blue', s=200, marker='*', label='Gaussian Center', edgecolors='white', linewidths=2
        )
        plt.colorbar(scatter1, ax=ax1, label='Weight')
    ax1.set_xlabel('Z')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('X')
    ax1.set_title(f'Trilinear: {len(voxels_tri)} 个体素')
    ax1.legend()
    
    # Trilinear 权重分布
    ax2 = fig.add_subplot(222)
    if len(weights_tri) > 0:
        ax2.hist(weights_tri, bins=min(20, len(weights_tri)), edgecolor='black', alpha=0.7, color='orange')
    ax2.set_xlabel('Weight Value')
    ax2.set_ylabel('Voxel Count')
    ax2.set_title('Trilinear 权重分布')
    ax2.grid(True, alpha=0.3)
    
    # Gaussian Kernel 3D可视化
    ax3 = fig.add_subplot(223, projection='3d')
    if len(voxels_gk) > 0:
        scatter2 = ax3.scatter(
            voxels_gk[:, 2], voxels_gk[:, 1], voxels_gk[:, 0],
            c=weights_gk, cmap='hot', s=50, alpha=0.6, edgecolors='black', linewidths=0.5
        )
        ax3.scatter(
            [gaussian_voxel[2]], [gaussian_voxel[1]], [gaussian_voxel[0]],
            c='blue', s=200, marker='*', label='Gaussian Center', edgecolors='white', linewidths=2
        )
        plt.colorbar(scatter2, ax=ax3, label='Weight')
    ax3.set_xlabel('Z')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('X')
    ax3.set_title(f'Gaussian Kernel: {len(voxels_gk)} 个体素 (scale={scales}, r={max_radius})')
    ax3.legend()
    
    # Gaussian Kernel 权重分布
    ax4 = fig.add_subplot(224)
    if len(weights_gk) > 0:
        ax4.hist(weights_gk, bins=min(20, len(weights_gk)), edgecolor='black', alpha=0.7, color='green')
    ax4.set_xlabel('Weight Value')
    ax4.set_ylabel('Voxel Count')
    ax4.set_title('Gaussian Kernel 权重分布')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = 'gaussian_to_voxel_comparison.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n对比可视化已保存到: {save_path}")
    plt.show()
    
    # 打印总结
    print("\n" + "=" * 60)
    print("总结:")
    print("=" * 60)
    print(f"✓ Trilinear方法: 每个高斯投影到 {len(voxels_tri)} 个体素 (固定8个corner)")
    print(f"✓ Gaussian Kernel方法: 每个高斯投影到 {len(voxels_gk)} 个体素 (取决于scale和max_radius)")
    print(f"✓ 两种方法都实现了 1→多 的映射关系")
    print(f"✓ 权重通过 index_add_ 累加到对应的体素上")


def test_multiple_gaussians():
    """测试多个高斯的情况"""
    print("\n" + "=" * 60)
    print("测试多个高斯的情况")
    print("=" * 60)
    
    grid = VoxelGridSpec()
    
    # 创建3个不同位置的高斯
    means_xyz = torch.tensor([
        [10.0, 0.0, 0.0],
        [12.0, 2.0, 0.5],
        [8.0, -2.0, -0.5],
    ], dtype=torch.float32)
    
    opacities = torch.tensor([[0.8], [0.9], [0.7]], dtype=torch.float32)
    sem_probs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=torch.float32)  # 2类
    
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_trilinear(
        means_xyz=means_xyz,
        opacities=opacities,
        sem_probs=sem_probs,
        grid=grid,
    )
    
    active_mask = sigma_sum > 1e-6
    active_voxels = torch.nonzero(active_mask, as_tuple=False)
    active_weights = sigma_sum[active_mask]
    
    print(f"3个高斯总共激活的体素数: {len(active_voxels)}")
    print(f"平均每个高斯激活: {len(active_voxels) / 3:.1f} 个体素")
    print(f"权重总和: {active_weights.sum().item():.6f}")
    print(f"注意: 多个高斯可能贡献到相同的体素，导致体素数 < 3*8")


if __name__ == "__main__":
    # 示例1: 对比两种方法
    print("\n" + "=" * 60)
    print("示例1: 单个高斯在不同方法下的投影")
    print("=" * 60)
    compare_methods(
        gaussian_pos=(10.0, 0.0, 0.0),
        scales=(1.0, 1.0, 1.0),
        opacity=1.0,
        max_radius=3,
    )
    
    # 示例2: 不同尺度的影响
    print("\n" + "=" * 60)
    print("示例2: 不同尺度对激活体素数的影响")
    print("=" * 60)
    for scale in [0.5, 1.0, 2.0]:
        voxels, weights, _ = analyze_single_gaussian_gaussian_kernel(
            gaussian_pos=(10.0, 0.0, 0.0),
            scales=(scale, scale, scale),
            max_radius=5,
        )
        print(f"Scale={scale}: {len(voxels)} 个体素")
    
    # 示例3: 多个高斯
    test_multiple_gaussians()
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)



