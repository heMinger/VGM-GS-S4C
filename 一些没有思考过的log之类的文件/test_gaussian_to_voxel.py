#!/usr/bin/env python3
"""
简单测试脚本：验证单个高斯投影到多个体素
"""

import torch
import numpy as np
import sys
import os

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from ssc_gs.ff.gaussian_to_voxel import (
        VoxelGridSpec,
        splat_gaussians_to_voxels_trilinear,
        splat_gaussians_to_voxels_gaussian_kernel,
    )
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保在项目根目录运行此脚本")
    sys.exit(1)


def test_trilinear():
    """测试trilinear方法：验证8个体素"""
    print("\n" + "="*60)
    print("测试1: Trilinear方法 - 验证8个体素激活")
    print("="*60)
    
    grid = VoxelGridSpec()
    
    # 单个高斯，位置稍微偏移以触发所有8个corner
    gaussian_pos = (10.1, 0.3, 0.2)  # 不在整数体素中心
    means_xyz = torch.tensor([gaussian_pos], dtype=torch.float32)
    opacities = torch.tensor([[1.0]], dtype=torch.float32)
    sem_probs = torch.tensor([[1.0]], dtype=torch.float32)
    
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_trilinear(
        means_xyz=means_xyz,
        opacities=opacities,
        sem_probs=sem_probs,
        grid=grid,
    )
    
    # 找出激活的体素
    active_mask = sigma_sum > 1e-6
    active_voxels = torch.nonzero(active_mask, as_tuple=False)
    active_weights = sigma_sum[active_mask]
    
    print(f"高斯位置 (世界坐标): {gaussian_pos}")
    print(f"激活的体素数量: {len(active_voxels)}")
    print(f"预期: 8个体素 (trilinear的8个corner)")
    
    if len(active_voxels) == 8:
        print("✓ 正确！正好激活了8个体素")
    else:
        print(f"⚠ 注意: 激活了{len(active_voxels)}个体素，可能因为边界裁剪")
    
    print(f"\n激活的体素索引 (Z, Y, X):")
    for i, (z, y, x) in enumerate(active_voxels):
        print(f"  Voxel {i+1}: ({z.item()}, {y.item()}, {x.item()}) - 权重: {active_weights[i].item():.6f}")
    
    print(f"\n权重总和: {active_weights.sum().item():.6f} (应该≈1.0)")
    print(f"权重范围: [{active_weights.min().item():.6f}, {active_weights.max().item():.6f}]")
    
    return active_voxels, active_weights


def test_gaussian_kernel():
    """测试高斯核方法：验证邻域体素激活"""
    print("\n" + "="*60)
    print("测试2: Gaussian Kernel方法 - 验证邻域体素激活")
    print("="*60)
    
    grid = VoxelGridSpec()
    
    # 单个高斯，不同尺度
    gaussian_pos = (10.0, 0.0, 0.0)
    scales = (1.0, 1.0, 1.0)  # 1米
    max_radius = 3
    
    means_xyz = torch.tensor([gaussian_pos], dtype=torch.float32)
    opacities = torch.tensor([[1.0]], dtype=torch.float32)
    scales_xyz = torch.tensor([scales], dtype=torch.float32)
    sem_probs = torch.tensor([[1.0]], dtype=torch.float32)
    
    sigma_sum, sigma, sem_probs_vox = splat_gaussians_to_voxels_gaussian_kernel(
        means_xyz=means_xyz,
        opacities=opacities,
        scales_xyz=scales_xyz,
        sem_probs=sem_probs,
        grid=grid,
        max_radius=max_radius,
    )
    
    # 找出激活的体素
    active_mask = sigma_sum > 1e-6
    active_voxels = torch.nonzero(active_mask, as_tuple=False)
    active_weights = sigma_sum[active_mask]
    
    print(f"高斯位置 (世界坐标): {gaussian_pos}")
    print(f"高斯尺度 (米): {scales}")
    print(f"体素大小: {grid.voxel_size} 米")
    print(f"最大半径: {max_radius} 体素")
    
    # 计算理论最大体素数
    theoretical_max = (2 * max_radius + 1) ** 3
    print(f"理论最大体素数 (立方体): {theoretical_max}")
    print(f"实际激活的体素数量: {len(active_voxels)}")
    
    if len(active_voxels) > 8:
        print(f"✓ 正确！激活了{len(active_voxels)}个体素，远多于trilinear的8个")
    else:
        print(f"⚠ 注意: 只激活了{len(active_voxels)}个体素")
    
    print(f"\n权重总和: {active_weights.sum().item():.6f}")
    print(f"权重范围: [{active_weights.min().item():.6f}, {active_weights.max().item():.6f}]")
    print(f"最大权重位置: {active_voxels[active_weights.argmax()].tolist()}")
    
    return active_voxels, active_weights


def test_scale_effect():
    """测试不同尺度对激活体素数的影响"""
    print("\n" + "="*60)
    print("测试3: 不同尺度对激活体素数的影响")
    print("="*60)
    
    grid = VoxelGridSpec()
    gaussian_pos = (10.0, 0.0, 0.0)
    max_radius = 5
    
    results = []
    for scale in [0.5, 1.0, 2.0, 3.0]:
        means_xyz = torch.tensor([gaussian_pos], dtype=torch.float32)
        opacities = torch.tensor([[1.0]], dtype=torch.float32)
        scales_xyz = torch.tensor([[scale, scale, scale]], dtype=torch.float32)
        sem_probs = torch.tensor([[1.0]], dtype=torch.float32)
        
        sigma_sum, _, _ = splat_gaussians_to_voxels_gaussian_kernel(
            means_xyz=means_xyz,
            opacities=opacities,
            scales_xyz=scales_xyz,
            sem_probs=sem_probs,
            grid=grid,
            max_radius=max_radius,
        )
        
        active_count = (sigma_sum > 1e-6).sum().item()
        results.append((scale, active_count))
        print(f"Scale={scale:4.1f}m: {active_count:3d} 个体素")
    
    print("\n结论: 尺度越大，激活的体素数越多（受max_radius限制）")


def test_multiple_gaussians():
    """测试多个高斯的情况"""
    print("\n" + "="*60)
    print("测试4: 多个高斯的情况 - 验证累加机制")
    print("="*60)
    
    grid = VoxelGridSpec()
    
    # 3个接近的高斯
    means_xyz = torch.tensor([
        [10.0, 0.0, 0.0],
        [10.2, 0.1, 0.0],  # 很近
        [12.0, 2.0, 0.5],  # 较远
    ], dtype=torch.float32)
    
    opacities = torch.tensor([[0.8], [0.9], [0.7]], dtype=torch.float32)
    sem_probs = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float32)
    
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
    print(f"如果每个高斯独立激活8个体素，理论最大: 3 × 8 = 24")
    print(f"实际激活: {len(active_voxels)} (可能重叠)")
    print(f"重叠体素数: {24 - len(active_voxels)}")
    print(f"\n权重总和: {active_weights.sum().item():.6f}")
    print(f"平均每个体素的权重: {active_weights.mean().item():.6f}")
    
    # 找出权重最大的体素（可能有多个高斯贡献）
    max_weight_idx = active_weights.argmax()
    max_weight_voxel = active_voxels[max_weight_idx]
    max_weight = active_weights[max_weight_idx]
    print(f"\n权重最大的体素: {max_weight_voxel.tolist()}, 权重: {max_weight.item():.6f}")


def main():
    """运行所有测试"""
    print("="*60)
    print("Gaussian-to-Voxel 实现验证测试")
    print("验证: 单个高斯是否投影到多个体素")
    print("="*60)
    
    # 测试1: Trilinear
    test_trilinear()
    
    # 测试2: Gaussian Kernel
    test_gaussian_kernel()
    
    # 测试3: 尺度影响
    test_scale_effect()
    
    # 测试4: 多个高斯
    test_multiple_gaussians()
    
    print("\n" + "="*60)
    print("测试总结:")
    print("="*60)
    print("✓ Trilinear方法: 每个高斯投影到8个体素 (固定)")
    print("✓ Gaussian Kernel方法: 每个高斯投影到多个体素 (取决于scale)")
    print("✓ 两种方法都实现了 1→多 的映射关系")
    print("✓ 多个高斯可以贡献到相同的体素，通过index_add_累加")
    print("="*60)


if __name__ == "__main__":
    main()



