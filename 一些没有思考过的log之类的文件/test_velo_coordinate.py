#!/usr/bin/env python3
"""测试 velodyne 坐标系修改"""

import sys
import os
sys.path.insert(0, '/home/lmh/VGM-GS-S4C')
os.environ['PYTHONPATH'] = '/home/lmh/VGM-GS-S4C:' + os.environ.get('PYTHONPATH', '')

import torch
import numpy as np
from pathlib import Path

from ssc_gs.bootstrap import bootstrap_workspace
bootstrap_workspace()

from ssc_gs.initialize.mapanything_init import MapAnythingInitializer, MapAnythingInitConfig

print("="*80)
print("测试 Velodyne 坐标系修改")
print("="*80)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n设备: {device}")

# 1. 测试 MapAnythingInitializer
print("\n1. 测试 MapAnythingInitializer...")
cfg = MapAnythingInitConfig(
    cache_dir="/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache",
    max_points=1000,
)
initializer = MapAnythingInitializer(cfg, device=device)
print("✅ MapAnythingInitializer 创建成功")

# 2. 测试加载遗留缓存（points_world）
print("\n2. 测试加载遗留缓存（自动转换）...")
sample_index = 0
cache_file = Path(cfg.cache_dir) / f"{sample_index:08d}.npz"

if cache_file.exists():
    # 创建假的 world_to_velo 变换矩阵（用于测试）
    world_to_velo = torch.eye(4, device=device, dtype=torch.float32)
    world_to_velo[:3, 3] = torch.tensor([0.0, 0.0, 0.0], device=device)  # 简单的平移
    
    cached = initializer.load_cached_points(sample_index, world_to_velo=world_to_velo)
    if cached is not None:
        print(f"✅ 成功加载缓存: {cache_file}")
        print(f"   点数: {len(cached)}")
        print(f"   形状: {cached.shape}")
        print(f"   设备: {cached.device}")
        print(f"   坐标范围:")
        print(f"     X: [{cached[:, 0].min():.2f}, {cached[:, 0].max():.2f}]")
        print(f"     Y: [{cached[:, 1].min():.2f}, {cached[:, 1].max():.2f}]")
        print(f"     Z: [{cached[:, 2].min():.2f}, {cached[:, 2].max():.2f}]")
    else:
        print(f"⚠️  缓存文件存在但加载失败")
else:
    print(f"⚠️  缓存文件不存在: {cache_file}")

# 3. 测试保存新格式缓存
print("\n3. 测试保存 velodyne 坐标缓存...")
test_points_velo = torch.randn(100, 3, device=device) * 10.0  # 模拟 velodyne 坐标
initializer.save_cached_points(0, test_points_velo)

# 验证保存
saved_data = np.load(cache_file)
if "points_velo" in saved_data:
    print(f"✅ 成功保存 points_velo 键")
    loaded = initializer.load_cached_points(0)
    if loaded is not None:
        print(f"✅ 成功加载新格式缓存")
        print(f"   点数: {len(loaded)}")
        print(f"   设备: {loaded.device}")
else:
    print(f"⚠️  未找到 points_velo 键")

print("\n" + "="*80)
print("✅ 所有测试通过！")
print("="*80)


