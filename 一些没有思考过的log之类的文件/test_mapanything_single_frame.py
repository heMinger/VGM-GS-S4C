#!/usr/bin/env python3
"""测试 MapAnything 处理原始分辨率单帧图像"""

import sys
import os
import torch
import cv2
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, '/home/lmh/VGM-GS-S4C')
os.environ['PYTHONPATH'] = '/home/lmh/VGM-GS-S4C:' + os.environ.get('PYTHONPATH', '')

from ssc_gs.initialize.mapanything_init import MapAnythingInitializer, MapAnythingInitConfig

def load_kitti_data(data_path, sequence, frame_id):
    """加载 KITTI-360 的图像、位姿和相机参数"""
    
    # 1. 加载图像
    img_path = os.path.join(data_path, "data_2d_raw", sequence, "image_00", "data_rect", f"{frame_id:010d}.png")
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")
    
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)  # (3, H, W)
    
    print(f"✅ 加载图像: {img_path}")
    print(f"   分辨率: {img_tensor.shape[2]}×{img_tensor.shape[1]} (W×H)")
    
    # 2. 加载位姿
    pose_path = os.path.join(data_path, "poses", sequence, "poses.txt")
    if not os.path.exists(pose_path):
        raise FileNotFoundError(f"Pose file not found: {pose_path}")
    
    # 读取位姿文件
    poses_raw = np.loadtxt(pose_path)
    # KITTI-360 poses: frame_id r00 r01 r02 t0 r10 r11 r12 t1 r20 r21 r22 t2
    # 找到对应帧
    frame_poses = poses_raw[poses_raw[:, 0] == frame_id]
    if len(frame_poses) == 0:
        raise ValueError(f"Frame {frame_id} not found in poses.txt")
    
    pose_row = frame_poses[0, 1:]  # 去掉 frame_id
    # 构建 4x4 矩阵
    pose_mat = np.eye(4)
    pose_mat[0, :] = [pose_row[0], pose_row[1], pose_row[2], pose_row[3]]
    pose_mat[1, :] = [pose_row[4], pose_row[5], pose_row[6], pose_row[7]]
    pose_mat[2, :] = [pose_row[8], pose_row[9], pose_row[10], pose_row[11]]
    
    c2w = torch.from_numpy(pose_mat).float()
    print(f"✅ 加载位姿: {pose_path}")
    print(f"   Frame {frame_id} pose:\n{c2w[:3, 3]}")  # 打印平移部分
    
    # 3. 加载相机内参
    calib_path = os.path.join(data_path, "calibration", "perspective.txt")
    if not os.path.exists(calib_path):
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")
    
    # 读取相机内参（简化版，假设 image_00）
    # KITTI-360 perspective.txt 格式:
    # P_rect_00: fx 0 cx 0 0 fy cy 0 0 0 1 0
    with open(calib_path, 'r') as f:
        for line in f:
            if line.startswith('P_rect_00:'):
                parts = line.strip().split()
                P = np.array([float(x) for x in parts[1:]]).reshape(3, 4)
                K_px = P[:3, :3]  # 像素级内参
                break
    
    # 转换为 S4C 的 normalized K
    H, W = img_tensor.shape[1], img_tensor.shape[2]
    K_norm = torch.from_numpy(K_px.copy()).float()
    K_norm[0, :] /= W  # fx, cx 归一化
    K_norm[1, :] /= H  # fy, cy 归一化
    
    print(f"✅ 加载相机内参: {calib_path}")
    print(f"   K_norm:\n{K_norm}")
    
    return img_tensor, K_norm, c2w, img_path


def test_mapanything(data_path, sequence, frame_id, ckpt_dir):
    """测试 MapAnything 推理"""
    
    print("\n" + "="*80)
    print("MapAnything 原始分辨率单帧测试")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📍 设备: {device}")
    
    # 1. 加载数据
    print("\n📂 加载数据...")
    img_tensor, K_norm, c2w, img_path = load_kitti_data(data_path, sequence, frame_id)
    
    # 2. 初始化 MapAnything
    print("\n🔧 初始化 MapAnything...")
    
    # 检查是否有预训练权重
    if not os.path.exists(ckpt_dir):
        print(f"⚠️  权重目录不存在: {ckpt_dir}")
        print("   将尝试从 HuggingFace 下载...")
        local_files_only = False
    else:
        print(f"✅ 发现本地权重: {ckpt_dir}")
        local_files_only = True
    
    # 检查缓存
    cache_dir = "/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache"
    cache_file = os.path.join(cache_dir, f"{frame_id:08d}.npz")
    has_cache = os.path.exists(cache_file)
    
    if has_cache:
        print(f"✅ 发现缓存: {cache_file}")
        print("   测试两种模式: 1) 使用缓存  2) 重新推理")
    else:
        print(f"⚠️  无缓存: {cache_file}")
        print("   将进行实时推理")
    
    cfg = MapAnythingInitConfig(
        hf_model_name="facebook/map-anything-apache",
        cache_dir=cache_dir,
        max_points=20000,
        use_amp=True,
        amp_dtype="bf16",
        local_files_only=local_files_only,
    )
    
    try:
        initializer = MapAnythingInitializer(cfg, device)
        print("✅ MapAnythingInitializer 创建成功")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return
    
    # 3. 测试模式 1: 使用缓存（如果有）
    if has_cache:
        print("\n" + "-"*80)
        print("模式 1: 加载缓存点云")
        print("-"*80)
        
        try:
            points_cached = initializer.load_cached_points(frame_id)
            if points_cached is not None:
                print(f"✅ 成功加载缓存点云")
                print(f"   点数: {len(points_cached)}")
                print(f"   形状: {points_cached.shape}")
                print(f"   范围 X: [{points_cached[:, 0].min():.2f}, {points_cached[:, 0].max():.2f}]")
                print(f"   范围 Y: [{points_cached[:, 1].min():.2f}, {points_cached[:, 1].max():.2f}]")
                print(f"   范围 Z: [{points_cached[:, 2].min():.2f}, {points_cached[:, 2].max():.2f}]")
                
                # 统计分布
                x_range = points_cached[:, 0].max() - points_cached[:, 0].min()
                y_range = points_cached[:, 1].max() - points_cached[:, 1].min()
                z_range = points_cached[:, 2].max() - points_cached[:, 2].min()
                print(f"   空间范围: X={x_range:.2f}m, Y={y_range:.2f}m, Z={z_range:.2f}m")
                
                # 检查是否在合理范围内（KITTI-360 典型范围）
                if x_range > 100 or y_range > 100 or z_range > 50:
                    print("   ⚠️  点云范围偏大，可能包含远距离点")
                else:
                    print("   ✅ 点云范围合理")
            else:
                print("❌ 缓存加载返回 None")
        except Exception as e:
            print(f"❌ 缓存加载失败: {e}")
    
    # 4. 测试模式 2: 实时推理（强制重新计算）
    print("\n" + "-"*80)
    print("模式 2: MapAnything 实时推理（原始分辨率）")
    print("-"*80)
    
    try:
        print("🚀 开始推理...")
        print(f"   输入图像: {img_tensor.shape[2]}×{img_tensor.shape[1]} (原始分辨率)")
        
        points_inferred = initializer.infer_points_from_window(
            images_m11_chw=[],  # 不使用 resized 图像
            images_raw_01_chw=[img_tensor],  # 使用原始分辨率
            K_norm_list=[K_norm],
            camtoworld_list=[c2w],
            image_paths=[img_path],  # 优先使用文件路径
            sample_index=frame_id,
            force_recompute=True,  # 强制重新推理
            cached_only=False,
        )
        
        print(f"✅ MapAnything 推理成功！")
        print(f"   输出点数: {len(points_inferred)}")
        print(f"   点云形状: {points_inferred.shape}")
        print(f"   设备: {points_inferred.device}")
        print(f"   数据类型: {points_inferred.dtype}")
        
        # 统计
        points_np = points_inferred.cpu().numpy()
        print(f"\n📊 点云统计:")
        print(f"   X: [{points_np[:, 0].min():.2f}, {points_np[:, 0].max():.2f}] mean={points_np[:, 0].mean():.2f}")
        print(f"   Y: [{points_np[:, 1].min():.2f}, {points_np[:, 1].max():.2f}] mean={points_np[:, 1].mean():.2f}")
        print(f"   Z: [{points_np[:, 2].min():.2f}, {points_np[:, 2].max():.2f}] mean={points_np[:, 2].mean():.2f}")
        
        # 空间覆盖
        x_span = points_np[:, 0].max() - points_np[:, 0].min()
        y_span = points_np[:, 1].max() - points_np[:, 1].min()
        z_span = points_np[:, 2].max() - points_np[:, 2].min()
        print(f"   空间覆盖: {x_span:.2f}m × {y_span:.2f}m × {z_span:.2f}m")
        
        # 深度分布
        depths = np.linalg.norm(points_np, axis=1)
        print(f"   深度: min={depths.min():.2f}m, max={depths.max():.2f}m, mean={depths.mean():.2f}m")
        print(f"   深度分位数: 10%={np.percentile(depths, 10):.2f}m, 50%={np.percentile(depths, 50):.2f}m, 90%={np.percentile(depths, 90):.2f}m")
        
        # 密度
        volume = x_span * y_span * z_span
        density = len(points_np) / volume if volume > 0 else 0
        print(f"   点密度: {density:.2f} points/m³")
        
        # 与缓存对比
        if has_cache:
            points_cached = initializer.load_cached_points(frame_id)
            if points_cached is not None:
                print(f"\n🔍 与缓存对比:")
                print(f"   缓存点数: {len(points_cached)}")
                print(f"   新推理点数: {len(points_inferred)}")
                diff_ratio = abs(len(points_inferred) - len(points_cached)) / len(points_cached) * 100
                print(f"   差异: {diff_ratio:.1f}%")
                
                if diff_ratio < 5:
                    print("   ✅ 一致性良好（差异 < 5%）")
                elif diff_ratio < 20:
                    print("   ⚠️  存在差异（5% < 差异 < 20%）")
                else:
                    print("   ❌ 差异较大（> 20%），可能推理设置不同")
        
        # 保存可视化（可选）
        save_vis = False
        if save_vis:
            output_path = f"/home/lmh/VGM-GS-S4C/mapanything_test_frame{frame_id:06d}.npz"
            np.savez_compressed(
                output_path,
                points=points_np,
                frame_id=frame_id,
                image_shape=img_tensor.shape,
            )
            print(f"\n💾 保存结果: {output_path}")
        
        print("\n" + "="*80)
        print("✅ 测试完成！")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ 推理失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 测试参数
    data_path = "/home/lmh/KITTI-mini"
    sequence = "2013_05_28_drive_0000_sync"
    frame_id = 1  # 第一帧
    ckpt_dir = "/home/lmh/VGM-GS-S4C/map-anything/ckpt"
    
    test_mapanything(data_path, sequence, frame_id, ckpt_dir)

