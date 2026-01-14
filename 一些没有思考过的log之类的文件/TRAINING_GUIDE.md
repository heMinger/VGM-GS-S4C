# 训练指南 - Velodyne 坐标系版本

## 快速开始

### 方法 1: 使用训练脚本（推荐）

```bash
cd /home/lmh/VGM-GS-S4C
bash train_velodyne_coord.sh
```

### 方法 2: 直接运行 Python 命令

```bash
cd /home/lmh/VGM-GS-S4C
conda run -n vgm-gs-s4c python -m ssc_gs.ff_train \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --kitti360_pose_path /home/lmh/KITTI-mini/poses \
  --pseudo_seg_path "" \
  --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_mini_train_files.txt \
  --data_fc 3 \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  --mapanything_max_points 20000 \
  --mapanything_force_recompute \
  --mapanything_local_files_only \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mask_dynamic_objects \
  --include_keyframe_supervision \
  --steps 1000 \
  --batch_size 1 \
  --ckpt_dir /home/lmh/VGM-GS-S4C/checkpoints/velodyne_coord \
  --log_every 10 \
  --save_every 200 \
  --lr 1e-4 \
  --sem_lambda 1.0 \
  --smooth_lambda 0.01 \
  --width 640 \
  --height 192 \
  --num_workers 2 \
  --device cuda
```

## 重要参数说明

### 数据路径
- `--kitti360_data_path`: KITTI-360 数据路径
- `--kitti360_pose_path`: 位姿文件路径
- `--split_file`: 数据集划分文件

### MapAnything 初始化
- `--mapanything_cache_dir`: 缓存目录（velodyne 坐标）
- `--mapanything_max_points`: 最大点数（默认 20000）
- `--mapanything_force_recompute`: **重新生成 velodyne 坐标缓存**（推荐首次使用）
- `--mapanything_local_files_only`: 使用本地 MapAnything 权重
- `--mapanything_cached_only`: 仅使用缓存，不加载模型

### 训练配置
- `--steps`: 训练步数（默认 1000）
- `--epochs`: 训练轮数（覆盖 steps）
- `--lr`: 学习率（默认 1e-4）
- `--batch_size`: 批次大小（默认 1）
- `--ckpt_dir`: 检查点保存目录
- `--save_every`: 每 N 步保存一次
- `--log_every`: 每 N 步打印一次日志

### 损失函数
- `--free_space_lambda`: Free-space loss 权重（推荐 0.5）
- `--free_space_num_samples`: Free-space 采样数（默认 64）
- `--sem_lambda`: 语义损失权重（默认 1.0）
- `--smooth_lambda`: 深度平滑损失权重（默认 0.01）
- `--mask_dynamic_objects`: 屏蔽动态物体

### 渲染
- `--width`: 渲染宽度（默认 640）
- `--height`: 渲染高度（默认 192）

## 缓存管理

### 检查缓存格式

```bash
python -c "
import numpy as np
cache = np.load('/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/00000000.npz')
if 'points_velo' in cache:
    print('✅ Velodyne 坐标格式（新）')
elif 'points_world' in cache:
    print('⚠️  World 坐标格式（旧，会自动转换）')
else:
    print('❌ 未知格式')
"
```

### 重新生成缓存（推荐）

使用 `--mapanything_force_recompute` 重新生成 velodyne 坐标缓存：

```bash
python -m ssc_gs.ff_train \
  --mapanything_force_recompute \
  --steps 0 \  # 只生成缓存，不训练
  ...
```

或者删除旧缓存后重新训练：

```bash
rm -rf /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/*.npz
python -m ssc_gs.ff_train --steps 1000 ...
```

## 训练监控

### 查看日志

训练日志会保存到 `train_velodyne_YYYYMMDD_HHMMSS.log`，包含：
- Loss 值（photo, sem, free_space, smooth）
- 训练进度
- 检查点保存信息

### 检查点

检查点保存在 `--ckpt_dir` 目录：
- `latest.pt`: 最新检查点
- `step_XXXXXXX.pt`: 按步数保存的检查点

### 恢复训练

```bash
python -m ssc_gs.ff_train \
  --resume /path/to/checkpoint.pt \
  --steps 2000 \
  ...
```

## 常见问题

### 1. CUDA 内存不足

减少点数或批次大小：
```bash
--mapanything_max_points 10000 \
--batch_size 1
```

### 2. gsplat 编译错误

这是环境问题，不影响坐标转换功能。如果需要完整训练，需要重新编译 gsplat。

### 3. 缓存格式不匹配

使用 `--mapanything_force_recompute` 重新生成缓存。

## 预期效果

使用 velodyne 坐标系后：
- ✅ 直接对齐评估网格（无转换误差）
- ✅ 数值稳定（坐标范围 0-50 米）
- ✅ **预期 IoU 提升**（更精确的网格对齐）

## 评估训练结果

训练完成后，运行评估：

```bash
python -m ssc_gs.scripts.evaluate_ff_sscbench \
  --checkpoint checkpoints/velodyne_coord/latest.pt \
  --sigma_cutoff 0.05 \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --kitti360_pose_path /home/lmh/KITTI-mini/poses \
  ...
```


