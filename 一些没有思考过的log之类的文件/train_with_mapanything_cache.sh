#!/bin/bash
# 使用缓存的 MapAnything 初始化训练
# 预期: Gaussians 数量 600 → 20,000+, IoU 0.0028 → 0.05~0.2

# 不使用 set -e，因为我们需要检查训练命令的退出状态

export PYTHONPATH=/home/lmh/VGM-GS-S4C:${PYTHONPATH}
# 强制设置 CUDA 架构，覆盖可能存在的错误配置
# 注意：必须只包含支持的架构，不能包含 10.0 等不支持的架构
# 先清除可能存在的错误配置（conda 环境可能设置了包含 10.0 的值）
unset TORCH_CUDA_ARCH_LIST
export TORCH_CUDA_ARCH_LIST="8.9"

cd /home/lmh/VGM-GS-S4C

echo "=========================================="
echo "训练配置: MapAnything 缓存 + Free-Space Loss + Dynamic Masking + RGB监督"
echo "=========================================="
echo "Gaussians 初始化: MapAnything (缓存模式)"
echo "点云数量: ~20,000/帧"
echo "Free-Space Loss: λ=0.5"
echo "RGB 监督: 启用 (SSIM λ=0.2)"
echo "Dynamic Masking: 启用"
echo "数据: KITTI-mini seq=0"
echo "=========================================="

# 检查缓存完整性
echo "检查 MapAnything 缓存..."
CACHE_DIR="/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache"
SPLIT_FILE="ssc_gs/splits/kitti360_mini_train_files.txt"
if [ -f "$SPLIT_FILE" ]; then
    SPLIT_COUNT=$(wc -l < "$SPLIT_FILE")
    CACHE_COUNT=$(ls -1 "$CACHE_DIR"/*.npz 2>/dev/null | wc -l)
    echo "训练帧数: $SPLIT_COUNT"
    echo "缓存文件数: $CACHE_COUNT"
    if [ "$CACHE_COUNT" -lt "$SPLIT_COUNT" ]; then
        echo "⚠️  警告: 缓存文件数 ($CACHE_COUNT) < 训练帧数 ($SPLIT_COUNT)"
        echo "   某些帧可能缺少缓存，训练可能失败"
    else
        echo "✅ 缓存完整性检查通过"
    fi
else
    echo "⚠️  警告: 无法找到 split 文件 $SPLIT_FILE"
fi
echo ""

# 运行训练，捕获退出状态
if python ssc_gs/ff_train.py \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --kitti360_pose_path /home/lmh/KITTI-mini/poses \
  --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \
  --split_file ssc_gs/splits/kitti360_mini_train_files.txt \
  --data_fc 1 \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  --mapanything_cached_only \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mask_dynamic_objects \
  --include_keyframe_supervision \
  --supervise_rgb \
  --ssim_lambda 0.2 \
  --epochs 50 \
  --batch_size 1 \
  --ckpt_dir checkpoints/checkpoints_seq0_mapanything \
  --log_every 10 \
  --save_every 400 \
  --lr 1e-4 \
  --sem_lambda 1.0 \
  --smooth_lambda 0.01 \
  --width 640 \
  --height 192 \
  --num_workers 2 \
  2>&1 | tee train_mapanything_$(date +%Y%m%d_%H%M%S).log; then
  echo ""
  echo "✅ 训练完成！"
  echo "下一步: 评估 (sigma_cutoff=0.05)"
  echo ""
  echo "运行评估:"
  echo "bash evaluate_mapanything.sh"
else
  echo ""
  echo "❌ 训练失败！请检查日志文件。"
  exit 1
fi

