#!/bin/bash
# 使用 Velodyne 坐标系训练（新版本）
# 优势：直接对齐评估网格，无需坐标转换，预期 IoU 提升

export PYTHONPATH=/home/lmh/VGM-GS-S4C:${PYTHONPATH}

cd /home/lmh/VGM-GS-S4C

echo "=========================================="
echo "训练配置: Velodyne 坐标系 + MapAnything"
echo "=========================================="
echo "坐标系: Velodyne (直接对齐评估网格)"
echo "Gaussians 初始化: MapAnything"
echo "点云数量: ~20,000/帧"
echo "数据: KITTI-mini"
echo "=========================================="

# 检查是否需要重新生成缓存
CACHE_DIR="/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache"
if [ -f "${CACHE_DIR}/00000000.npz" ]; then
    # 检查是否是旧格式（points_world）
    if python -c "import numpy as np; d=np.load('${CACHE_DIR}/00000000.npz'); print('points_velo' in d)" 2>/dev/null | grep -q "True"; then
        echo "✅ 发现 velodyne 坐标缓存，直接使用"
        FORCE_RECOMPUTE=""
    else
        echo "⚠️  发现旧格式缓存（points_world），建议重新生成"
        echo "   使用 --mapanything_force_recompute 重新生成 velodyne 坐标缓存"
        read -p "是否重新生成缓存？(y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            FORCE_RECOMPUTE="--mapanything_force_recompute"
        else
            FORCE_RECOMPUTE=""
            echo "⚠️  将使用旧缓存（会自动转换，但可能影响性能）"
        fi
    fi
else
    echo "⚠️  未找到缓存，将自动生成"
    FORCE_RECOMPUTE=""
fi

# 运行训练
conda run -n vgm-gs-s4c python -m ssc_gs.ff_train \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --kitti360_pose_path /home/lmh/KITTI-mini/poses \
  --pseudo_seg_path "" \
  --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_mini_train_files.txt \
  --data_fc 3 \
  --mapanything_cache_dir ${CACHE_DIR} \
  --mapanything_max_points 20000 \
  ${FORCE_RECOMPUTE} \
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
  --device cuda \
  2>&1 | tee train_velodyne_$(date +%Y%m%d_%H%M%S).log

if [ ${PIPESTATUS[0]} -eq 0 ]; then
  echo ""
  echo "✅ 训练完成！"
  echo ""
  echo "下一步: 评估模型"
  echo "python -m ssc_gs.scripts.evaluate_ff_sscbench \\"
  echo "  --checkpoint checkpoints/velodyne_coord/latest.pt \\"
  echo "  --sigma_cutoff 0.05"
else
  echo ""
  echo "❌ 训练失败！请检查日志文件。"
  exit 1
fi


