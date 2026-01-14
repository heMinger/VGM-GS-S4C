#!/bin/bash
# 评估使用 MapAnything 缓存训练的模型
# sigma_cutoff=0.05 (优化后的值)

set -e

source /home/lmh/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c

export PYTHONPATH=/home/lmh/VGM-GS-S4C:${PYTHONPATH}

cd /home/lmh/VGM-GS-S4C

echo "=========================================="
echo "评估配置"
echo "=========================================="
echo "Checkpoint: /home/lmh/VGM-GS-S4C/checkpoints/checkpoints_seq0_mapanything"
echo "sigma_cutoff: 0.05 (优化后)"
echo "数据: KITTI-mini seq=0"
echo "=========================================="

# 使用最新 checkpoint (原路径: checkpoints_seq0_mapanything/latest.pt)
python ssc_gs/scripts/evaluate_ff_sscbench.py \
	--checkpoint /home/lmh/VGM-GS-S4C/VGM-GS-S4C-192x640-with-freespace/latest.pt \
  	--sequences 0 \
  	--max_samples 500 \
  	--sigma_cutoff 0.05 \
	--mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  	--mapanything_cached_only \
  	--debug_stats \
  	--debug_first_n 5 \
  	--sscbench_data_root /home/lmh/KITTI-mini \
  	--voxel_gt_path /home/lmh/KITTI-mini/s4c_labels \
  	2>&1 | tee eval_mapanything_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "✅ 评估完成！查看日志获取 IoU/mIoU"

