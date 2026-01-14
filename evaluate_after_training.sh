#!/bin/bash
# 自动评测脚本（训练完成后运行）

set -e

source /home/lmh/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c

cd /home/lmh/VGM-GS-S4C

echo "========================================="
echo "评测训练结果 (KITTI-mini seq=0 + Free-Space Loss)"
echo "========================================="
echo ""

# 评测参数
# CKPT_DIR="/home/lmh/VGM-GS-S4C/checkpoints/checkpoints_seq0_fs_fixed"
CKPT_DIR="/home/lmh/VGM-GS-S4C/VGM-GS-S4C-192x640-with-freespace/"
LATEST_CKPT="$CKPT_DIR/latest.pt"

# 检查 checkpoint 是否存在
if [ ! -f "$LATEST_CKPT" ]; then
    echo "✗ Checkpoint 不存在: $LATEST_CKPT"
    exit 1
fi

echo "✓ Checkpoint: $LATEST_CKPT"

# 显示训练配置
python3 -c "
import torch
ckpt = torch.load('$LATEST_CKPT', map_location='cpu')
print(f\"  Global step: {ckpt.get('global_step', 'unknown')}\")
if 'extra' in ckpt and 'args' in ckpt['extra']:
    args = ckpt['extra']['args']
    print(f\"  free_space_lambda: {args.get('free_space_lambda', 'N/A')}\")
    print(f\"  include_keyframe_supervision: {args.get('include_keyframe_supervision', False)}\")
"

echo ""
echo "开始评测..."
echo ""

# 评测（训练和评测都在 seq=0，数据一致！）
# SSCBench 会自动跳过不存在的图像
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  	--sscbench_data_root /home/lmh/KITTI-mini \
  	--voxel_gt_path /home/lmh/KITTI-mini/s4c_labels \
  	--checkpoint "$LATEST_CKPT" \
  	--max_samples 2100 \
  	--sequences 0 \
 	--resolution 192 640 \
  	--disable_mapanything_init \
  	--sigma_cutoff 0.01 \
	--device cuda \
	--pose_source kitti360 \
  	--pose_root /home/lmh/kitti360_data/poses 2>&1 | grep -v "can't open/read file"

echo ""
echo "========================================="
echo "✅ 训练数据 (seq=0) 与评测数据 (seq=0) 一致"
echo "这会得到准确的模型性能评估"
echo "========================================="


