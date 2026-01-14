#!/bin/bash
# Train VGM-GS-S4C with native resolution (1408x376) and Mask2Former pseudo labels
#
# Before running this script:
# 1. Generate Mask2Former pseudo labels (if not already done):
#    python scripts/generate_mask2former_pseudolabels.py \
#        --mask2former_root /home/lmh/Mask2Former \
#        --checkpoint /home/lmh/Mask2Former/ckpt/Swin-L.pkl \
#        --kitti360_root /home/lmh/KITTI-mini/data_2d_raw \
#        --output_root /home/lmh/KITTI-mini/mask2former_cityscapes_swinl \
#        --confidence_threshold 0.8
#
# 2. Run this training script

set -e

# Default paths - adjust as needed
KITTI360_DATA=${KITTI360_DATA:-"/home/lmh/KITTI-mini"}
PSEUDO_SEG_PATH=${PSEUDO_SEG_PATH:-"${KITTI360_DATA}/mask2former_cityscapes_swinl"}
POSE_PATH=${POSE_PATH:-"${KITTI360_DATA}/poses"}
CKPT_DIR=${CKPT_DIR:-"/data/lmh_data/VGM-GS-S4C-native-res"}

# Training params
EPOCHS=${EPOCHS:-5}
LR=${LR:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-1}

# Timestamp for logging
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="train_native_${TIMESTAMP}.log"

echo "=============================================="
echo "VGM-GS-S4C Native Resolution Training"
echo "=============================================="
echo "KITTI360 Data: ${KITTI360_DATA}"
echo "Pseudo Labels: ${PSEUDO_SEG_PATH}"
echo "Checkpoint Dir: ${CKPT_DIR}"
echo "Epochs: ${EPOCHS}"
echo "Log file: ${LOG_FILE}"
echo "=============================================="

# Check if pseudo labels exist
if [ ! -d "${PSEUDO_SEG_PATH}" ]; then
    echo "ERROR: Pseudo labels not found at ${PSEUDO_SEG_PATH}"
    echo "Please run generate_mask2former_pseudolabels.py first."
    exit 1
fi

# Check data_rect folder structure
SAMPLE_SEQ=$(ls -1 "${PSEUDO_SEG_PATH}" | head -1)
if [ -z "${SAMPLE_SEQ}" ]; then
    echo "ERROR: No sequences found in ${PSEUDO_SEG_PATH}"
    exit 1
fi

DATA_RECT_PATH="${PSEUDO_SEG_PATH}/${SAMPLE_SEQ}/image_00/data_rect"
if [ ! -d "${DATA_RECT_PATH}" ]; then
    echo "WARNING: Expected data_rect folder not found at ${DATA_RECT_PATH}"
    echo "Checking for other folders..."
    ls -la "${PSEUDO_SEG_PATH}/${SAMPLE_SEQ}/image_00/" || true
fi

echo ""
echo "Starting training..."
echo ""

cd /home/lmh/VGM-GS-S4C

python ssc_gs/ff_train.py \
    --kitti360_data_path "${KITTI360_DATA}" \
    --kitti360_pose_path "${POSE_PATH}" \
    --pseudo_seg_path "${PSEUDO_SEG_PATH}" \
    --ckpt_dir "${CKPT_DIR}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --batch_size "${BATCH_SIZE}" \
    --use_native_resolution \
    --shuffle \
    --log_every 10 \
    --save_every 200 \
    --supervise_rgb \
    --mask_dynamic_objects \
    --mapanything_cached_only \
    --mapanything_cache_dir "${KITTI360_DATA}/ssc_gs_pointcloud_cache" \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "Training complete. Log saved to ${LOG_FILE}"


