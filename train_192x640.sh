#!/bin/bash
# Train VGM-GS-S4C with 192x640 resolution and existing Mask2Former pseudo labels
#
# This uses the existing pseudo labels (no need to regenerate)

set -e

# Set CUDA arch for gsplat JIT compilation (RTX 5880 Ada = sm_89).
# NOTE: Do NOT inherit an existing TORCH_CUDA_ARCH_LIST from the environment,
# since it may contain unsupported arch values (e.g. 10.0) and break JIT builds.
export TORCH_CUDA_ARCH_LIST="8.9"

# Add project to PYTHONPATH
export PYTHONPATH="/home/lmh/VGM-GS-S4C:$PYTHONPATH"

# Default paths - adjust as needed
KITTI360_DATA=${KITTI360_DATA:-"/home/lmh/KITTI-mini"}
# Use full-resolution pseudo labels (data_rect subfolder) for better supervision quality
# The labels will be resized to 192x640 at runtime to match training resolution
PSEUDO_SEG_PATH=${PSEUDO_SEG_PATH:-"${KITTI360_DATA}/mask2former_cityscapes_swinl"}
PSEUDO_SEG_SUBFOLDER=${PSEUDO_SEG_SUBFOLDER:-"data_rect"}
POSE_PATH=${POSE_PATH:-"${KITTI360_DATA}/poses"}
CKPT_DIR=${CKPT_DIR:-"/home/lmh/VGM-GS-S4C/VGM-GS-S4C-192x640"}
MAPANYTHING_CACHE_DIR=${MAPANYTHING_CACHE_DIR:-"${KITTI360_DATA}/ssc_gs_pointcloud_cache"}

# Training params
EPOCHS=${EPOCHS:-5}
LR=${LR:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-1}

# Timestamp for logging
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="train_192x640_${TIMESTAMP}.log"

echo "=============================================="
echo "VGM-GS-S4C Training (192x640 resolution)"
echo "=============================================="
echo "KITTI360 Data: ${KITTI360_DATA}"
echo "Pseudo Labels: ${PSEUDO_SEG_PATH}"
echo "Pseudo Labels Subfolder: ${PSEUDO_SEG_SUBFOLDER}"
echo "Checkpoint Dir: ${CKPT_DIR}"
echo "Epochs: ${EPOCHS}"
echo "Log file: ${LOG_FILE}"
echo "=============================================="

# Check if pseudo labels exist
if [ ! -d "${PSEUDO_SEG_PATH}" ]; then
    echo "ERROR: Pseudo labels not found at ${PSEUDO_SEG_PATH}"
    exit 1
fi

# Check for sample sequence
SAMPLE_SEQ=$(ls -1 "${PSEUDO_SEG_PATH}" 2>/dev/null | head -1)
if [ -z "${SAMPLE_SEQ}" ]; then
    echo "ERROR: No sequences found in ${PSEUDO_SEG_PATH}"
    exit 1
fi

# Check folder structure using the specified subfolder
DATA_FOLDER="${PSEUDO_SEG_PATH}/${SAMPLE_SEQ}/image_00/${PSEUDO_SEG_SUBFOLDER}"
if [ ! -d "${DATA_FOLDER}" ]; then
    echo "WARNING: Expected folder not found: ${DATA_FOLDER}"
    echo "Contents of ${PSEUDO_SEG_PATH}/${SAMPLE_SEQ}/image_00/:"
    ls -la "${PSEUDO_SEG_PATH}/${SAMPLE_SEQ}/image_00/" 2>/dev/null || true
fi

SAMPLE_COUNT=$(find "${PSEUDO_SEG_PATH}" -name "*.png" 2>/dev/null | wc -l)
echo "Found ${SAMPLE_COUNT} pseudo label files"
echo ""
echo "Starting training..."
echo ""

cd /home/lmh/VGM-GS-S4C

# MapAnything options:
#   --disable_mapanything_init: Use token-grid self-encoding instead of MapAnything
#   --mapanything_cached_only: Only use cached MapAnything points (fail if cache miss)
#   --mapanything_cache_dir: Directory for caching MapAnything outputs

MAPANYTHING_OPTS=""
if [ "${DISABLE_MAPANYTHING:-0}" = "1" ]; then
    MAPANYTHING_OPTS="--disable_mapanything_init"
    echo "MapAnything: DISABLED (using token-grid self-encoding)"
else
    MAPANYTHING_OPTS="--mapanything_cache_dir ${MAPANYTHING_CACHE_DIR}"
    echo "MapAnything: ENABLED (cache dir: ${MAPANYTHING_CACHE_DIR})"
fi

python ssc_gs/ff_train.py \
    --kitti360_data_path "${KITTI360_DATA}" \
    --kitti360_pose_path "${POSE_PATH}" \
    --pseudo_seg_path "${PSEUDO_SEG_PATH}" \
    --pseudo_seg_subfolder "${PSEUDO_SEG_SUBFOLDER}" \
    --ckpt_dir "${CKPT_DIR}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --batch_size "${BATCH_SIZE}" \
    --width 640 \
    --height 192 \
    --shuffle \
    --log_every 10 \
    --save_every 200 \
    --supervise_rgb \
    --mask_dynamic_objects \
    ${MAPANYTHING_OPTS} \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "Training complete. Log saved to ${LOG_FILE}"

