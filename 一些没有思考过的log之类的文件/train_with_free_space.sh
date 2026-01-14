#!/bin/bash
# Training script with Free-Space Loss enabled
# This addresses the P0-Critical issue: IoU=0.0006 → expected IoU=5~15

set -e

# Activate environment
source /home/lmh/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c

cd /home/lmh/VGM-GS-S4C

# Create tmux session for training
tmux new-session -d -s train_fs "
source /home/lmh/anaconda3/etc/profile.d/conda.sh && \
conda activate vgm-gs-s4c && \
export CUDA_HOME=/home/lmh/anaconda3/envs/vgm-gs-s4c && \
export CPATH=\$CUDA_HOME/targets/x86_64-linux/include:\$CPATH && \
export LIBRARY_PATH=\$CUDA_HOME/lib:\$LIBRARY_PATH && \
export LD_LIBRARY_PATH=\$CUDA_HOME/lib:\$LD_LIBRARY_PATH && \
export TORCH_CUDA_ARCH_LIST='8.9' && \
cd /home/lmh/VGM-GS-S4C && \
PYTHONPATH=/home/lmh/VGM-GS-S4C:\$PYTHONPATH python ssc_gs/ff_train.py \\
    --kitti360_data_path /home/lmh/kitti360_data \\
    --kitti360_pose_path /home/lmh/kitti360_data/poses \\
    --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \\
    --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_mini_train_files.txt \\
    --ckpt_dir /home/lmh/VGM-GS-S4C/checkpoints_fs \\
    --disable_mapanything_init \\
    --steps 5000 \\
    --batch_size 1 \\
    --log_every 50 \\
    --save_every 500 \\
    --supervise_rgb \\
    --sem_lambda 1.0 \\
    --free_space_lambda 0.1 \\
    --free_space_num_samples 64 \\
    --data_fc 1 \\
    --width 640 \\
    --height 192 \\
    --num_workers 2 2>&1 | tee train_fs_log.txt
"

echo "✓ Training started in tmux session 'train_fs'"
echo "  View logs: tail -f train_fs_log.txt"
echo "  Attach to session: tmux attach -t train_fs"
echo ""
echo "Expected improvements:"
echo "  - Free-space loss will drive occupancy learning"
echo "  - IoU should increase from 0.0006 to 5~15 after 5000 steps"
echo "  - Training logs will show 'fs=X.XXX' (free-space loss value)"


