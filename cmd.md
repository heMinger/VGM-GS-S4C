## train:

### A) 强制只用 cached pts（最快、完全离线）
```python
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c
export PYTHONPATH="/home/lmh/VGM-GS-S4C:$PYTHONPATH"
export TORCH_CUDA_ARCH_LIST="8.9"

python ssc_gs/ff_train.py \
  --kitti360_data_path "/home/lmh/KITTI-mini" \
  --kitti360_pose_path "/home/lmh/KITTI-mini/poses" \
  --pseudo_seg_path "/home/lmh/KITTI-mini/mask2former_cityscapes_swinl" \
  --pseudo_seg_subfolder "data_rect" \
  --ckpt_dir "/home/lmh/VGM-GS-S4C/EXP-mapanything-cached-only" \
  --epochs 30 \
  --lr 1e-4 \
  --batch_size 1 \
  --width 640 --height 192 \
  --shuffle \
  --log_every 10 \
  --save_every 200 \
  --supervise_rgb \
  --mask_dynamic_objects \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mapanything_hf_model_name "/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything" \
  --mapanything_cache_dir "/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache" \
  --mapanything_local_files_only \
  --mapanything_cached_only
```

### B) 用本地权重“在线推理”并自动生成/刷新 cache

```python
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c
export PYTHONPATH="/home/lmh/VGM-GS-S4C:$PYTHONPATH"
export TORCH_CUDA_ARCH_LIST="8.9"

python ssc_gs/ff_train.py \
  --kitti360_data_path "/home/lmh/KITTI-mini" \
  --kitti360_pose_path "/home/lmh/KITTI-mini/poses" \
  --pseudo_seg_path "/home/lmh/KITTI-mini/mask2former_cityscapes_swinl" \
  --pseudo_seg_subfolder "data_rect" \
  --ckpt_dir "/home/lmh/VGM-GS-S4C/EXP-mapanything-recompute" \
  --epochs 30 \
  --lr 1e-4 \
  --batch_size 1 \
  --width 640 --height 192 \
  --shuffle \
  --log_every 10 \
  --save_every 200 \
  --supervise_rgb \
  --mask_dynamic_objects \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mapanything_hf_model_name "/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything" \
  --mapanything_cache_dir "/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache" \
  --mapanything_local_files_only \
  --mapanything_force_recompute
```

### 输出：
1. 模型权重
- 保存目录：/home/lmh/VGM-GS-S4C/checkpoints/
- 最新检查点：latest.pt
- 按步数保存的检查点（每 500 步保存一次）：step_0000000.pt, step_0000500.pt, ... 

2. training log
- /home/lmh/VGM-GS-S4C/train_log.txt

## evaluation:
source /home/lmh/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c
cd /home/lmh/VGM-GS-S4C

python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root /home/lmh/sscbench-mini-500 \
  --voxel_gt_path /home/lmh/sscbench-mini-500/s4c_labels \
  --pose_root /home/lmh/sscbench-mini-500/poses \
  --sequences 9 \
  --checkpoint /home/lmh/VGM-GS-S4C/checkpoints/latest.pt \
  --resolution 192 640 \
  --sigma_cutoff 0.25 \
  --max_samples 200