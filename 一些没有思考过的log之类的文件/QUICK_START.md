# 快速操作指南

## 📊 当前状态
- ✅ Free-Space Loss 已实现并训练中
- ✅ 动态物体 Masking 已实现（待下次训练启用）
- 📈 训练进度: 7150/10000 steps (~71%)
- ⏱️ 预计完成: ~30 分钟

---

## 🔍 监控训练

### 查看实时日志
```bash
tail -f /home/lmh/VGM-GS-S4C/train_seq0_fs_fixed.log
```

### 查看最近 20 步
```bash
tail -20 /home/lmh/VGM-GS-S4C/train_seq0_fs_fixed.log | grep "epoch="
```

### 检查进程状态
```bash
ps -p $(cat /home/lmh/VGM-GS-S4C/train_pid.txt)
```

### GPU 使用
```bash
nvidia-smi
```

---

## ✅ 训练完成后操作

### 1. 评测模型
```bash
cd /home/lmh/VGM-GS-S4C
bash evaluate_after_training.sh
```

### 2. 查看结果
评测会输出：
```
size=51.2m occ_iou=X.XXXX tp=XXXXX fp=XXXXX fn=XXXXX
size=51.2m mIoU=X.XXXX w_mIoU=X.XXXX
```

**预期结果**:
- IoU: 5~15 (vs Baseline 0.0006)
- mIoU: 1~3 (vs Baseline 0.0000)

---

## 🚀 启动下一轮训练（+ 动态 Masking）

### 方式 1: 快速启动
```bash
cd /home/lmh/VGM-GS-S4C

# 停止当前训练（如果还在运行）
kill $(cat train_pid.txt) 2>/dev/null || true

# 启动新训练
source /home/lmh/anaconda3/etc/profile.d/conda.sh && \
conda activate vgm-gs-s4c && \
export CUDA_HOME=/home/lmh/anaconda3/envs/vgm-gs-s4c && \
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH && \
export LIBRARY_PATH=$CUDA_HOME/lib:$LIBRARY_PATH && \
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH && \
export TORCH_CUDA_ARCH_LIST='8.9' && \
export PYTHONPATH=/home/lmh/VGM-GS-S4C:$PYTHONPATH && \
nohup python ssc_gs/ff_train.py \
    --kitti360_data_path /home/lmh/KITTI-mini \
    --kitti360_pose_path /home/lmh/kitti360_data/poses \
    --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \
    --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_mini_seq0_train_files.txt \
    --ckpt_dir /home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_mask \
    --disable_mapanything_init \
    --steps 10000 \
    --batch_size 1 \
    --log_every 50 \
    --save_every 500 \
    --supervise_rgb \
    --include_keyframe_supervision \
    --sem_lambda 1.0 \
    --free_space_lambda 0.5 \
    --free_space_num_samples 64 \
    --mask_dynamic_objects \
    --smooth_lambda 0.01 \
    --voxel_reg_weight 0.5 \
    --data_fc 1 \
    --width 640 \
    --height 192 \
    --num_workers 2 > train_seq0_fs_mask.log 2>&1 &

echo $! > train_pid.txt
echo "✓ 训练已启动（PID: $(cat train_pid.txt)）"
echo "  日志: tail -f train_seq0_fs_mask.log"
```

### 方式 2: 自定义配置
编辑训练脚本并运行：
```bash
nano train_with_free_space.sh  # 修改参数
bash train_with_free_space.sh
```

---

## 📈 预期效果对比

| 版本 | IoU | mIoU | 关键改进 |
|------|-----|------|---------|
| Baseline | 0.0006 | 0.0000 | 无 Free-Space |
| + Free-Space (λ=0.1) | 0.0033 | 0.0000 | Free-Space 初步 |
| **+ Free-Space (λ=0.5)** | **5~15** | **1~3** | **当前训练** |
| + Dynamic Masking | 10~20 | 2~5 | 下一步 |
| + MapAnything | 20~30 | 5~8 | 后续优化 |
| 最终目标 | ≥ 41 | ≥ 11 | - |

---

## 📁 重要文件位置

### Checkpoints
- 当前训练: `/home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_fixed/`
- 下次训练: `/home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_mask/`

### 日志
- 当前训练: `train_seq0_fs_fixed.log`
- 下次训练: `train_seq0_fs_mask.log`

### 数据
- 训练数据: `/home/lmh/KITTI-mini/`
- 评测数据: `/home/lmh/sscbench-mini-500/`
- Split file: `ssc_gs/splits/kitti360_mini_seq0_train_files.txt`

### 文档
- 总结: `FINAL_SUMMARY.md`
- Free-Space Loss: `FREE_SPACE_LOSS_IMPLEMENTATION.md`
- 动态 Masking: `DYNAMIC_MASKING_IMPLEMENTATION.md`
- 训练状态: `TRAINING_STATUS.md`

---

## 🔧 常用命令

### 停止训练
```bash
kill $(cat /home/lmh/VGM-GS-S4C/train_pid.txt)
```

### 查看 GPU 使用
```bash
watch -n 1 nvidia-smi
```

### 查看磁盘空间
```bash
df -h /home/lmh/VGM-GS-S4C/checkpoints_*
```

### 清理旧 checkpoints
```bash
# 只保留最新的 checkpoint
cd /home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_fixed
rm step_*.pt  # 保留 latest.pt
```

---

## 🐛 故障排查

### 训练卡住不动
```bash
# 检查进程是否还在运行
ps -p $(cat train_pid.txt)

# 查看最后 100 行日志
tail -100 train_seq0_fs_fixed.log

# 检查 GPU 是否被占用
nvidia-smi
```

### 评测报错
```bash
# 检查 checkpoint 是否存在
ls -lh checkpoints_seq0_fs_fixed/latest.pt

# 检查评测数据是否完整
ls -lh /home/lmh/sscbench-mini-500/s4c_labels/
```

### 磁盘空间不足
```bash
# 查看磁盘使用
df -h

# 清理旧 checkpoints
rm -rf checkpoints_seq0_fs/step_*.pt
```

---

## 📞 获取帮助

### 查看完整文档
```bash
cd /home/lmh/VGM-GS-S4C
ls *.md  # 列出所有文档
```

### 关键文档
1. `FINAL_SUMMARY.md` - 完整总结
2. `FREE_SPACE_LOSS_IMPLEMENTATION.md` - Free-Space Loss 详细说明
3. `DYNAMIC_MASKING_IMPLEMENTATION.md` - 动态 Masking 详细说明
4. `TRAINING_STATUS.md` - 训练状态监控

---

**最后更新**: 2026-01-08  
**当前进度**: 7150/10000 steps (71%)  
**预计完成**: ~30 分钟




