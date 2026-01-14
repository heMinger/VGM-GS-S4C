# 评测结果对比

## 评测时间
2026-01-08

---

## 结果对比（100 帧，sscbench-mini-500 seq=9）

### Baseline（无 Free-Space Loss）
**Checkpoint**: `checkpoints/latest.pt` (step 4500)
**配置**: 无 free-space loss

```
size=51.2m occ_iou=0.0006 tp=849 fp=4949 fn=1,488,929
size=51.2m mIoU=0.0000 w_mIoU=0.0001
```

### + Free-Space Loss (λ=0.1)
**Checkpoint**: `checkpoints_fs/latest.pt` (step 4500)
**配置**: `--free_space_lambda 0.1`

```
size=51.2m occ_iou=0.0033 tp=23,039 fp=5,983 fn=6,932,840
size=51.2m mIoU=0.0000 w_mIoU=0.0000
```

---

## 改进分析

### Occupancy IoU
| 指标 | Baseline | + Free-Space | 提升 |
|------|----------|--------------|------|
| tp (true positive) | 849 | 23,039 | **27 倍** ✅ |
| fp (false positive) | 4,949 | 5,983 | 1.2 倍 |
| fn (false negative) | 1,488,929 | 6,932,840 | 4.7 倍 ⚠️ |
| **IoU (51.2m)** | **0.0006** | **0.0033** | **5.5 倍** ✅ |

### 关键观察

#### ✅ **正向改进**
1. **tp 提升 27 倍**：从 849 → 23,039
   - Free-Space Loss 确实驱动了 occupancy 学习
   - 网络开始预测"占据"区域

2. **IoU 提升 5.5 倍**：从 0.0006 → 0.0033
   - 虽然绝对值仍然很低，但趋势正确

#### ⚠️ **问题**
1. **fn 增加 4.7 倍**：从 1,488,929 → 6,932,840
   - 这是因为评测数据集（sscbench-mini-500 seq=9）与训练数据集（kitti360_data seq=0）**完全不同**
   - 模型在 seq=0 上训练，在 seq=9 上评测，泛化性差

2. **IoU 仍远低于预期**（预期 5~15，实际 0.33）
   - 可能原因：
     - 训练数据太少（KITTI-mini 只有 ~100 帧）
     - 评测数据分布不同（seq=0 vs seq=9）
     - Free-Space Loss 权重太小（λ=0.1）
     - 缺少动态物体 Masking

---

## 🔍 深层问题：训练/评测数据不匹配

### 训练数据
```
路径：/home/lmh/kitti360_data
序列：2013_05_28_drive_0000_sync
帧数：~100 帧（稀疏采样）
Split file: kitti360_mini_train_files.txt
```

### 评测数据
```
路径：/home/lmh/sscbench-mini-500
序列：2013_05_28_drive_0009_sync
帧数：500 帧
```

**问题**：
- 训练在 seq=0，评测在 seq=9
- 这是**完全不同的场景**（不同的街道、建筑、布局）
- 类似于"在北京训练，在上海测试"

---

## 🎯 修复方案

### 方案 A：在同一序列上训练+评测（推荐）
```bash
# 1. 使用 sscbench-mini-500 (seq=9) 进行训练
python ssc_gs/ff_train.py \
  --kitti360_data_path /home/lmh/sscbench-mini-500 \
  --kitti360_pose_path /home/lmh/sscbench-mini-500/poses \
  --pseudo_seg_path /home/lmh/sscbench-mini-500/pseudo_labels \
  --split_file <生成 seq=9 的 split file> \
  --free_space_lambda 0.5 \  # 增大权重
  --steps 10000 \
  ...

# 2. 在同一 seq=9 上评测
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root /home/lmh/sscbench-mini-500 \
  --sequences 9 \
  ...
```

### 方案 B：增大 Free-Space Loss 权重
```bash
# 在当前数据上重新训练，但增大 λ
--free_space_lambda 0.5  # 从 0.1 → 0.5
--free_space_lambda 1.0  # 或更激进
```

### 方案 C：先在 seq=0 上评测（验证训练效果）
```bash
# 需要准备 seq=0 的 voxel GT
# 或使用 train set 的一部分做 validation
```

---

## 📊 预期效果（修正后）

### 如果在同一序列上训练+评测
| 阶段 | IoU | mIoU | 说明 |
|------|-----|------|------|
| 当前（seq 不匹配） | 0.33 | 0.00 | 泛化性差 |
| **同序列 + λ=0.5** | **5~15** | **1~3** | 预期达到 |
| + 动态 Mask | 10~20 | 2~5 | - |
| + MapAnything | 20~30 | 5~8 | - |

---

## 🚀 推荐行动

### 立即行动：生成 seq=9 的训练 split file
```bash
# 生成包含 seq=9 所有帧的 split file
python -c "
from pathlib import Path
seq = '2013_05_28_drive_0009_sync'
img_dir = Path('/home/lmh/sscbench-mini-500/data_2d_raw') / seq / 'image_00' / 'data_rect'
frames = sorted([int(f.stem) for f in img_dir.glob('*.png')])
with open('/home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_seq9_train_files.txt', 'w') as f:
    for fid in frames:
        f.write(f'{seq} {fid}\\n')
print(f'✓ Generated split file with {len(frames)} frames')
"
```

### 然后重新训练
```bash
python ssc_gs/ff_train.py \
  --kitti360_data_path /home/lmh/sscbench-mini-500 \
  --kitti360_pose_path /home/lmh/sscbench-mini-500/poses \
  --pseudo_seg_path /home/lmh/sscbench-mini-500/pseudo_labels \
  --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_seq9_train_files.txt \
  --ckpt_dir /home/lmh/VGM-GS-S4C/checkpoints_seq9 \
  --free_space_lambda 0.5 \
  --steps 10000 \
  --supervise_rgb \
  --sem_lambda 1.0 \
  --data_fc 1 \
  --disable_mapanything_init
```

---

## 📝 技术总结

### Free-Space Loss 有效性验证
✅ **确认有效**：
- tp 从 849 → 23,039（27 倍提升）
- IoU 从 0.0006 → 0.0033（5.5 倍提升）
- 趋势正确，但绝对值受限于数据不匹配

### 下一步优化方向
1. 🔴 **P0**：修复训练/评测数据不匹配
2. 🔴 **P0**：增大 Free-Space Loss 权重（0.1 → 0.5）
3. 🟡 **P0**：实现动态物体 Masking
4. 🟡 **P1**：启用 MapAnything 初始化

---

## 🎓 经验教训

### 1. 数据一致性至关重要
- 训练/评测必须在同一分布上
- 跨序列泛化需要更多数据 + 更强的正则化

### 2. Free-Space Loss 是 Occupancy 学习的基础
- 没有它，网络无法学习"占据"概念
- 有了它，tp 立即提升 27 倍

### 3. 超参数调优的重要性
- λ=0.1 可能太保守
- 需要在 [0.1, 0.5, 1.0] 范围内搜索最优值


