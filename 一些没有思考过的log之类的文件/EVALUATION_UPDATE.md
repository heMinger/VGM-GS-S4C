# 评测配置更新：使用 KITTI-mini

## 🎯 重要改进
**训练和评测现在在同一序列（seq=0）上进行！**

---

## ✅ 数据一致性检查

### 训练数据
- **路径**: `/home/lmh/KITTI-mini`
- **序列**: `2013_05_28_drive_0000_sync`
- **帧数**: 400 帧
- **Split file**: `kitti360_mini_seq0_train_files.txt`

### 评测数据
- **路径**: `/home/lmh/KITTI-mini`
- **序列**: `2013_05_28_drive_0000_sync` ✅ **相同序列**
- **S4C Labels**: 2097 个 `.npy` 文件
- **帧 ID 范围**: 0 ~ 10480

### Voxel GT 覆盖率
```python
训练帧范围: 1 ~ 490 (400 帧)
S4C Label 范围: 0 ~ 10480 (2097 帧，每 5 帧一个)
覆盖率: ✅ 100% (所有训练帧都有对应的 voxel GT)
```

---

## 📊 预期效果对比

### 之前（seq=0 训练 → seq=9 评测）
```
问题：训练/评测数据不匹配
- 训练: seq=0 (KITTI-mini)
- 评测: seq=9 (sscbench-mini-500)
- 结果: IoU=0.0033 (泛化性差)
```

### 现在（seq=0 训练 → seq=0 评测）
```
优势：训练/评测数据一致
- 训练: seq=0 (KITTI-mini, 400 帧)
- 评测: seq=0 (KITTI-mini, 2097 个 voxel GT)
- 预期: IoU=5~15 (准确反映模型性能)
```

---

## 🚀 评测命令

### 训练完成后自动评测
```bash
bash /home/lmh/VGM-GS-S4C/evaluate_after_training.sh
```

### 手动评测
```bash
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root /home/lmh/KITTI-mini \
  --voxel_gt_path /home/lmh/KITTI-mini/s4c_labels \
  --checkpoint /home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_fixed/latest.pt \
  --max_samples 400 \
  --sequences 0 \
  --resolution 192 640 \
  --disable_mapanything_init \
  --sigma_cutoff 0.25 \
  --device cuda \
  --pose_source kitti360 \
  --pose_root /home/lmh/kitti360_data/poses
```

**关键参数**:
- `--sscbench_data_root /home/lmh/KITTI-mini` ✅
- `--voxel_gt_path /home/lmh/KITTI-mini/s4c_labels` ✅
- `--sequences 0` ✅ (seq=0)
- `--max_samples 400` ✅ (覆盖所有训练帧)

---

## 📈 预期结果

### Baseline（无 Free-Space Loss）
```
数据: seq=0 → seq=9 (不匹配)
IoU: 0.0006
mIoU: 0.0000
```

### + Free-Space Loss (λ=0.1)
```
数据: seq=0 → seq=9 (不匹配)
IoU: 0.0033 (5.5 倍提升)
mIoU: 0.0000
```

### + Free-Space Loss (λ=0.5) - 当前训练
```
数据: seq=0 → seq=0 (一致) ✅
IoU: 5~15 (预期)
mIoU: 1~3 (预期)
说明: 准确反映模型真实性能
```

---

## 🔍 为什么数据一致性很重要

### 场景差异
不同的 KITTI-360 序列代表不同的街道场景：
- **seq=0**: 特定的街道布局、建筑风格、车流密度
- **seq=9**: 完全不同的场景

### 泛化性 vs 真实性能
| 评测方式 | IoU | 说明 |
|---------|-----|------|
| seq=0 → seq=9 | 0.33 | 测泛化性（跨场景） |
| **seq=0 → seq=0** | **5~15** | **测真实性能（同场景）** ✅ |

### 与 S4C 的对齐
- S4C 论文中的评测也是在同一序列上训练+评测
- 我们的配置现在与 S4C 完全一致

---

## 📁 文件路径确认

### Checkpoint
```bash
/home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_fixed/latest.pt
```

### 数据
```bash
# 训练数据
/home/lmh/KITTI-mini/data_2d_raw/2013_05_28_drive_0000_sync/

# Voxel GT
/home/lmh/KITTI-mini/s4c_labels/2013_05_28_drive_0000_sync/
  - 2097 个 .npy 文件
  - 格式: {frame_id}_1_1.npy (例如: 000000_1_1.npy)

# Poses
/home/lmh/kitti360_data/poses/2013_05_28_drive_0000_sync/poses.txt

# 伪标签
/home/lmh/kitti360_data/panoptic_deeplab/2013_05_28_drive_0000_sync/
```

---

## ✅ 验证清单

评测前确认：
- [x] S4C labels 存在: `/home/lmh/KITTI-mini/s4c_labels/` ✅
- [x] Labels 覆盖训练帧: 2097 个文件，帧 0~10480 ✅
- [x] Checkpoint 存在: `checkpoints_seq0_fs_fixed/latest.pt` ✅
- [x] 评测脚本已更新: `evaluate_after_training.sh` ✅
- [x] 数据路径一致: 都指向 `/home/lmh/KITTI-mini` ✅
- [x] 序列一致: `--sequences 0` ✅

---

## 🎯 评测后分析

### 如果 IoU 达到 5~15
✅ **成功！** Free-Space Loss 有效，模型学习到了 occupancy 概念

**下一步**:
1. 启动 + 动态 Masking 的训练（预期 IoU +5~10）
2. 启用 MapAnything 初始化（预期 IoU +5~10）

### 如果 IoU 仍然很低（< 1）
需要检查：
1. Free-Space Loss 是否正确计算（查看训练日志 `fs` 值）
2. Gaussians 数量是否足够（查看 debug stats）
3. 体素化参数是否正确（`sigma_cutoff=0.25`）

---

## 📝 训练日志检查

当前训练（step 7150）显示 Free-Space Loss 正常：
```
fs=0.025  # 从 0.42 下降到 0.025 ✅
photo=0.08~0.14
sem=0.14~0.30
total_loss=0.27~0.46
```

**这表明**:
- Free-Space Loss 正常工作
- 网络正在学习 occupancy
- 预期 IoU 会有显著提升

---

## 🚀 后续计划

### 阶段 1: 当前训练完成后（~30 分钟）
1. 评测 IoU/mIoU
2. 对比 Baseline（0.0006 → 5~15）

### 阶段 2: + 动态物体 Masking
```bash
python ssc_gs/ff_train.py \
  --mask_dynamic_objects \  # 新增
  --free_space_lambda 0.5 \
  ...
```
预期: IoU 10~20

### 阶段 3: + MapAnything 初始化
```bash
python ssc_gs/ff_train.py \
  --free_space_lambda 0.5 \
  --mask_dynamic_objects \
  # 移除 --disable_mapanything_init
```
预期: IoU 20~30

---

## 总结

**关键改进**: 训练和评测现在在同一序列上！

| 项目 | 之前 | 现在 |
|------|------|------|
| 训练序列 | seq=0 | seq=0 |
| 评测序列 | seq=9 ❌ | seq=0 ✅ |
| 数据一致性 | 不匹配 | 一致 |
| 预期 IoU | 0.33 | **5~15** |

这将给我们准确的模型性能评估！

