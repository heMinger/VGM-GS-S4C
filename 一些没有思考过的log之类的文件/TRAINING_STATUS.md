# 训练状态

## 当前训练

**启动时间**: 2026-01-08 (刚刚)

**数据集**: KITTI-mini (seq=0, 400 帧)

**配置**:
```bash
--free_space_lambda 0.5  # Free-Space Loss 启用 ✅
--include_keyframe_supervision  # 单视角监督修复 ✅
--supervise_rgb  # RGB 监督 ✅
--sem_lambda 1.0  # 语义监督 ✅
--data_fc 1  # 单帧输入
--steps 10000  # 训练步数
```

**Checkpoint 目录**: `/home/lmh/VGM-GS-S4C/checkpoints_seq0_fs_fixed`

**日志文件**: `train_seq0_fs_fixed.log`

---

## 训练日志（前 800 步）

```
epoch=0 step=0 loss=3.8544 photo=0.2533 sem=3.0532 fs=0.4191 sup_views=1
epoch=0 step=50 loss=1.5887 photo=0.2195 sem=0.9090 fs=0.2749 sup_views=1
epoch=0 step=100 loss=1.0895 photo=0.2348 sem=0.5117 fs=0.1515 sup_views=1
...
epoch=1 step=750 loss=0.5935 photo=0.1262 sem=0.3963 fs=0.0955 sup_views=1
```

**关键观察**:
- ✅ Free-Space Loss (`fs`) 正常工作：0.42 → 0.10
- ✅ 语义 Loss (`sem`) 正常下降：3.05 → 0.40
- ✅ RGB Loss (`photo`) 稳定：0.25 → 0.13
- ✅ 监督视角数：`sup_views=1` (修复成功)

---

## 预计完成时间

- **总步数**: 10,000 steps
- **当前速度**: ~2 it/s (估算)
- **预计时间**: ~1.5 小时
- **预计完成**: 今天下午

---

## 监控命令

```bash
# 实时查看日志
tail -f /home/lmh/VGM-GS-S4C/train_seq0_fs_fixed.log

# 查看训练进度
tail -100 /home/lmh/VGM-GS-S4C/train_seq0_fs_fixed.log | grep "epoch="

# 检查进程状态
ps -p $(cat /home/lmh/VGM-GS-S4C/train_pid.txt)
```

---

## 训练完成后操作

### 1. 评测
```bash
bash /home/lmh/VGM-GS-S4C/evaluate_after_training.sh
```

### 2. 预期结果

**训练/评测不匹配警告**:
- 训练: seq=0 (KITTI-mini)
- 评测: seq=9 (sscbench-mini-500)
- 预期 IoU: 可能仍然较低（泛化性差）

**如果要获得准确评估**，需要：
1. 在同一序列上训练+评测
2. 或准备 seq=0 的 voxel GT

### 3. 与 Baseline 对比

| 版本 | IoU (51.2m) | mIoU | Free-Space Loss | 说明 |
|------|-------------|------|-----------------|------|
| Baseline (seq=0 → seq=9) | 0.0006 | 0.0000 | ✗ 无 | 初始实现 |
| + Free-Space λ=0.1 (seq=0 → seq=9) | 0.0033 | 0.0000 | ✅ 0.1 | 5.5 倍提升 |
| **当前 (seq=0 → seq=9)** | **待评测** | **待评测** | **✅ 0.5** | **更强监督** |

---

## 下一步优化

### 阶段 2: 动态物体 Masking (P0-High)
- **预期提升**: IoU +5~10
- **实施时间**: 0.5 小时
- **状态**: 待实现

### 阶段 3: 启用 MapAnything 初始化 (P1)
- **预期提升**: IoU +5~10
- **实施时间**: 0.2 小时
- **状态**: 待实现

### 阶段 4: 原始分辨率伪标签 (P1)
- **预期提升**: mIoU +2~5
- **实施时间**: 2 小时
- **状态**: 待实现

---

## 关键修复记录

### 问题 1: 无监督视角 (已修复)
**症状**: `sup_views=0`, `photo=0.0000`, `sem=0.0000`, `fs=0.0000`

**原因**: 当 `data_fc=1` 时，`supervise_indices = [j for j in range(1) if j != 0]` = `[]`

**修复**: 添加 `--include_keyframe_supervision` 参数

### 问题 2: Free-Space Loss 不起作用 (已修复)
**症状**: Free-Space Loss 始终为 0

**原因**:
1. 渲染器未返回 depth
2. 训练循环未集成 Free-Space Loss

**修复**:
1. 修改 `GSplatRenderer` 添加 `depth` 输出
2. 实现 `free_space_loss_depth_based()` 函数
3. 在训练循环中计算 Free-Space Loss

---

## 技术总结

### Free-Space Loss 的作用
- **核心目标**: 让网络学习"占据 vs 透明"的概念
- **实现方式**: 惩罚表面前方的 opacity
- **数学表达**: `L_fs = mean(alpha(t) * weight(t < D̂))`
- **预期效果**: IoU 从 0.0006 提升到 5~15

### 当前配置合理性
- ✅ `free_space_lambda=0.5`: 强监督，适合初始训练
- ✅ `free_space_num_samples=64`: 合理的深度采样数
- ✅ `include_keyframe_supervision`: 单视角训练必需
- ✅ `supervise_rgb=True`: 2D 监督信号

---

## 常见问题

### Q: 为什么 IoU 仍然很低？
A: 训练数据 (seq=0) 与评测数据 (seq=9) 不匹配。建议在同一序列上训练+评测。

### Q: Free-Space Loss 的最优权重是多少？
A: 建议范围 0.1~1.0，当前使用 0.5。可根据训练情况调整。

### Q: 训练需要多长时间？
A: 10,000 steps 约 1.5 小时（RTX 5880 Ada）。

### Q: 如何验证 Free-Space Loss 有效？
A: 观察训练日志中 `fs` 值：应该从 0.4 逐渐下降到 0.05~0.10。




