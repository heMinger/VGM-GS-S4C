# 实现总结：Free-Space Loss + 架构诊断

## 📅 实施时间
2026-01-08

---

## 🎯 任务目标
1. 检查当前实现与讨论架构的一致性
2. 诊断 IoU 极低（0.0006）的根因
3. 实现 P0-Critical 修复：Free-Space Loss

---

## ✅ 已完成工作

### 1. 架构一致性检查
**文档**：`architecture_gap_analysis.md`

**发现**：
- ✅ 核心架构（Self-Encoding + ICA + Refinement）已正确实现
- ✅ DINOv2 Frozen、gsplat 渲染、多视角监督均正常
- ✅ 评测协议完全对齐 S4C/SSCBench
- ❌ **缺失 2 个 P0 关键模块**：
  - Free-Space Loss（P0-Critical）
  - 动态物体 Masking（P0-High）

### 2. IoU 极低根因诊断
**方法**：使用 `--debug_stats` 模式运行评测

**关键发现**：
```
Gaussians 本身正常：
  - 数量：644 个
  - Opacity：median=0.05, mean=0.17（合理）
  - 坐标：41~44% 在 velodyne grid 内

体素化后 sigma 崩溃：
  - sigma p99=0.03（vs cutoff=0.25）
  - 预测占据率：0.00% vs GT 1.5~4.5%
```

**根因链条**：
```
缺失 Free-Space Loss
  ↓
网络无法学习 occupancy 概念
  ↓
Gaussians 稀少 + scale 过大
  ↓
体素化时 sigma 被严重稀释
  ↓
IoU = 0.0006
```

### 3. Free-Space Loss 实现
**文档**：`FREE_SPACE_LOSS_IMPLEMENTATION.md`

**修改文件**：
1. `ssc_gs/render/gsplat_renderer.py`
   - 新增 `depth` 输出（使用 gsplat `render_mode="ED"`）
   
2. `ssc_gs/losses.py`
   - 新增 `free_space_loss_depth_based()` 函数
   - 使用 smooth sigmoid indicator 保证梯度流
   
3. `ssc_gs/ff_train.py`
   - 新增 `--free_space_lambda` 参数
   - 集成到训练循环

**测试验证**：
```bash
$ python test_free_space_loss.py
✅ All tests passed!
  - Loss 计算正常
  - Mask 支持正常
  - 梯度流正常
```

---

## 📊 预期效果

### 当前状态（无 Free-Space Loss）
```
IoU: 0.0006
mIoU: 0.0000
预测：几乎全空（tp=849, fn=1,488,929）
```

### 阶段 1：+ Free-Space Loss
```
IoU: 5~15（预期提升 100 倍）
mIoU: 1~3
训练时间：~30 分钟（5000 steps）
```

### 阶段 2：+ 动态物体 Masking
```
IoU: 10~20（+5~10）
mIoU: 2~5
```

### 阶段 3：+ MapAnything 初始化
```
IoU: 20~30（+5~10）
mIoU: 5~8
```

### 阶段 4：+ 原始分辨率伪标签
```
IoU: 25~35（+5）
mIoU: 8~12（+2~5）
```

### 最终目标
```
IoU: ≥ 41
mIoU: ≥ 11
```

---

## 🚀 如何使用

### 快速启动训练
```bash
# 方式 1：使用提供的脚本
bash train_with_free_space.sh

# 方式 2：手动命令
python ssc_gs/ff_train.py \
  --free_space_lambda 0.1 \
  --free_space_num_samples 64 \
  --steps 5000 \
  --supervise_rgb \
  --sem_lambda 1.0 \
  --kitti360_data_path /home/lmh/kitti360_data \
  --kitti360_pose_path /home/lmh/kitti360_data/poses \
  --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \
  --split_file /home/lmh/VGM-GS-S4C/ssc_gs/splits/kitti360_mini_train_files.txt \
  --ckpt_dir /home/lmh/VGM-GS-S4C/checkpoints_fs \
  --disable_mapanything_init \
  --data_fc 1 \
  --width 640 \
  --height 192
```

### 监控训练
```bash
# 查看日志
tail -f train_fs_log.txt

# 进入 tmux session
tmux attach -t train_fs

# 检查 GPU 使用
watch nvidia-smi
```

### 评测
```bash
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root /home/lmh/sscbench-mini-500 \
  --voxel_gt_path /home/lmh/sscbench-mini-500/s4c_labels \
  --checkpoint /home/lmh/VGM-GS-S4C/checkpoints_fs/latest.pt \
  --sequences 9 \
  --resolution 192 640 \
  --disable_mapanything_init \
  --max_samples 200
```

---

## 📁 新增文件

### 实现文件
- `ssc_gs/render/gsplat_renderer.py` (修改)
- `ssc_gs/losses.py` (修改)
- `ssc_gs/ff_train.py` (修改)

### 测试与脚本
- `test_free_space_loss.py` - 单元测试
- `train_with_free_space.sh` - 快速启动脚本

### 文档
- `architecture_gap_analysis.md` - 架构诊断报告
- `FREE_SPACE_LOSS_IMPLEMENTATION.md` - 实现细节文档
- `IMPLEMENTATION_SUMMARY.md` - 本文档

---

## 🔍 技术亮点

### 1. Smooth Sigmoid Indicator
```python
# 传统方法（不可微）
free_space_mask = (depth_samples < rendered_depth).float()

# 我们的方法（可微）
free_space_weight = torch.sigmoid((rendered_depth - depth_samples) / tau)
```
**优势**：自然可微，无需 straight-through estimator

### 2. 渲染深度集成
使用 gsplat 的 `render_mode="ED"` 获取 expected depth：
```python
depth_img, _, _ = rasterization(..., render_mode="ED")
```

### 3. 灵活的 Mask 支持
```python
loss = free_space_loss_depth_based(
    rendered_depth=depth,
    rendered_alpha=alpha,
    mask=static_mask,  # 可选：排除动态物体
)
```

---

## 🎓 与 S4C 的对齐

| 维度 | S4C | 我们的实现 | 对齐状态 |
|------|-----|-----------|---------|
| Free-Space Loss | ✅ 使用 | ✅ 已实现 | ✅ 对齐 |
| 动态物体 Mask | ✅ 使用 | ⏳ 待实现 | 🟡 P0-High |
| 评测协议 | SSCBench | SSCBench | ✅ 完全一致 |
| Label Mapping | cityscapes_to_label | 复用 S4C | ✅ 完全一致 |
| FOV Mask | ✅ 使用 | 复用 S4C | ✅ 完全一致 |
| Additional Invalids | ✅ 使用 | 复用 S4C | ✅ 完全一致 |

---

## 📝 下一步工作

### P0-High：实现动态物体 Masking
**预计时间**：0.5 小时
**预期提升**：IoU +5~10

**实施计划**：
1. 定义动态类别（car, person, rider）
2. 在训练循环中生成 static_mask
3. 修改 loss 计算以使用 mask

### P1：启用 MapAnything 初始化
**预计时间**：0.2 小时
**预期提升**：IoU +5~10

**实施计划**：
1. 移除 `--disable_mapanything_init`
2. 确保 MapAnything 权重可用
3. 重新训练

### P1：生成原始分辨率伪标签
**预计时间**：2 小时
**预期提升**：mIoU +2~5

**实施计划**：
1. 使用 Mask2Former 重新生成 376×1408 伪标签
2. 修改训练脚本使用原始分辨率
3. 重新训练

---

## 🐛 故障排查

### 如果训练报错
1. 检查 gsplat 是否正确编译（`TORCH_CUDA_ARCH_LIST='8.9'`）
2. 检查数据路径是否正确
3. 检查 conda 环境是否激活

### 如果 IoU 仍然很低
1. 增大 `free_space_lambda`（0.1 → 0.5）
2. 检查训练日志中 `fs` 值是否下降
3. 使用 `--debug_stats` 检查渲染深度范围

### 如果训练不稳定
1. 降低 `free_space_lambda`（0.1 → 0.05）
2. 增加学习率衰减
3. 添加梯度裁剪

---

## 📚 参考资料

### 论文
- S4C: Self-Supervised Scene Completion from Single-View Depth
- GaussianFormer: Scene as Gaussians for Vision-Based End-to-End Autonomous Driving
- NeRF: Neural Radiance Fields

### 代码库
- S4C: github.com/ahayler/s4c
- GaussianFormer: github.com/huang-yh/GaussianFormer
- gsplat: github.com/nerfstudio-project/gsplat

### 项目文档
- `project-spec.md` - 完整项目设计文档
- `architecture_gap_analysis.md` - 架构诊断报告
- `FREE_SPACE_LOSS_IMPLEMENTATION.md` - Free-Space Loss 实现细节

---

## ✅ 验收标准

### 阶段 1（当前）：Free-Space Loss 实现
- [x] 渲染器返回 depth
- [x] Free-Space Loss 函数实现
- [x] 训练集成完成
- [x] 单元测试通过
- [x] 文档完整

### 阶段 2：训练验证
- [ ] 训练 5000 steps 完成
- [ ] IoU 提升到 5~15
- [ ] 训练日志显示 `fs` 值正常下降
- [ ] 无 NaN/Inf 错误

### 阶段 3：最终目标
- [ ] IoU ≥ 41
- [ ] mIoU ≥ 11
- [ ] 评测结果与 S4C 可比

---

## 🙏 致谢
本实现基于 S4C、GaussianFormer 和 gsplat 的优秀工作。




