# 评测结果分析

## 评测时间
2026-01-08

## 训练配置
- **Checkpoint**: checkpoints_seq0_fs_fixed/latest.pt (step 9500)
- **Free-Space Loss**: λ=0.5 ✅
- **数据集**: KITTI-mini seq=0 (400 帧)
- **训练日志**: Free-Space Loss 从 0.42 下降到 0.02 ✅

## 评测结果

### 完整评测（2097 个 voxel GT）
```
size=51.2m occ_iou=0.0003 tp=2061 fp=618 fn=6,580,515
size=51.2m mIoU=0.0000
```

### 对比
| 版本 | IoU | mIoU | 说明 |
|------|-----|------|------|
| Baseline (seq=0→seq=9) | 0.0006 | 0.0000 | 无 Free-Space |
| + Free-Space λ=0.1 (seq=0→seq=9) | 0.0033 | 0.0000 | 5.5 倍提升 |
| **+ Free-Space λ=0.5 (seq=0→seq=0)** | **0.0003** | **0.0000** | ❌ **反而下降** |

---

## 问题诊断

### 为什么 Free-Space Loss 正常下降，但 IoU 仍然极低？

#### 可能原因 1: Free-Space Loss 的实现问题
**当前实现**:
```python
loss_free_space = alpha * sigmoid((D̂ - t) / tau)
```

**问题**:
- 这个 loss 可能导致网络学会"把所有 Gaussian 的 opacity 降到极低"
- 而不是"在正确的位置预测占据"

**证据**:
- tp=2061（预测占据）vs fn=6,580,515（应该占据但未预测）
- 预测占据率：2061/(2061+6580515) = 0.03%
- GT 占据率：~2%
- 预测严重不足

#### 可能原因 2: 缺少正向监督
**当前监督信号**:
- ✅ Semantic Loss: 监督语义（但不直接监督占据）
- ✅ RGB Loss: 监督颜色（但不直接监督占据）
- ✅ Free-Space Loss: **负监督**（惩罚不应该占据的地方）
- ❌ **缺少正向占据监督**

**问题**:
- Free-Space Loss 只告诉网络"哪里不应该有东西"
- 但没有告诉网络"哪里应该有东西"
- 网络可能学会"保守策略"：尽量不预测占据

#### 可能原因 3: Semantic Loss 的权重不足
**训练日志（step 9950）**:
```
loss=0.2506
  photo=0.0866  (34.6%)
  sem=0.1504    (60.0%)
  fs=0.0213     (8.5%)
  smooth=0.1659
  voxel_reg=0.0027
```

**分析**:
- Semantic Loss 占比最大（60%）
- 但 semantic 监督是 2D 的，不直接监督 3D 占据
- Free-Space Loss 占比较小（8.5%）

#### 可能原因 4: MapAnything 初始化被禁用
**当前配置**: `--disable_mapanything_init`

**影响**:
- Gaussians 数量少（~600 个）
- 缺乏几何先验
- 网络需要从零学习 3D 几何

---

## 根本原因分析

### Free-Space Loss 的局限性

Free-Space Loss 是**负监督**，它只能：
1. 惩罚不应该占据的地方（t < D̂）
2. 但不能鼓励应该占据的地方（t ≈ D̂）

**类比**:
- Free-Space Loss = "告诉孩子什么不能做"
- 缺少正向监督 = "没有告诉孩子什么应该做"

### S4C 是如何解决的？

S4C 使用的**不是** Free-Space Loss，而是：
1. **Depth 监督**: 直接监督 depth rendering
2. **多视角一致性**: 多个视角的 RGB/Semantic 监督自然提供几何约束

### 我们的实现与 S4C 的差异

| 维度 | S4C | 我们的实现 | 影响 |
|------|-----|-----------|------|
| Occupancy 监督 | Depth rendering | Free-Space Loss | 方向不同 |
| 初始化 | 可能有 | 禁用 MapAnything | 缺乏先验 |
| 多视角 | data_fc=3 | data_fc=1 | 监督不足 |
| 3D 表示 | 优化 Gaussians | Feed-forward 预测 | 优化难度 |

---

## 修复方案

### 方案 A: 添加深度监督（推荐）
```python
# 渲染深度
rendered_depth = rasterization(..., render_mode="ED")

# 伪深度 GT（DepthAnything3）
pseudo_depth = load_depth_anything(frame_id)

# 深度监督
loss_depth = F.l1_loss(rendered_depth, pseudo_depth)
```

**优势**:
- 直接监督 3D 几何
- 正向监督（告诉网络哪里应该有东西）
- 与 S4C 更对齐

**缺点**:
- 需要生成伪深度标签
- 伪深度可能有噪声

### 方案 B: 修改 Free-Space Loss
当前实现惩罚 t < D̂，但不鼓励 t ≈ D̂。

修改为：
```python
# 在表面附近鼓励高 opacity
surface_weight = gaussian_kernel(t - D̂, sigma=1.0)
loss_surface = -alpha * surface_weight  # 负号 = 鼓励高 opacity

# 在远离表面处惩罚高 opacity  
free_space_weight = sigmoid((D̂ - t) / tau) * (1 - surface_weight)
loss_free_space = alpha * free_space_weight

# 总损失
loss = loss_free_space + loss_surface
```

### 方案 C: 启用 MapAnything + 增加多视角
```bash
python ssc_gs/ff_train.py \
  # 移除 --disable_mapanything_init \
  --data_fc 3 \  # 改回多视角
  --free_space_lambda 0.5 \
  ...
```

**优势**:
- MapAnything 提供几何先验
- 多视角提供更强的 occupancy 约束

**缺点**:
- 需要 MapAnything 权重
- 训练数据帧数要求更高

### 方案 D: 使用 Voxel-level 占据监督
如果有 3D voxel GT，直接监督：
```python
# 将 Gaussians 体素化
voxel_occ = voxelize_gaussians(means, scales, opacities)

# 监督占据
loss_occ = F.binary_cross_entropy(voxel_occ, voxel_gt_occ)
```

但这违反了"自监督"的设定。

---

## 推荐方案

### 立即行动（方案 A + C）
1. **生成伪深度标签**（使用 DepthAnything3）
2. **添加深度监督**
3. **启用 MapAnything 初始化**
4. **增加多视角监督**（data_fc=3）

### 预期效果
- 深度监督提供正向占据信号
- MapAnything 提供几何先验
- 多视角提供更强约束
- **预期 IoU: 5~15**

---

## 经验教训

### 1. Free-Space Loss 不是万能的
- 它是**负监督**，不能单独驱动 occupancy 学习
- 需要与**正向监督**（depth, surface）配合使用

### 2. 自监督的挑战
- 没有 3D GT 的情况下，学习 3D 几何非常困难
- 需要多种间接监督信号（RGB, semantic, depth, multi-view）的组合

### 3. 初始化的重要性
- MapAnything 等几何先验至关重要
- Feed-forward 模型比优化模型更依赖好的初始化

---

## 下一步

1. ✅ **已完成**: Free-Space Loss 实现
2. ✅ **已完成**: 动态物体 Masking 实现
3. ⏳ **待实现**: 深度监督
4. ⏳ **待启用**: MapAnything 初始化
5. ⏳ **待增加**: 多视角监督

---

## 总结

**Free-Space Loss 有效吗？**
- ✅ 从实现角度：是的（loss 正常下降）
- ❌ 从效果角度：不够（IoU 仍然极低）

**为什么？**
- Free-Space Loss 是负监督，缺少正向监督
- 需要与深度监督、MapAnything 等配合使用

**下一步？**
- 实现深度监督（推荐）
- 启用 MapAnything 初始化
- 增加多视角监督

