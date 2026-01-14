# VGM-GS-S4C Loss 配置完整说明

## 📊 总 Loss 公式

```python
Total Loss = 
    loss_photo                                    # RGB 重建损失
    + sem_lambda * loss_sem                      # 语义分割损失
    + voxel_reg_weight * voxel_reg               # 体素正则化损失
    + smooth_lambda * loss_smooth                # 深度平滑损失
    + free_space_lambda * loss_free_space        # 自由空间损失（关键！）
```

---

## 1. 📸 RGB 重建损失 (Photometric Loss)

### 1.1 函数定义
```python
def photo_l1_ssim(pred_rgb, gt_rgb, *, ssim_lambda)
    l1 = mean(|pred_rgb - gt_rgb|)                    # L1 损失
    ssim_res = mean(1 - SSIM(pred_rgb, gt_rgb))      # SSIM 残差
    return (1 - ssim_lambda) * l1 + ssim_lambda * ssim_res
```

### 1.2 含义与作用
- **目的**: 确保渲染的 RGB 图像与真实图像相似
- **组成**:
  - **L1 损失**: 逐像素颜色差异，捕捉亮度误差
  - **SSIM 损失**: 结构相似性，捕捉纹理和结构信息
- **物理意义**: 确保 Gaussians 的位置、颜色、不透明度能正确重建多视角图像
- **为什么重要**: 这是 NeRF/Gaussian Splatting 的核心约束，建立 3D 结构与 2D 观察的对应关系

### 1.3 参数配置
| 参数 | 默认值 | 说明 | 推荐范围 |
|------|--------|------|----------|
| `--supervise_rgb` | False (flag) | 是否启用 RGB 监督 | 必须启用 |
| `--ssim_lambda` | 0.2 | SSIM 项的权重 | 0.1 ~ 0.3 |

**⚠️ 注意**: `--supervise_rgb` 是一个开关，如果启用，loss 中才会包含这一项。

---

## 2. 🎨 语义分割损失 (Semantic Loss)

### 2.1 函数定义
```python
def semantic_nll_from_probs(pred_probs, target, *, ignore_index)
    # pred_probs: (B,C,H,W) 渲染后的每像素类别概率
    # target: (B,H,W) 伪标签（Cityscapes 19类，0-18，255=ignore）
    nll = -log(p(target_class) + eps)  # 负对数似然
    return mean(nll[valid_pixels])
```

### 2.2 含义与作用
- **目的**: 确保渲染的语义预测与伪标签匹配
- **监督来源**: Mask2Former 生成的伪语义标签（Cityscapes 19类）
- **物理意义**: 每个 Gaussian 应该预测正确的语义类别，渲染时正确混合
- **为什么重要**: 
  - 为 SSC (Semantic Scene Completion) 提供语义监督
  - 帮助模型理解场景语义结构
  - 结合 free-space loss 可以学习正确的 3D 占用分布

### 2.3 参数配置
| 参数 | 默认值 | 说明 | 推荐范围 |
|------|--------|------|----------|
| `--sem_lambda` | 1.0 | 语义损失权重 | 0.5 ~ 2.0 |
| `--ignore_index` | 255 | 忽略的类别标签 | 固定 |

**动态对象掩码**:
- `--mask_dynamic_objects`: 是否屏蔽动态对象（车辆、行人等）
- `--dynamic_classes_cityscapes`: "11,12,13,14,15,16,17,18" (person, rider, car, truck, bus, train, motorcycle, bicycle)
- **作用**: 避免动态对象的错误监督影响静态场景重建

---

## 3. 📏 深度平滑损失 (Depth Smoothness Loss)

### 3.1 函数定义
```python
def depth_smoothness(pred_depth, img_01, *, downsample_to_pred=True)
    # pred_depth: (B,1,h,w) 预测的深度图（token分辨率）
    # img_01: (B,3,H,W) RGB 图像
    depth_grad_x = |depth[:,:,1:] - depth[:,:,:-1]|  # X 方向梯度
    depth_grad_y = |depth[:,1:,:] - depth[:,:-1,:]|  # Y 方向梯度
    img_grad_x = mean(|img[:,:,1:] - img[:,:,:-1]|)  # 图像梯度
    img_grad_y = mean(|img[:,1:,:] - img[:,:-1,:]|)  # 图像梯度
    
    # 边缘感知权重：在图像边缘处允许深度不连续
    weight_x = exp(-img_grad_x)  # 图像边缘处权重小
    weight_y = exp(-img_grad_y)
    
    return mean(depth_grad_x * weight_x) + mean(depth_grad_y * weight_y)
```

### 3.2 含义与作用
- **目的**: 鼓励深度预测在平滑区域平滑，但保留深度不连续性（物体边界）
- **边缘感知**: 使用图像梯度作为权重，在纹理边缘处允许深度突变
- **物理意义**: 
  - 同一物体表面深度应该平滑
  - 物体边界处深度应该不连续（遮挡边界）
- **为什么重要**: 帮助深度预测头学习合理的几何先验，避免深度噪声

### 3.3 参数配置
| 参数 | 默认值 | 说明 | 推荐范围 |
|------|--------|------|----------|
| `--smooth_lambda` | 0.01 | 深度平滑损失权重 | 0.005 ~ 0.05 |

**⚠️ 注意**: 
- 这个 loss 作用于**keyframe 的预测深度**（token 分辨率，而非渲染分辨率）
- 权重通常很小，因为这是辅助正则化项

---

## 4. 🔴 自由空间损失 (Free-space Loss) - **最关键！**

### 4.1 函数定义
```python
def free_space_loss_depth_based(
    rendered_depth, rendered_alpha, *, 
    mask, depth_bins, num_samples=64,
    depth_min=1.0, depth_max=72.0
)
    # 对每个像素的射线，从 near 到 rendered_depth 采样 N 个点
    depth_samples = linspace(depth_min, rendered_depth, num_samples)
    
    # 自由空间权重：t < rendered_depth 时权重高，t > rendered_depth 时权重低
    free_space_weight = sigmoid((rendered_depth - depth_samples) / tau)
    
    # 简化的不透明度近似：假设不透明度均匀分布在射线前段
    sample_penalty = alpha * free_space_weight
    
    # 损失：惩罚在自由空间（射线前段）中的高不透明度
    return mean(sample_penalty)
```

### 4.2 含义与作用
- **目的**: **确保相机和被观察物体之间的空间是空的（自由空间）**
- **核心约束**: 
  - 对于每个像素，如果渲染深度是 D̂ 米
  - 那么从相机到 D̂ 米之间的所有位置应该是透明的（低不透明度）
  - 只有接近或超过 D̂ 米的位置才能有高不透明度（物体表面）
- **物理意义**: 这是 SSC (Semantic Scene Completion) 中**学习占用分布**的核心约束
  - 如果没有这个约束，模型无法学习正确的深度和 3D 占用
  - 模型可能会在错误的位置放置高不透明度的 Gaussians
- **为什么关键**: 
  - ✅ **这是唯一直接约束 3D 几何的 loss**
  - ✅ RGB 和语义 loss 都是 2D 监督，无法区分深度歧义
  - ✅ **没有 free-space loss，模型深度预测会崩溃**（我们刚刚验证过！）

### 4.3 参数配置
| 参数 | 默认值 | 说明 | 推荐范围 |
|------|--------|------|----------|
| `--free_space_lambda` | **0.0** ⚠️ | 自由空间损失权重 | **0.1 ~ 1.0** |
| `--free_space_num_samples` | 64 | 沿射线采样的深度点数 | 32 ~ 128 |

**⚠️ 关键问题**: 
- **默认值是 0.0（禁用）！** 这是之前 IoU 极低的根本原因！
- **必须设置为 0.1 ~ 1.0 才能正常训练**
- 推荐值: **0.5** (已在修复后的 `train_192x640.sh` 中设置)

**工作原理**:
1. 对每个像素的射线，从 `depth_min=1.0m` 到 `rendered_depth` 采样 64 个点
2. 计算每个采样点的"自由空间权重"（越接近相机权重越高）
3. 惩罚高不透明度 × 高自由空间权重的组合
4. 这样模型会被迫将 Gaussians 放在正确的深度位置

---

## 5. 📦 体素正则化损失 (Voxel Regularization)

### 5.1 函数定义
```python
voxel_reg = pred.get("voxel_sigma_mean", 0.0)
# 这是模型中 3D CNN 阶段输出体素占用场的均值
```

### 5.2 含义与作用
- **目的**: 正则化体素占用场，避免过度占用
- **来源**: 模型内部的 self-encoding 阶段（Gaussian → Voxel → Gaussian）
- **物理意义**: 控制整体场景的占用密度
- **为什么存在**: 防止模型在体素空间中过度填充

### 5.3 参数配置
| 参数 | 默认值 | 说明 | 推荐范围 |
|------|--------|------|----------|
| `--voxel_reg_weight` | 0.0 | 体素正则化权重 | 通常保持 0.0 |

**⚠️ 注意**: 这个 loss 通常保持为 0，除非发现模型预测过多占用体素。

---

## 📋 默认配置总结

### 当前修复后的配置 (train_192x640.sh)

```bash
--supervise_rgb                    # ✅ 启用 RGB 监督
--ssim_lambda 0.2                  # SSIM 权重 20%
--sem_lambda 1.0                   # 语义损失权重 1.0
--smooth_lambda 0.01               # 深度平滑权重 0.01
--free_space_lambda 0.5            # ✅ 自由空间损失权重 0.5 (修复后)
--free_space_num_samples 64        # 自由空间采样点数 64
--voxel_reg_weight 0.0             # 体素正则化禁用
--mask_dynamic_objects             # ✅ 屏蔽动态对象
```

### 之前的错误配置（导致 IoU ≈ 0）

```bash
--free_space_lambda 0.0            # ❌ 禁用！导致深度崩溃
--voxel_reg_weight 0.0             # OK，通常保持 0
```

---

## 🎯 Loss 权重选择指南

### 1. **Free-space Loss (最关键)**
- **必须启用**: `free_space_lambda > 0`
- **推荐值**: 0.5
- **调参范围**: 
  - 如果深度预测不稳定: 提高到 0.8 ~ 1.0
  - 如果细节丢失: 降低到 0.1 ~ 0.3

### 2. **Semantic Loss**
- **默认**: `sem_lambda = 1.0` (与 RGB loss 同量级)
- **调参范围**: 
  - 如果语义预测不准: 提高到 1.5 ~ 2.0
  - 如果语义与 RGB 冲突: 降低到 0.5 ~ 0.8

### 3. **RGB Loss (SSIM)**
- **默认**: `ssim_lambda = 0.2` (80% L1 + 20% SSIM)
- **调参范围**: 
  - 如果图像模糊: 提高 `ssim_lambda` 到 0.3 ~ 0.5
  - 如果色彩偏差: 降低 `ssim_lambda` 到 0.1

### 4. **Depth Smoothness**
- **默认**: `smooth_lambda = 0.01` (很小的正则化项)
- **调参范围**: 
  - 如果深度噪声大: 提高到 0.02 ~ 0.05
  - 如果深度细节丢失: 降低到 0.005 或禁用

---

## 📊 训练日志解读

典型的训练日志格式：
```
epoch=0 step=0 loss=3.2460 photo=0.3146 sem=2.9311 fs=0.0000 smooth=0.0294 voxel_reg=0.6066 sup_views=2
```

| 字段 | 含义 | 正常范围 | 异常情况 |
|------|------|----------|----------|
| `loss` | 总损失 | 0.5 ~ 5.0 | > 10 或 NaN |
| `photo` | RGB 重建损失 | 0.1 ~ 0.5 | > 1.0 |
| `sem` | 语义损失 | 0.5 ~ 3.0 | > 5.0 或 0.0 |
| `fs` | **自由空间损失** | **0.01 ~ 0.5** | **始终为 0.0000** ❌ |
| `smooth` | 深度平滑 | 0.001 ~ 0.05 | > 0.1 |
| `voxel_reg` | 体素正则化 | 0.0 ~ 1.0 | 通常保持较小 |

**⚠️ 关键检查点**:
1. **`fs` 必须 > 0** - 如果始终为 0.0000，说明 free-space loss 未启用
2. **`photo` 应该逐渐下降** - 从 0.3 → 0.2 → 0.15
3. **`sem` 应该逐渐下降** - 从 2.9 → 1.0 → 0.3
4. **`loss` 应该稳定下降** - 不会突然跳跃

---

## 🔧 常见问题排查

### Q1: IoU 极低（~0.001），为什么？
**A**: 检查 `fs` 是否为 0.0000
- 如果是: **启用 `--free_space_lambda 0.5`**
- 如果启用后仍然低: 检查深度预测是否正确（应该多样化，不是全部相同值）

### Q2: 深度预测全部相同值（如全部 36.8m），为什么？
**A**: 
1. **Free-space loss 未启用** → 启用它
2. 如果已启用但深度仍然崩溃 → 提高 `free_space_lambda` 到 1.0
3. 检查 RGB loss 是否过大（可能掩盖了几何监督）

### Q3: 语义预测全是同一类，为什么？
**A**: 
1. 检查 `sem_lambda` 是否太小（应该 ≥ 0.5）
2. 检查伪标签是否正确加载
3. 检查 `mask_dynamic_objects` 是否屏蔽了太多区域

### Q4: RGB 重建质量差，怎么办？
**A**: 
1. 提高 `ssim_lambda` 到 0.3 ~ 0.5（更关注结构）
2. 检查 opacity 分布（应该有足够的 > 0.5 的点）
3. 检查 Gaussian 数量（应该 > 1000，如果使用 MapAnything）

---

## 📚 参考文献

- **Free-space Loss**: 基于 NeRF 和 S4C 的几何约束思想
- **Semantic Loss**: 用于 SSC 的标准语义监督
- **Depth Smoothness**: Monodepth 和相关的自监督深度估计方法

---

## ✅ 总结检查清单

训练前必须检查：
- [ ] `--free_space_lambda > 0` ✅ (推荐 0.5)
- [ ] `--supervise_rgb` 已启用 ✅
- [ ] `--sem_lambda >= 0.5` ✅ (推荐 1.0)
- [ ] `--mask_dynamic_objects` 已启用（如果有动态对象）✅

训练时观察：
- [ ] `fs` loss 应该 > 0 ✅
- [ ] `photo` 和 `sem` 应该逐渐下降 ✅
- [ ] `loss` 不应该突然跳跃 ✅

评估时验证：
- [ ] 深度预测应该多样化（不是全部相同）✅
- [ ] Opacity 应该合理分布（mean > 0.3, max > 0.7）✅
- [ ] 点应该大部分在 SSCBench 网格内（>30%）✅
