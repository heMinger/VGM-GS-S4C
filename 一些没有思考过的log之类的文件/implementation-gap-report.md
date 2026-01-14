# 对话总结与实现差距分析报告

## 一、对话核心结论总结

### 1.1 项目目标
- **任务**：自监督语义场景补全（SSC），输出 Occupancy + Semantic Completion
- **约束**：仅使用单目图像序列，训练阶段不使用 3D Ground Truth
- **目标指标**：IoU ≥ 41, mIoU ≥ 11（SSCBench KITTI-360 评测口径）

### 1.2 已确认的关键决策（21 问对齐表）

| # | 问题 | 决策 | 代码状态 |
|---|------|------|----------|
| 1 | 位姿使用 | 固定官方位姿，不优化（后续可小幅 refinement） | ✅ 已实现 |
| 2 | 评测协议 | 严格对齐 SSCBench/S4C（使用 refined voxel GT） | ✅ 已实现 |
| 3 | 几何约束 | 第一版加 free-space/ray consistency；伪深度作为后续增益 | ❌ **未实现** |
| 4 | 推理设定 | 单张 RGB feed-forward，不做 test-time 优化 | ✅ 已实现 |
| 5 | 高斯获取 | 单图 MapAnything 初始化 → GaussianFormer 三步细化 | ✅ 已实现 |
| 6 | MapAnything 输入 | 只给单张 RGB（训练可窗口多帧） | ✅ 已实现 |
| 7 | 相机内参 K | 允许使用 | ✅ 已实现 |
| 8 | 体素坐标系 | 对齐 velodyne 局部体素（SSCBench） | ✅ 已实现 |
| 9 | cam→velo 外参 | 允许使用固定标定 | ✅ 已实现 |
| 10 | 图像分辨率 | 原始分辨率（无 crop） | ✅ 已实现 |
| 11 | K 更新 | 无 crop 时使用归一化内参自洽 | ✅ 已实现 |
| 12 | 伪标签分辨率 | 决定重生成原始分辨率 | ❌ **未实现**（仍用 192×640） |
| 13 | 左/右目 | 只用左目 image_00 | ✅ 已实现 |
| 14 | 多视角采样 | 相邻多帧 + 未来随机侧视角混合 | ✅ 已实现 |
| 15 | 伪标签对齐策略 | 第一版重生成原始分辨率伪标签 | ❌ **未实现** |
| 16 | 伪标签模型 | Mask2Former（替换 Panoptic-DeepLab） | ❌ **未实现**（仍用 PD） |
| 17 | 标签空间 | Cityscapes 19 类 trainId | ⚠️ 需确认映射 |
| 18 | 置信度保存 | 保存像素置信度用于加权/ignore | ❌ **未实现** |
| 19 | 第一版几何约束 | free-space/ray consistency（B） | ❌ **未实现** |
| 20 | 第一版默认 | 加入 free-space | ❌ **未实现** |
| 21 | 实现顺序 | 先用渲染深度 D̂ 跑通，再补 T(t) | ❌ **未实现** |
| 22 | 动态物体 | 使用 thing 类 mask/降权 | ❌ **未实现** |

---

## 二、代码库当前实现状态

### 2.1 ✅ 已实现的模块

#### A. 数据加载与预处理
```
位置：s4c/datasets/kitti_360/kitti_360_dataset.py
```
- KITTI-360 图像加载（原始分辨率支持）
- 位姿/标定加载
- 归一化内参处理
- panoptic_deeplab 伪标签加载（192×640）

#### B. MapAnything 初始化
```
位置：ssc_gs/initialize/mapanything_init.py
```
- 单图/多帧窗口推理
- 原始分辨率图像输入支持
- 缓存机制
- world 坐标系输出

#### C. FFSceneModel（GaussianFormer 三步细化）
```
位置：ssc_gs/ff/scene_model.py
```
- Self-Encoding：Frozen DINOv2 特征提取 + 深度/属性预测
- 3D Interaction：体素化 + Sparse/Dense 3D CNN + 去体素化
- ICA：DeformableICA 多视角多尺度特征注入
- Refinement Head：属性残差预测

#### D. gsplat 渲染
```
位置：ssc_gs/render/gsplat_renderer.py
```
- RGB 渲染
- 语义 logits 渲染
- 多分辨率支持

#### E. 损失函数（部分）
```
位置：ssc_gs/losses.py
```
- photo_l1_ssim：L1 + SSIM 光度损失
- semantic_nll_from_probs：概率 NLL 语义损失
- depth_smoothness：边缘感知深度平滑

#### F. 评测脚本
```
位置：ssc_gs/scripts/evaluate_ff_sscbench.py
```
- 完整 SSCBench 评测流程
- Gaussians → 体素转换
- IoU/mIoU 计算

---

### 2.2 ❌ 未实现的关键模块

#### A. Free-space / Ray Consistency Loss
**状态**：完全未实现

**需要实现**：
```python
# 方案 A：基于渲染深度 D̂
def free_space_depth_loss(rendered_depth, expected_depth, ...):
    # 约束：表面之前的射线段为空
    pass

# 方案 B：基于透射率 T(t)
def ray_consistency_loss(transmittance_along_ray, ...):
    # 约束：累积透射率分布形状
    pass
```

**gsplat 支持情况**：
- gsplat v1.5+ 的 `rasterization()` 可返回 `render_depth_expected`
- 当前 `GSplatRenderer` 未暴露深度输出

**建议修改**：
1. 修改 `GSplatRenderer.render()` 返回渲染深度
2. 实现 `free_space_loss()` 函数
3. 在 `ff_train.py` 训练循环中添加 loss 项

---

#### B. 动态物体 Mask/降权
**状态**：完全未实现

**需要实现**：
```python
# 1. 定义动态类别列表（Cityscapes trainId）
DYNAMIC_CLASSES = [11, 12, 13, 14, 15, 16, 17, 18]  # person, rider, car, truck, bus, ...

# 2. 生成 mask
def get_dynamic_mask(seg_labels, dynamic_classes):
    mask = torch.zeros_like(seg_labels, dtype=torch.bool)
    for cls in dynamic_classes:
        mask |= (seg_labels == cls)
    return mask

# 3. 在 photo/sem/free-space loss 中应用
loss_photo = (loss_photo_map * ~dynamic_mask).mean()
```

**影响位置**：
- `ssc_gs/ff_train.py` 的 `_run_one_batch()`

---

#### C. 原始分辨率伪标签（Mask2Former）
**状态**：完全未实现

**当前问题**：
- 伪标签目录 `data_192x640` 是 192×640 分辨率
- 代码在原始分辨率训练时会 `INTER_NEAREST` 上采样（质量差）

**需要实现**：
1. Mask2Former 推理脚本（Cityscapes 19 类）
2. 原始分辨率伪标签保存
3. 每像素置信度保存（logits max 或 entropy）
4. 数据集加载器支持置信度

---

#### D. 置信度加权
**状态**：完全未实现

**需要修改**：
```python
# kitti_360_dataset.py
def load_segmentation_with_confidence(self, path):
    seg = ...  # (H,W) int
    conf = ...  # (H,W) float [0,1]
    return seg, conf

# ff_train.py
loss_sem = semantic_nll_from_probs(pred_probs, target, 
                                    confidence_weight=conf,  # 新增参数
                                    ignore_index=255)
```

---

## 三、按优先级排序的实现清单

### P0（必须实现才能达到目标 IoU/mIoU）

| 优先级 | 模块 | 工作量估计 | 影响 |
|--------|------|-----------|------|
| P0-1 | **Free-space Loss (D̂ 版)** | 2-3 天 | IoU 核心提升项 |
| P0-2 | **动态物体 Mask** | 0.5-1 天 | 避免训练噪声 |
| P0-3 | **GSplatRenderer 返回深度** | 0.5 天 | P0-1 前置依赖 |

### P1（显著提升上限）

| 优先级 | 模块 | 工作量估计 | 影响 |
|--------|------|-----------|------|
| P1-1 | **原始分辨率伪标签生成** | 1-2 天 | 边界质量提升 |
| P1-2 | **Mask2Former 替换 PD** | 1 天 | 伪标签质量提升 |
| P1-3 | **置信度加权 Loss** | 0.5 天 | 抗噪声能力提升 |

### P2（后续增益项）

| 优先级 | 模块 | 工作量估计 | 影响 |
|--------|------|-----------|------|
| P2-1 | Free-space Loss (T(t) 版) | 1 天 | 几何约束更严格 |
| P2-2 | 伪深度正则 (DepthAnything3) | 1-2 天 | 辅助几何初始化 |

---

## 四、待确认/缺失信息清单

以下信息在对话中未明确给出，需要你补充：

### 4.1 伪标签生成

1. **Mask2Former 具体权重**：用 Cityscapes 官方训练的哪个版本？
   - 例如：`facebook/mask2former-swin-large-cityscapes-semantic`
2. **置信度保存格式**：保存 logits max / softmax max / entropy？文件格式 `.npy` 还是 `.png`？
3. **输出目录结构**：`/data/lmh_data/KITTI360/mask2former_cityscapes_hr/` ?

### 4.2 动态类别清单

4. **Cityscapes trainId 动态类列表**（建议）：
   ```
   11: person
   12: rider
   13: car
   14: truck
   15: bus
   16: train
   17: motorcycle
   18: bicycle
   ```
   请确认是否全包含？

### 4.3 Free-space Loss

5. **D̂ 版公式**：
   - 对于每条射线，如何定义"表面之前为空"的约束？
   - 采样点数？权重 schedule？
6. **阈值与权重**：`lambda_freespace = ?`，是否需要 warmup？

### 4.4 训练资源

7. **GPU 型号与显存**：例如 A100 80G？
8. **Batch size**：原始分辨率 + 多视角监督下可接受的 batch size？
9. **训练时长预算**：目标多少小时/epochs？

### 4.5 其他

10. **DINOv2 型号**：ViT-Base (86M) 还是 ViT-Large (300M)？当前代码默认 ViT-Base。
11. **Densification 策略**：是否需要实现分裂/克隆？当前代码未实现。

---

## 五、建议的实施顺序

```mermaid
graph TD
    A[当前状态: ff_train.py 可运行] --> B[P0-3: GSplatRenderer 返回深度]
    B --> C[P0-1: Free-space Loss D̂ 版]
    C --> D[P0-2: 动态物体 Mask]
    D --> E[验证训练稳定性 & IoU 提升]
    E --> F{IoU ≥ 41?}
    F -->|是| G[进入 P1 优化]
    F -->|否| H[调参 / 检查坐标系对齐]
    G --> I[P1-1: 原始分辨率伪标签]
    I --> J[P1-2: Mask2Former]
    J --> K[P1-3: 置信度加权]
    K --> L[P2: 更多增益项]
```

---

## 六、附：关键代码位置速查

| 功能 | 文件 | 行号/函数 |
|------|------|-----------|
| 训练主循环 | `ssc_gs/ff_train.py` | `_run_one_batch()` |
| 模型前向 | `ssc_gs/ff/scene_model.py` | `FFSceneModel.forward()` |
| 渲染器 | `ssc_gs/render/gsplat_renderer.py` | `GSplatRenderer.render()` |
| 损失函数 | `ssc_gs/losses.py` | `photo_l1_ssim()`, `semantic_nll_from_probs()` |
| MapAnything | `ssc_gs/initialize/mapanything_init.py` | `infer_points_from_window()` |
| 伪标签加载 | `s4c/datasets/kitti_360/kitti_360_dataset.py` | `load_segmentation_images()` |
| 标签映射 | `s4c/scripts/benchmarks/sscbench/label_maps.yaml` | 全文件 |
| 评测 | `ssc_gs/scripts/evaluate_ff_sscbench.py` | `main()` |

---

*生成时间：2026-01-07*
*基于 `/home/lmh/VGM-GS-S4C` 代码库分析*

