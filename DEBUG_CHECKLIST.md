# VGM-GS-S4C Debug 检查清单

## 当前问题分析

从评估结果来看：
```
size=51.2m best_occ_iou=0.0010 best_sigma=0.05 tp=6425 fp=13551 fn=6591950
```

**关键发现：**
- TP (True Positive) = 6,425 (正确预测为占用)
- FN (False Negative) = 6,591,950 (漏检，GT有占用但预测为空)
- **FN/TP ≈ 1000:1** → 模型几乎没有预测任何占用体素！

---

## 🔍 Debug 断点位置 (按执行顺序)

### 阶段 1: 模型加载检查
**文件**: `evaluate_ff_sscbench.py` 第 342-347 行

```python
model = FFSceneModel(FFSceneConfig(init_opacity=float(args.init_opacity))).to(device)
missing, unexpected = model.load_state_dict(payload["model"], strict=strict)
```

| 检查项 | 正常值 | 异常情况 |
|--------|--------|----------|
| `global_step` | >1000 | 0 表示未训练 |
| `missing` keys | [] (空) | 有缺失说明模型结构不匹配 |
| `unexpected` keys | [] (空) | 有多余说明 checkpoint 版本不对 |

---

### 阶段 2: MapAnything 初始化点云
**文件**: `evaluate_ff_sscbench.py` 第 514-524 行

```python
init_points_velo = map_init.infer_points_from_window(...)
```

| 检查项 | 正常值 | 异常情况 |
|--------|--------|----------|
| `init_points_velo.shape` | (P, 3), P ≈ 10000-20000 | P=0 或 None |
| `init_points_velo` X 范围 | [0, 51.2] | 负值或 >100 |
| `init_points_velo` Y 范围 | [-25.6, 25.6] | 超出范围 |
| `init_points_velo` Z 范围 | [-2, 4.4] | 超出范围 |

**⚠️ 重点断点**: 检查点云是否在 SSCBench 体素网格内！

SSCBench 体素网格定义：
```python
origin = [0.0, -25.6, -2.0]  # velodyne 坐标
dims = [256, 256, 32]        # 体素数量
voxel_size = 0.2             # 米
# 因此范围是 X[0, 51.2], Y[-25.6, 25.6], Z[-2, 4.4]
```

---

### 阶段 3: 模型前向传播 (FFSceneModel.forward)
**文件**: `ff/scene_model.py` 第 469-705 行

#### 3.1 Self-encoding 输出
**断点**: `scene_model.py` 第 502 行

```python
enc = self._self_encode(img_m11_chw=img0, K_norm=K0)
```

| 检查项 | 正常值 | 异常情况 |
|--------|--------|----------|
| `enc["pred_depth"]` | [1, 72] 米 | 全0 或 全最大值 |
| `enc["anchor_feat"]` | 非零，范围 [-5, 5] | 全0 或 NaN |
| `enc["opacities"]` 初始值 | [0, 1] | 全 0.1 (init 默认) |

#### 3.2 Refinement 后的输出
**断点**: `scene_model.py` 第 693 行 (return 之前)

| 检查项 | 正常值 | ⚠️ 异常情况 |
|--------|--------|----------|
| **`opacities`** | **范围 [0.1, 0.9], mean > 0.3** | **mean < 0.1 或 max < 0.3** |
| `scales` | [0.05, 1.2] 米 | 全最小值 0.05 |
| `sem_logits` | 有差异化的类别预测 | 全部相同 |
| `means_velo` X | [0, 51.2] 内有点 | 几乎没有点在范围内 |
| `means_velo` Y | [-25.6, 25.6] | 同上 |
| `means_velo` Z | [-2, 4.4] | 同上 |

**🔴 最关键检查**: 
```python
# 计算在 SSCBench 网格内的点比例
inside = (means_velo[:, 0] >= 0) & (means_velo[:, 0] < 51.2) & \
         (means_velo[:, 1] >= -25.6) & (means_velo[:, 1] < 25.6) & \
         (means_velo[:, 2] >= -2) & (means_velo[:, 2] < 4.4)
inside_ratio = inside.float().mean()
# 正常值: > 0.3 (30% 以上)
# 异常值: < 0.05 (不到 5%)
```

---

### 阶段 4: 体素化 (Gaussian → Voxel)
**文件**: `evaluate_ff_sscbench.py` 第 628-639 行

```python
_sigma_sum, sigma, sem_vox = splat_gaussians_to_voxels_gaussian_kernel(
    means_xyz=means_velo,
    opacities=opacities.view(-1, 1),
    scales_xyz=scales,
    sem_probs=sem_probs,
    grid=grid,
    max_radius=int(args.voxel_max_radius),
)
```

| 检查项 | 正常值 | ⚠️ 异常情况 |
|--------|--------|----------|
| `sigma.max()` | > 0.5 | < 0.1 |
| `sigma.mean()` | > 0.01 | < 0.001 |
| 占用体素数 (σ > 0.1) | > 100,000 | < 10,000 |

**🔴 关键**: 如果 `sigma.max() < 0.3`，说明：
1. opacity 太低
2. 点不在网格内
3. scale 太小导致 splat 范围太窄

---

### 阶段 5: IoU 计算
**文件**: `evaluate_ff_sscbench.py` 第 718-724 行

检查占用阈值后的统计：
```python
# 预测占用 = sigma > threshold
pred_occ = sigmas > args.sigma_cutoff
```

| 检查项 | 正常值 | 异常情况 |
|--------|--------|----------|
| 预测占用体素数 | 与 GT 同量级 (几十万) | 只有几千 |
| GT 占用体素数 | ~300万 (51.2m) | N/A |
| TP | > 100,000 | < 10,000 |

---

## 📊 关键数值总结表

| 阶段 | 变量 | 正常范围 | 问题指示值 |
|------|------|----------|-----------|
| MapAnything | 点数 | 10,000 - 20,000 | < 1,000 |
| MapAnything | X 范围 | [0, 51.2] | 负值或 >100 |
| Model | `opacities.mean()` | **> 0.3** | **< 0.1** ❌ |
| Model | `opacities.max()` | **> 0.7** | **< 0.3** ❌ |
| Model | 网格内点比例 | > 30% | < 5% ❌ |
| Voxel | `sigma.max()` | > 0.5 | < 0.1 ❌ |
| Voxel | 占用数 (σ>0.1) | > 100k | < 10k ❌ |
| IoU | TP | > 100k | < 10k ❌ |

---

## 🔧 Debug 命令快速参考

### 1. 在评估脚本中添加打印 (第 540-545 行后)

```python
# === DEBUG: 检查模型输出 ===
print(f"[DEBUG] means_velo: shape={means_velo.shape}, range X=[{means_velo[:, 0].min():.1f}, {means_velo[:, 0].max():.1f}]")
print(f"[DEBUG] means_velo: range Y=[{means_velo[:, 1].min():.1f}, {means_velo[:, 1].max():.1f}]")
print(f"[DEBUG] means_velo: range Z=[{means_velo[:, 2].min():.1f}, {means_velo[:, 2].max():.1f}]")
print(f"[DEBUG] opacities: min={opacities.min():.4f}, max={opacities.max():.4f}, mean={opacities.mean():.4f}")
print(f"[DEBUG] scales: min={scales.min():.4f}, max={scales.max():.4f}, mean={scales.mean():.4f}")

# 检查网格内点比例
inside = (means_velo[:, 0] >= 0) & (means_velo[:, 0] < 51.2) & \
         (means_velo[:, 1] >= -25.6) & (means_velo[:, 1] < 25.6) & \
         (means_velo[:, 2] >= -2) & (means_velo[:, 2] < 4.4)
print(f"[DEBUG] Points inside grid: {inside.sum()}/{len(inside)} = {inside.float().mean()*100:.1f}%")
```

### 2. 在体素化后检查 (第 639 行后)

```python
# === DEBUG: 检查体素化结果 ===
print(f"[DEBUG] sigma: min={sigma.min():.6f}, max={sigma.max():.6f}, mean={sigma.mean():.6f}")
print(f"[DEBUG] Voxels with sigma > 0.1: {(sigma > 0.1).sum().item()}")
print(f"[DEBUG] Voxels with sigma > 0.05: {(sigma > 0.05).sum().item()}")
```

---

## 🎯 最可能的问题根源

根据 IoU 结果分析，最可能的问题是：

### 假设 1: Opacity 太低 (最可能)
- 模型学到的 opacity 可能都很低 (< 0.1)
- 体素化时 sigma = 1 - exp(-sum(opacity))，如果 opacity 都很小，sigma 也会很小
- **验证方法**: 检查 `opacities.mean()` 和 `opacities.max()`

### 假设 2: 坐标系错误
- 预测的点可能不在 SSCBench 网格范围内
- **验证方法**: 检查 `means_velo` 的范围和网格内点比例

### 假设 3: Free-space loss 缺失
- 没有 free-space 约束，模型没有学会哪里应该"空"
- 导致 opacity 分布不正确
- **验证方法**: 检查训练配置中 `free_space_lambda`

---

## 📝 Debug 优先级

1. **首先检查 opacity** - 在 `evaluate_ff_sscbench.py` 第 542-543 行设断点
2. **然后检查坐标范围** - 确认点在 SSCBench 网格内
3. **最后检查体素化** - 确认 sigma 值合理

使用 launch.json 中的 "Debug Evaluate (30 epochs)" 配置开始调试。
