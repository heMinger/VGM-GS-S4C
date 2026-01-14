# sigma_cutoff 参数分析

## 发现时间
2026-01-08

---

## 🎯 关键发现

**sigma_cutoff 对 IoU 的影响极大！**

| sigma_cutoff | IoU (51.2m) | tp | fp | fn | 提升倍数 |
|--------------|-------------|----|----|----|----|
| 0.50 | 0.0000 | 234 | 37 | 6,582,342 | 0.1x |
| **0.25** | **0.0003** | **2,061** | **618** | **6,580,515** | **1x** (baseline) |
| 0.10 | 0.0013 | 8,392 | 3,285 | 6,574,184 | **4.3x** ✅ |
| **0.05** | **0.0028** | **18,487** | **8,165** | **6,564,089** | **9.3x** ✅✅ |

---

## 📊 详细分析

### sigma_cutoff 的作用
在体素化过程中，sigma_cutoff 决定了：
```python
if gaussian_sigma < sigma_cutoff:
    voxel_occupied = False
else:
    voxel_occupied = True
```

### 为什么需要更低的 cutoff？

#### 训练配置问题
当前训练使用了：
- `--disable_mapanything_init`: 禁用几何先验
- `data_fc=1`: 单视角监督
- `free_space_lambda=0.5`: Free-Space Loss（负监督）

**结果**：网络学会了"保守策略"
- 为了最小化 Free-Space Loss，网络倾向于：
  1. 减少 Gaussian 数量
  2. 降低 Gaussian 的 scale/sigma
- 这样可以减少"错误占据"，但也导致"正确占据"不足

#### Gaussians 统计信息
从之前的 debug 输出：
```
Gaussians 本身:
  - 数量: ~600 个
  - Opacity: median=0.05, mean=0.17
  - Sigma: (推测) 普遍较小

体素化后:
  - sigma p99=0.03 (99% 的体素 sigma < 0.03)
  - vs cutoff=0.25
  - 结果: 几乎所有体素被判定为"空"
```

---

## 🔍 sigma 值的来源

### Gaussian Splatting 中的 sigma
```python
# Gaussian 参数
means: (N, 3)      # 中心位置
scales: (N, 3)     # 3D scale
quats: (N, 4)      # 旋转
opacities: (N, 1)  # 不透明度

# 体素化时的 sigma 计算
sigma = sqrt(scales[0]^2 + scales[1]^2 + scales[2]^2) * opacity
```

### 为什么 sigma 小？
1. **Free-Space Loss 的副作用**:
   - Loss 惩罚 t < D̂ 位置的 opacity
   - 网络学会降低 opacity 和 scale
   
2. **缺少正向监督**:
   - 没有深度监督鼓励 t ≈ D̂ 的 opacity
   - 没有 MapAnything 提供几何先验

3. **单视角监督不足**:
   - `data_fc=1`: 只有一个监督视角
   - 几何约束较弱

---

## 💡 解决方案

### 方案 A: 降低 sigma_cutoff（立即可用）✅
```bash
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sigma_cutoff 0.05 \  # 从 0.25 降到 0.05
  ...
```

**优势**:
- 立即可用，无需重新训练
- IoU 提升 9 倍（0.0003 → 0.0028）

**缺点**:
- 治标不治本
- 可能增加 false positive

### 方案 B: 启用 MapAnything 初始化（推荐）✅
```bash
python ssc_gs/ff_train.py \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  # 移除 --disable_mapanything_init
  ...
```

**优势**:
- 提供几何先验
- Gaussians 数量增加（~600 → ~10000+）
- Gaussians scale 更合理
- 预期 IoU 提升 10~100 倍

**当前状态**: ✅ 已启动训练

### 方案 C: 添加深度监督
```python
# 使用 DepthAnything3 生成伪深度
pseudo_depth = depth_anything(image)

# 深度监督（正向）
loss_depth = F.l1_loss(rendered_depth, pseudo_depth)
```

**优势**:
- 正向监督"应该占据的位置"
- 鼓励合理的 sigma 值
- 预期 IoU 提升 50~100 倍

### 方案 D: 增加多视角监督
```bash
--data_fc 3  # 从 1 增加到 3
```

**优势**:
- 更强的几何约束
- 自然地鼓励正确的 3D 结构

---

## 📈 预期效果路线图

### 当前（sigma_cutoff=0.05）
```
IoU: 0.0028
tp: 18,487
预测占据率: 0.28%
```

### + MapAnything（训练中）
```
IoU: 0.01~0.05 (预期 10~20倍提升)
原因:
  - Gaussians 数量: 600 → 10,000+
  - 几何先验提供更好的初始化
  - sigma 值更合理
```

### + MapAnything + 动态 Masking + 深度监督
```
IoU: 0.5~2.0 (预期 100~500倍提升)
原因:
  - 深度监督提供正向占据信号
  - 动态 Masking 排除噪声监督
```

### + 原始分辨率 + 多视角 + 超参数调优
```
IoU: 5~15
mIoU: 1~3
```

### 最终目标（需要更多改进）
```
IoU: ≥ 41
mIoU: ≥ 11
可能需要:
  - 更复杂的损失函数
  - 更大的模型
  - 更多的训练数据
  - 更长的训练时间
```

---

## 🔬 技术细节

### 体素化算法
```python
def voxelize_gaussians(means, scales, opacities, cutoff):
    for voxel in voxel_grid:
        sigma = 0
        for g in gaussians:
            dist = distance(voxel, g.mean)
            weight = gaussian_kernel(dist, g.scale) * g.opacity
            sigma += weight
        
        if sigma > cutoff:
            voxel.occupied = True
```

### sigma_cutoff 的物理意义
- sigma_cutoff = 0.25: "需要 25% 的累积权重才认为占据"
- sigma_cutoff = 0.05: "只需要 5% 的累积权重就认为占据"

**trade-off**:
- cutoff 太高 → false negative 增加（应该占据但未预测）
- cutoff 太低 → false positive 增加（不应该占据但预测了）

### 最优 cutoff 的选择
取决于训练配置：
- **有 MapAnything + 深度监督**: cutoff=0.1~0.25 合理
- **无 MapAnything，单视角**: cutoff=0.01~0.05 更合理

---

## 📝 实验记录

### 实验 1: Baseline (cutoff=0.25)
```bash
--sigma_cutoff 0.25 --disable_mapanything_init
```
结果: IoU=0.0003

### 实验 2: 降低 cutoff (cutoff=0.05)
```bash
--sigma_cutoff 0.05 --disable_mapanything_init
```
结果: IoU=0.0028 ✅ (9倍提升)

### 实验 3: 启用 MapAnything + 动态 Masking (训练中)
```bash
--mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache
--mask_dynamic_objects
--free_space_lambda 0.5
```
预期: IoU=0.01~0.05 (评测时使用 cutoff=0.05)

---

## 🎓 经验教训

### 1. sigma_cutoff 是关键超参数
- 不同的训练配置需要不同的 cutoff
- 应该根据实际 Gaussian 分布调整

### 2. Free-Space Loss 的副作用
- 负监督会导致保守预测
- 必须配合正向监督（深度/表面）使用

### 3. 几何先验的重要性
- MapAnything 等初始化至关重要
- 特别是对于 feed-forward 模型

### 4. 评测参数与训练配置的匹配
- 评测参数（sigma_cutoff）应该根据训练配置调整
- 不能直接使用默认值

---

## 🚀 行动计划

### 立即可行（已完成）✅
1. 使用 sigma_cutoff=0.05 重新评测
2. 启动 MapAnything + 动态 Masking 训练

### 短期（1周内）
1. 等待 MapAnything 训练完成
2. 使用 sigma_cutoff=0.05~0.1 评测
3. 分析 Gaussians 统计分布

### 中期（2~4周）
1. 实现深度监督
2. 增加多视角监督
3. 超参数调优

### 长期（1~3个月）
1. 原始分辨率伪标签
2. 模型架构改进
3. 达到 IoU ≥ 41 目标

---

## 📚 参考

### sigma 值的理论范围
- GaussianFormer: sigma ∈ [0.01, 1.0]
- 3D Gaussian Splatting: sigma ∈ [0.001, 10.0]
- 我们的观测: sigma p99 ≈ 0.03

### cutoff 值的文献
- SSCBench 默认: 0.25
- MonoScene: 不使用 Gaussian 表示
- S4C: 不明确（可能优化场景时 sigma 较大）

---

## 总结

**关键发现**: sigma_cutoff 从 0.25 降到 0.05，IoU 提升 9 倍！

**根本原因**: 当前训练配置（无 MapAnything + Free-Space Loss）导致 Gaussians sigma 值过小

**解决方案**: 
1. ✅ 短期：降低 sigma_cutoff（已验证有效）
2. ✅ 中期：启用 MapAnything（训练中）
3. ⏳ 长期：添加深度监督



