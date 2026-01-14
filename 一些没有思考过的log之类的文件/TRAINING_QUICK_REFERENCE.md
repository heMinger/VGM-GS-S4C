# VGM-GS-S4C 训练快速参考

## 训练流程概览

```
ff_train.py (main)
  ├── 数据集加载 (Kitti360Dataset)
  ├── 模型初始化 (FFSceneModel)
  ├── 体素网格配置 (VoxelGridSpec: 0.4m, 128×128×32)
  └── 训练循环 (_run_one_batch)
      ├── 模型前向传播 (FFSceneModel.forward)
      │   ├── Phase 1: Self-encoding (DINO token → Gaussians)
      │   ├── Phase 2: Cross-attention (ICA, 多视角融合)
      │   ├── Phase 3: Voxel interaction (体素化 → 3D CNN → 反体素化)
      │   └── Phase 4: Refinement (预测残差)
      ├── 多视角渲染与监督
      └── 反向传播与优化
```

## 高斯体数量

- **Self-encoding 路径**：`H × W`（DINO 特征图分辨率，通常 20,000-50,000）
- **MapAnything 路径**：由 `--mapanything_max_points` 控制（默认 20,000）

## 体素化实现位置

### 核心函数
- **文件**: `ssc_gs/ff/gaussian_to_voxel.py`
  - `splat_gaussians_to_voxels_gaussian_kernel` (122-242行) - 评估用
  - `splat_features_to_voxels_gaussian_kernel` (245-352行) - 训练用

### 调用位置
- **训练**: `ssc_gs/ff/scene_model.py` (599-661行)
- **评估**: `ssc_gs/scripts/evaluate_ff_sscbench.py`

## 体素化统计（测试结果）

### 配置
- 体素网格：128×128×32 = 524,288 个体素
- 体素大小：0.4m

### 20,000 个高斯体
- **覆盖率**: 99.82% (523,362/524,288)
- **占用率**: 4.51% (23,665/524,288, sigma > 0.5)
- **每个高斯体平均覆盖**: ~295 个体素

### 50,000 个高斯体
- **覆盖率**: 100.00% (524,287/524,288)
- **占用率**: 31.30% (164,101/524,288, sigma > 0.5)
- **每个高斯体平均覆盖**: ~295 个体素

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--voxel_max_radius` | 3 | 体素化最大邻域半径 |
| `--data_fc` | 3 | 多视角帧数 |
| `--voxel_reg_weight` | 0.0 | 体素正则化权重 |
| `--mapanything_max_points` | 20,000 | MapAnything 最大点数 |

## 快速测试

```bash
# 运行体素化统计测试
python test_voxelization_stats.py --num_gaussians 20000
```

## 相关文件

- **训练脚本**: `ssc_gs/ff_train.py`
- **模型定义**: `ssc_gs/ff/scene_model.py`
- **体素化实现**: `ssc_gs/ff/gaussian_to_voxel.py`
- **详细分析**: `TRAINING_ANALYSIS.md`
- **测试脚本**: `test_voxelization_stats.py`

