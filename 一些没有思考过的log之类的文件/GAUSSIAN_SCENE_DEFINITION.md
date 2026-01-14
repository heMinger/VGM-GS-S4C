# 场景高斯体（GaussianScene）定义位置

## 核心定义

### 主要文件
**`/home/lmh/VGM-GS-S4C/ssc_gs/models/gaussians.py`**

这是定义场景高斯体的核心文件，包含：

1. **`GaussianSceneTensors`** (dataclass)
   - 存储高斯体的所有参数（means, quats, scales_log, opacities_logit, rgb_logits, sem_logits, anchor_feat）
   - 用于初始化和状态保存

2. **`GaussianScene`** (nn.Module)
   - 可训练的高斯体场景模型
   - 继承自 `torch.nn.Module`
   - 包含所有高斯体参数作为 `nn.Parameter`

3. **`init_gaussians_from_points()`** (函数)
   - 从点云初始化高斯体
   - 输入：点云坐标 `points_world: (N,3)`
   - 输出：`GaussianSceneTensors`

4. **`sample_points_uniform()`** (函数)
   - 从点云图中均匀采样点

## 目录结构

```
ssc_gs/
├── models/
│   ├── __init__.py          # 包标记文件
│   ├── gaussians.py         # ⭐ 场景高斯体定义（核心）
│   ├── refiner.py           # 高斯体细化器
│   └── dinov2.py            # DINOv2 特征提取
```

## 使用位置

### 1. 训练脚本
- **`ssc_gs/train.py`**: 
  ```python
  from ssc_gs.models.gaussians import GaussianScene, GaussianSceneTensors, init_gaussians_from_points
  ```

### 2. Feed-forward 训练
- **`ssc_gs/ff_train.py`**: 使用 `GaussianScene` 进行前馈训练

### 3. 场景模型
- **`ssc_gs/ff/scene_model.py`**: 
  - `FeedForwardGaussianPredictor` 预测 `GaussianScene`
  - 输出高斯体在 WORLD 坐标系中

### 4. 初始化
- **`ssc_gs/initialize/mapanything_init.py`**: 
  - 使用 `sample_points_uniform` 从 MapAnything 点云采样

## 关键属性

### GaussianSceneTensors
```python
@dataclass
class GaussianSceneTensors:
    means: torch.Tensor          # (N,3) 高斯体中心位置（世界坐标）
    quats: torch.Tensor          # (N,4) 旋转四元数（wxyz）
    scales_log: torch.Tensor     # (N,3) 尺度（对数空间）
    opacities_logit: torch.Tensor # (N,) 不透明度（logit空间）
    rgb_logits: torch.Tensor     # (N,3) RGB颜色（logit空间）
    sem_logits: torch.Tensor     # (N,C) 语义类别（logit空间）
    anchor_feat: torch.Tensor    # (N,F) 锚点特征
```

### GaussianScene
```python
class GaussianScene(nn.Module):
    def __init__(self, init: GaussianSceneTensors):
        # 所有参数都注册为 nn.Parameter，可训练
        self.means = nn.Parameter(init.means)
        self.quats = nn.Parameter(init.quats)
        # ... 其他参数
```

## 坐标系

**重要**：高斯体的 `means` 存储在 **WORLD 坐标系**中（KITTI-360 全局坐标系）。

- 初始化时：从 `points_world`（世界坐标）创建
- 训练时：在 WORLD 坐标系中优化
- 渲染时：通过 `camtoworld` 变换投影到相机视图

## 总结

**场景高斯体的定义位置**：
- **核心定义**: `ssc_gs/models/gaussians.py`
- **主要类**: `GaussianScene` 和 `GaussianSceneTensors`
- **初始化函数**: `init_gaussians_from_points()`

这是整个项目中表示场景高斯体的唯一核心定义位置。


