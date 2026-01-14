# 高斯体坐标系说明

## 结论

**项目中的高斯体定义在 WORLD 坐标系（KITTI-360 全局世界坐标系）中。**

## 证据

### 1. 代码注释明确说明

**`ssc_gs/ff/scene_model.py`**:
```python
# 第 197 行
"""
Output Gaussians are in WORLD coordinates (so rendering can use per-view camtoworld).
"""

# 第 484 行
def predict(
    ...
) -> Dict[str, torch.Tensor]:
    """Predict a scene Gaussian set in WORLD coordinates.
    
    During training, you should pass multiple views and set supervise_indices.
    During evaluation/inference, you can pass a single image (len==1).
    """
```

**`ssc_gs/ff/scene_model.py`**:
```python
# 第 512 行
if init_points_world is None:
    # ... 从相机坐标转换到世界坐标
    means_world = (c2w0 @ torch.cat([means_cam, ones], dim=1).t()).t()[:, :3]
else:
    # External init: points are already in WORLD coords.
    means_world = init_points_world.to(device=img0.device, dtype=img0.dtype)
```

### 2. 初始化函数参数

**`ssc_gs/models/gaussians.py`**:
```python
def init_gaussians_from_points(
    points_world: torch.Tensor,  # (N,3) - 明确标注为 world 坐标
    ...
) -> GaussianSceneTensors:
    """Create an initial Gaussian set from a point cloud.
    
    Args:
        points_world: (N,3) float.  # 世界坐标系的点
    """
    means = points_world.to(device=device, dtype=torch.float32)
    # ...
```

### 3. MapAnything 初始化

**`ssc_gs/initialize/mapanything_init.py`**:
```python
def infer_points_from_window(
    ...
) -> torch.Tensor:
    """Run MapAnything inference and return a merged point set in world frame.
    
    Returns:
        points_world: (N,3)  # 返回世界坐标系的点
    """
    # 通过 camtoworld 变换转换到世界坐标系
    pts_world_hw4 = pts_cam_h @ c2w.t()
    pts_world_hw3 = pts_world_hw4[..., :3]
    # ...
    return points_world  # 返回世界坐标
```

### 4. 评估脚本中的说明

**`ssc_gs/scripts/evaluate_ff_sscbench.py`**:
```python
# 第 540 行注释
# Most of the stack assumes Gaussians are in WORLD coords, so we use world->velo from poses.
```

## 坐标系转换流程

### 1. 初始化阶段

**从 MapAnything 点云初始化**：
```
MapAnything pts3d_cam (相机坐标)
    ↓ 通过 camtoworld 变换
points_world (KITTI-360 全局世界坐标)
    ↓ 直接赋值给 means
GaussianScene.means (世界坐标)
```

**从自编码初始化**：
```
Self-encoding means_cam (相机坐标)
    ↓ 通过 camtoworld 变换
means_world (世界坐标)
    ↓ 赋值给 means
GaussianScene.means (世界坐标)
```

### 2. 训练阶段

- 高斯体的 `means` 参数在 **WORLD 坐标系**中优化
- 渲染时通过 `worldtocam` 变换投影到各个相机视图

### 3. 渲染阶段

```python
# 从世界坐标转换到相机坐标
worldtocam = torch.linalg.inv(camtoworld)
means_cam = (worldtocam @ torch.cat([means_world, ones], dim=1).t()).t()[:, :3]
```

## 坐标值范围

### WORLD 坐标系（KITTI-360 全局）
- **X**: 700-1300 米（左右）
- **Y**: 3600-4000 米（前后）
- **Z**: 110-120 米（上下）

这些值很大是因为 KITTI-360 使用全局世界坐标系，原点不在场景中心。

### 为什么坐标值大是正常的

1. **KITTI-360 全局坐标系**：原点在数据集定义的全局参考点
2. **多帧融合**：需要统一的全局坐标系来融合多帧数据
3. **场景重建**：全局坐标系适合长序列的场景重建

## 总结

✅ **高斯体定义在 WORLD 坐标系（KITTI-360 全局世界坐标系）中**

- `GaussianScene.means` 存储的是世界坐标
- 初始化时从 `points_world` 直接赋值
- 训练时在世界坐标系中优化
- 渲染时通过 `worldtocam` 变换到相机视图

这是整个项目的核心设计，确保多视角渲染和场景重建的一致性。


