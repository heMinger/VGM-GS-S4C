# 高斯体坐标系迁移：WORLD → VELODYNE

## 修改概述

将高斯体的原生坐标系从 WORLD（KITTI-360 全局坐标，坐标值 700-4000 米）迁移到 VELODYNE（局部坐标，坐标值 0-50 米）。

## 修改的文件

### 1. `ssc_gs/initialize/mapanything_init.py`

**修改内容**：
- `infer_points_from_window()`: 添加 `world_to_velo` 参数，返回 velodyne 坐标点云
- `load_cached_points()`: 支持加载新格式 (`points_velo`) 和遗留格式 (`points_world`)
- `save_cached_points()`: 保存为 `points_velo` 键

**新的缓存格式**：
```python
# 新格式
np.savez_compressed(path, points_velo=points_velo)

# 遗留格式（自动转换）
np.savez_compressed(path, points_world=points_world)
```

### 2. `ssc_gs/ff/scene_model.py`

**修改内容**：
- `forward()`: 
  - 新参数 `init_points_velo` 替代 `init_points_world`
  - 新参数 `velo_to_world` 用于渲染时的坐标转换
- 输出字典新增 `means_velo`（velodyne 坐标）
- 保留 `means_world`（world 坐标，用于渲染）

**返回值**：
```python
return {
    "means_velo": means_velo,      # Velodyne 坐标（用于评估）
    "means_world": means_world,    # World 坐标（用于渲染）
    "quats": quats,
    "scales": scales,
    # ...
}
```

### 3. `ssc_gs/ff_train.py`

**修改内容**：
- 计算 `velo_to_world` 和 `world_to_velo` 变换矩阵
- 传递 `world_to_velo` 给 MapAnything 初始化器
- 传递 `velo_to_world` 给场景模型

**坐标变换计算**：
```python
# 从 keyframe pose 计算变换矩阵
pose_to_world = camtoworld @ inv(T_cam_to_pose)
velo_to_world = pose_to_world @ T_velo_to_pose
world_to_velo = inv(velo_to_world)
```

### 4. `ssc_gs/scripts/evaluate_ff_sscbench.py`

**修改内容**：
- 使用 `init_points_velo` 和 `velo_to_world`
- 简化评估逻辑：直接使用 `means_velo`，无需坐标转换检测
- 移除 `use_cam_frame` 启发式检测（不再需要）

## 坐标变换流程

### 训练/推理流程

```
MapAnything 输出 (camera frame)
    ↓ camtoworld
World 坐标
    ↓ world_to_velo
Velodyne 坐标 (保存到缓存)
    ↓ init_points_velo → scene_model
    ↓ velo_to_world (内部转换用于渲染)
World 坐标 (用于 camera projection)
    ↓ worldtocam
Camera 坐标 (用于渲染)
```

### 评估流程

```
scene_model 输出
    ↓ means_velo (直接使用)
Velodyne 坐标 → 体素化 → IoU 计算
```

## 遗留缓存兼容性

现有的缓存文件（包含 `points_world` 键）会自动转换：

```python
# load_cached_points() 自动处理：
if "points_velo" in data:
    return points_velo  # 新格式
elif "points_world" in data:
    if world_to_velo is not None:
        return transform(points_world, world_to_velo)  # 自动转换
    else:
        return points_world  # 警告并返回原始数据
```

**建议**：重新生成缓存文件以获得最佳性能：
```bash
# 删除旧缓存
rm -rf /path/to/mapanything_cache/*.npz

# 使用 --mapanything_force_recompute 重新生成
python -m ssc_gs.ff_train --mapanything_force_recompute ...
```

## 预期效果

1. **直接网格对齐**：高斯体直接在评估网格坐标系中，无需转换
2. **数值稳定**：坐标范围小（0-50 米），float32 精度足够
3. **简化评估**：无需坐标转换检测和启发式选择
4. **提升 IoU**：更精确的网格对齐，减少转换误差

## 测试验证

```bash
# 测试导入
conda run -n vgm-gs-s4c python -c "
from ssc_gs.initialize.mapanything_init import MapAnythingInitConfig, MapAnythingInitializer
from ssc_gs.ff.scene_model import FFSceneConfig, FFSceneModel
print('Import successful!')
"

# 测试训练
conda run -n vgm-gs-s4c python -m ssc_gs.ff_train \
    --steps 10 \
    --mapanything_force_recompute \
    ...
```

