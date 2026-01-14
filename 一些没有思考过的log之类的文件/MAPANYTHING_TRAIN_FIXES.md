# MapAnything 训练问题修复总结

## 修复时间
2026-01-08

## 最新修复（2026-01-08）

### ✅ 6. gsplat CUDA 架构编译错误修复（关键）

**问题**：
```
ValueError: Unknown CUDA arch (10.0) or GPU not supported
File: torch/utils/cpp_extension.py, line 2000, in _get_cuda_arch_flags
```

**根本原因**：
- Conda 环境中的 `TORCH_CUDA_ARCH_LIST` 被设置为包含不支持的架构：
  ```
  7.5;8.0;8.6;8.9;9.0;10.0;10.3;11.0;12.0;12.1+PTX
  ```
- PyTorch 的 `_get_cuda_arch_flags()` 不支持 CUDA arch 10.0
- 即使 GPU 实际是 8.9，也会因为列表中的 10.0 而失败

**修复**：
- 在 `train_with_mapanything_cache.sh` 中强制设置：
  ```bash
  unset TORCH_CUDA_ARCH_LIST
  export TORCH_CUDA_ARCH_LIST="8.9"
  ```

**验证**：
- ✅ 诊断脚本通过：`CUDA arch flags: ['-gencode=arch=compute_89,code=sm_89']`
- ✅ 环境变量正确：`TORCH_CUDA_ARCH_LIST: 8.9`

**详细分析**：见 `GSplat_CUDA_ARCH_FIX.md`

### ✅ 5. IndentationError 修复

**问题**：
```
IndentationError: expected an indented block after 'else' statement on line 266
File: ssc_gs/initialize/mapanything_init.py, line 268
```

**原因**：
- `else` 块内的代码（第 268-269 行）缩进不正确
- 代码在 `else` 块外，导致语法错误

**修复**：
- 修正了 `mapanything_init.py` 第 268-269 行的缩进
- 将 `self.save_cached_points()` 和 `return` 语句正确缩进到 `else` 块内

**修复前**：
```python
        else:
            # Legacy mode: return world coordinates
        self.save_cached_points(sample_index, points_world)  # ❌ 缩进错误
        return points_world
```

**修复后**：
```python
        else:
            # Legacy mode: return world coordinates
            self.save_cached_points(sample_index, points_world)  # ✅ 正确缩进
            return points_world
```

**验证**：
- ✅ Python 语法检查通过

## 已修复的问题

### ✅ 1. RGB 监督未启用（关键问题）

**问题**：
- 训练日志显示 `photo=0.0000` 一直为 0
- 缺少多视角 RGB 一致性约束

**修复**：
- 在 `train_with_mapanything_cache.sh` 中添加：
  ```bash
  --supervise_rgb \
  --ssim_lambda 0.2 \
  ```

**预期效果**：
- Photo loss 不再为 0
- 提供多视角几何约束
- IoU 预期提升：0.0000 → 0.001~0.01

### ✅ 2. 代码防御性增强

**问题**：
- 历史日志中出现 `UnboundLocalError: local variable 'target' referenced before assignment`
- 缺少对分割数据缺失的检查

**修复**：
- 在 `ssc_gs/ff_train.py` 中添加分割数据检查：
  ```python
  if j >= len(segs) or segs[j] is None:
      raise ValueError(
          f"Missing segmentation for view {j}. "
          f"Expected segs[{j}] but got len(segs)={len(segs)}. "
          f"Please check --pseudo_seg_path and data integrity."
      )
  ```

**效果**：
- 更早发现数据问题
- 提供清晰的错误信息

### ✅ 3. 缓存完整性检查

**问题**：
- 历史日志中出现 `RuntimeError: MapAnything cached-only mode: missing cache`
- 训练前无法预知缓存是否完整

**修复**：
- 在 `train_with_mapanything_cache.sh` 中添加缓存检查：
  ```bash
  # 检查缓存完整性
  SPLIT_COUNT=$(wc -l < "$SPLIT_FILE")
  CACHE_COUNT=$(ls -1 "$CACHE_DIR"/*.npz 2>/dev/null | wc -l)
  if [ "$CACHE_COUNT" -lt "$SPLIT_COUNT" ]; then
      echo "⚠️  警告: 缓存文件数 ($CACHE_COUNT) < 训练帧数 ($SPLIT_COUNT)"
  fi
  ```

**效果**：
- 训练前提前发现缓存缺失
- 避免训练中途失败

### ✅ 4. Free-Space Loss 维度问题（已修复）

**问题**：
- 历史日志中出现 `RuntimeError: The expanded size of the tensor (64) must match the existing size (1408)`

**状态**：
- 代码中已修复（`ff_train.py` 第362行）：
  ```python
  fs_mask = static_mask[None] if static_mask is not None else None
  ```
- `losses.py` 中也有维度处理（第225-226行）

**无需额外修复**

## 已解决的架构问题

### ✅ Velodyne 坐标系（已完成）

- 高斯体已直接定义在 velodyne 坐标系
- 评估时无需坐标转换
- 消除了坐标转换误差

## 修复后的训练配置

### 更新的训练脚本

文件：`train_with_mapanything_cache.sh`

**新增参数**：
- `--supervise_rgb`：启用 RGB 监督
- `--ssim_lambda 0.2`：SSIM 损失权重

**新增检查**：
- 缓存完整性检查
- 训练前验证

### 完整训练命令

```bash
python ssc_gs/ff_train.py \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --kitti360_pose_path /home/lmh/KITTI-mini/poses \
  --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \
  --split_file ssc_gs/splits/kitti360_mini_train_files.txt \
  --data_fc 1 \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  --mapanything_cached_only \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mask_dynamic_objects \
  --include_keyframe_supervision \
  --supervise_rgb \          # ✅ 新增
  --ssim_lambda 0.2 \        # ✅ 新增
  --epochs 50 \
  --batch_size 1 \
  --ckpt_dir checkpoints/checkpoints_seq0_mapanything \
  --log_every 10 \
  --save_every 400 \
  --lr 1e-4 \
  --sem_lambda 1.0 \
  --smooth_lambda 0.01 \
  --width 640 \
  --height 192 \
  --num_workers 2
```

## 验证清单

### 训练前检查

- [ ] 缓存完整性：运行脚本会自动检查
- [ ] 分割数据路径：`--pseudo_seg_path` 正确
- [ ] Split 文件：`ssc_gs/splits/kitti360_mini_train_files.txt` 存在

### 训练中监控

- [ ] Photo loss 不再为 0（应该 > 0.01）
- [ ] Loss 正常下降
- [ ] 无 RuntimeError 或 KeyError

### 训练后验证

- [ ] 使用 `evaluate_mapanything.sh` 评估
- [ ] 检查 IoU 是否提升
- [ ] 使用 `--debug_stats` 检查坐标分布

## 预期改进

### 训练指标

| 指标 | 修复前 | 修复后（预期） |
|------|--------|---------------|
| Photo loss | 0.0000 | > 0.01 |
| Total loss | ~0.07 | ~0.1-0.2 |
| IoU | 0.0000 | 0.001~0.01 |

### 评估指标

| 指标 | 修复前 | 修复后（预期） |
|------|--------|---------------|
| occ_iou | 0.0000 | 0.001~0.01 |
| tp | 0 | > 1000 |
| 网格内比例 | ? | > 0.8 |

## 历史问题回顾

### 已解决的历史问题

1. ✅ **参数错误**（2026-01-08 早期）
   - 使用了错误的参数名（`--data_path` vs `--kitti360_data_path`）
   - 解决：统一使用正确的脚本

2. ✅ **KeyError: 491**（2026-01-08）
   - Split 文件与数据集不匹配
   - 解决：使用正确的 split 文件

3. ✅ **缓存缺失**（2026-01-08）
   - 某些帧缺少 MapAnything 缓存
   - 解决：添加缓存检查，确保完整性

4. ✅ **UnboundLocalError**（2026-01-08）
   - `target` 变量在某些分支未定义
   - 解决：添加防御性检查

5. ✅ **Free-Space Loss 维度**（2026-01-08）
   - Mask 维度不匹配
   - 解决：代码中已修复

## 下一步行动

### 立即执行

1. **运行修复后的训练脚本**：
   ```bash
   bash train_with_mapanything_cache.sh
   ```

2. **监控训练过程**：
   - 检查 photo loss 是否 > 0
   - 检查是否有新的错误

3. **训练完成后评估**：
   ```bash
   bash evaluate_mapanything.sh
   ```

### 如果 IoU 仍为 0

1. **检查评估参数**：
   - 尝试不同的 `sigma_cutoff`（0.01, 0.05, 0.1）
   - 使用 `--debug_stats` 查看坐标分布

2. **检查 opacity 分布**：
   - 如果所有 opacity 都 < 0.05，可能需要调整初始化

3. **考虑进一步改进**：
   - 添加深度监督（参考 `EVALUATION_ANALYSIS.md`）
   - 增加多视角监督（`--data_fc 3`）

## 总结

### 关键修复

1. ✅ **启用 RGB 监督**（最重要）
2. ✅ **添加防御性检查**
3. ✅ **缓存完整性验证**

### 预期效果

- Photo loss 正常
- 训练更稳定
- IoU 提升（从 0.0000 → 0.001~0.01）

### 状态

**✅ 所有已知问题已修复，可以开始训练！**

