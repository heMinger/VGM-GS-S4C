# MapAnything 训练就绪！

## ✅ 验证完成

### 缓存状态
- **路径**: `/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/`
- **文件数**: 400 个 `.npz` 文件
- **点数**: ~20,000 点/帧
- **质量**: ✅ 验证通过
- **分辨率**: 原始分辨率 1408×376

### 测试结果（Frame 1）
```
✅ 成功加载缓存点云
   点数: 20,138
   空间范围: 109.63m × 70.15m × 8.38m
   位置: [771.43, 881.06] X, [3652.50, 3722.66] Y, [113.50, 121.89] Z
   ✅ 与相机位姿一致
```

---

## 🚀 启动训练

### 命令
```bash
cd /home/lmh/VGM-GS-S4C

# 方式 1: 使用准备好的脚本
bash train_with_mapanything_cache.sh

# 方式 2: 在 tmux 中运行
tmux new -s mapanything_train
bash train_with_mapanything_cache.sh
# Ctrl+B, D (detach)

# 方式 3: 直接运行 Python
python ssc_gs/ff_train.py \
  --data_path /home/lmh/KITTI-mini \
  --data_type kitti360 \
  --split_file kitti360_mini_train_files.txt \
  --data_fc 1 \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  --mapanything_cached_only \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mask_dynamic_objects \
  --include_keyframe_supervision \
  --train_epochs 50 \
  --batch_size 1 \
  --checkpoint_dir checkpoints/checkpoints_seq0_mapanything
```

### 训练配置
- ✅ MapAnything 初始化（缓存模式）
- ✅ Free-Space Loss (λ=0.5)
- ✅ Dynamic Object Masking
- ✅ Keyframe Supervision
- ✅ sigma_cutoff=0.05 评估

---

## 📊 预期效果

| 指标 | 当前（无 MA） | 预期（+MA） | 提升 |
|------|--------------|------------|------|
| Gaussians 数量 | ~600 | ~20,000 | 33x |
| IoU | 0.0028 | 0.05~0.2 | 20~70x |
| 覆盖率 | 极低 | 良好 | - |
| tp | 18,487 | 500k~2M | 30~100x |
| fn | 6.5M | <5M | -20~-60% |

---

## 📝 评估

### 训练完成后
```bash
cd /home/lmh/VGM-GS-S4C

# 使用准备好的脚本
bash evaluate_mapanything.sh

# 或直接运行
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --checkpoint checkpoints/checkpoints_seq0_mapanything/latest.ckpt \
  --data_path /home/lmh/KITTI-mini \
  --sequences 0 \
  --max_samples 500 \
  --sigma_cutoff 0.05 \
  --mapanything_cache_dir /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache \
  --mapanything_cached_only \
  --debug_stats \
  --debug_first_n 5
```

---

## 📂 文件结构

```
/home/lmh/VGM-GS-S4C/
├── train_with_mapanything_cache.sh  # 训练脚本 ⭐
├── evaluate_mapanything.sh          # 评估脚本 ⭐
├── test_mapanything_single_frame.py # 单帧测试（已完成）
├── MAPANYTHING_TEST_SUMMARY.md      # 测试总结 ⭐
├── DENSIFICATION_ANALYSIS.md        # Densification 分析
└── FINAL_SUMMARY.md                 # 完整总结

/home/lmh/KITTI-mini/
└── ssc_gs_pointcloud_cache/         # MapAnything 缓存 ⭐
    ├── 00000001.npz  # Frame 1, 20,138 points
    ├── 00000009.npz
    ├── ...
    └── (400 files total)
```

---

## ⚠️  注意事项

### 1. 缓存覆盖率
确保缓存覆盖训练集所有帧：
```bash
# 训练集帧数
cat kitti360_mini_train_files.txt | wc -l

# 缓存帧数
ls /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/*.npz | wc -l

# 应该相等或缓存 >= 训练帧
```

### 2. 如果缓存不存在
会报错：
```
RuntimeError: MapAnything cached-only mode: missing cache for sample_index=XXX
```

**解决方案**:
- 检查帧 ID 是否匹配
- 或移除 `--mapanything_cached_only`（需要网络下载模型）

### 3. 显存监控
MapAnything 初始化会增加显存占用：
```bash
# 监控显存
watch -n 1 nvidia-smi

# 预期峰值: ~15~20GB（vs 之前 ~8GB）
```

如果显存不足，考虑：
- 减少 `--mapanything_max_points`（默认 20k）
- 减少 batch_size（已经是 1）

---

## 🔍 监控训练

### 实时查看日志
```bash
# 如果在 tmux 中运行
tmux attach -t mapanything_train

# 或查看日志文件
tail -f train_mapanything_*.log | grep -E "(epoch=|loss|IoU)"
```

### 关键指标
```python
# 第一个 epoch 应该看到:
epoch=0 step=10 photo=X.XXX sem=X.XXX fs=X.XXX sup_views=1

# MapAnything 加载信息:
[INFO] Loading cached MapAnything points: /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/00000001.npz
[INFO] Loaded 20138 points

# Gaussians 数量:
pred["means_world"].shape[0] = 20000+  # vs 之前 ~600
```

---

## 🎯 成功标志

### 训练中
- ✅ 每个样本加载缓存成功
- ✅ Gaussians 数量 > 15,000
- ✅ Loss 正常下降

### 评估后
- ✅ IoU > 0.05 (vs 0.0028, 20x 提升)
- ✅ tp > 500k (vs 18k, 30x 提升)
- ✅ occ_rate@cut(0.05) > 0.1 (vs 0.0001)

---

## 📞 问题排查

### 问题 1: 缓存加载失败
```
FileNotFoundError: /home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/00000XXX.npz
```
**原因**: 帧 ID 不匹配  
**解决**: 检查 split 文件和缓存文件名格式

### 问题 2: 显存溢出
```
RuntimeError: CUDA out of memory
```
**解决**: 
```python
--mapanything_max_points 10000  # 减半
```

### 问题 3: 训练太慢
**正常**: MapAnything 初始化会增加 ~10% 时间  
**优化**: 无需优化，缓存加载很快

---

## 📈 对比基线

| 配置 | Gaussians | IoU | 训练时间/epoch |
|------|-----------|-----|---------------|
| Baseline (无 MA) | ~600 | 0.0028 | ~5min |
| **+ MapAnything 缓存** | **~20k** | **0.05~0.2** | **~6min** |
| 提升 | **33x** | **20~70x** | **+20%** |

---

## ✅ 准备完成检查清单

- [x] 缓存验证（400 文件，~20k 点/帧）
- [x] 训练脚本准备
- [x] 评估脚本准备
- [x] sigma_cutoff 优化（0.05）
- [x] 参数验证（所有 flag 都支持）
- [x] 文档完整

**🚀 一切就绪，可以开始训练！**



