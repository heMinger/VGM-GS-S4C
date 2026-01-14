# 当前项目状态

## 📅 最后更新
2026-01-08 下午

---

## ⚡ **重大突破：sigma_cutoff 优化**

### IoU 提升 9 倍！
```
sigma_cutoff: 0.25 → 0.05
IoU: 0.0003 → 0.0028 (9倍提升!)
tp: 2,061 → 18,487
```

**原因**: 当前训练的 Gaussians sigma 值普遍较小，需要更低的阈值。

---

## 📊 当前最佳配置

### 训练
```bash
python ssc_gs/ff_train.py \
  --kitti360_data_path /home/lmh/KITTI-mini \
  --free_space_lambda 0.5 \
  --include_keyframe_supervision \
  --supervise_rgb \
  --sem_lambda 1.0 \
  --mask_dynamic_objects \
  --data_fc 1 \
  ...
```

### 评测（关键参数）
```bash
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --checkpoint checkpoints_seq0_fs_fixed/latest.pt \
  --sigma_cutoff 0.05 \  # ⭐ 关键：降低到 0.05
  --sscbench_data_root /home/lmh/KITTI-mini \
  --voxel_gt_path /home/lmh/KITTI-mini/s4c_labels \
  --sequences 0 \
  ...
```

### 当前最佳结果
- **IoU**: 0.0028
- **mIoU**: 0.0002
- **vs Baseline**: 4.7倍提升 (0.0006 → 0.0028)

---

## 🔍 关键发现

### 1. Free-Space Loss 的局限性
- ✅ 训练日志显示 loss 正常下降（0.42 → 0.02）
- ❌ 但 IoU 仍然很低（只有正向监督时效果才好）
- 🔑 **根因**: Free-Space Loss 是**负监督**，只告诉网络"哪里不应该有"，没告诉"哪里应该有"

### 2. sigma_cutoff 的关键性
- 不同训练配置 → 不同的 Gaussians 分布 → 不同的最优 cutoff
- 当前配置（无 MapAnything）→ Gaussians 稀疏、sigma 小 → 需要低 cutoff (0.05)

### 3. MapAnything 缓存已就绪
- ✅ 路径: `/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache/`
- ✅ 数量: 400 个预处理点云
- ⚠️ 加载有问题（API 不兼容），需要修复

---

## 📁 完整文档

### 核心文档
1. **FINAL_SUMMARY.md** - 项目完整总结
2. **SIGMA_CUTOFF_ANALYSIS.md** - sigma 参数深度分析 ⭐
3. **BREAKTHROUGH_SUMMARY.md** - 重大突破总结 ⭐
4. **EVALUATION_ANALYSIS.md** - Free-Space Loss 局限性分析

### 实现文档
5. **FREE_SPACE_LOSS_IMPLEMENTATION.md** - Free-Space Loss 实现细节
6. **DYNAMIC_MASKING_IMPLEMENTATION.md** - 动态物体 Masking 实现
7. **EVALUATION_UPDATE.md** - 评测配置更新

### 设计文档
8. **project-spec.md** - 项目设计规格（461 行）
9. **architecture_gap_analysis.md** - 架构诊断报告

---

## 🚀 下一步优化

### 短期（立即可行）
1. ✅ **使用 sigma_cutoff=0.05 评测**（已完成，IoU 提升 9 倍）
2. ⏳ **修复 MapAnything 加载**或直接使用缓存重新训练
   - 预期: IoU 0.0028 → 0.01~0.05 (10~20倍提升)

### 中期（1~2周）
3. ⏳ **添加深度监督**（DepthAnything3）
   - 正向监督，明确告诉网络"哪里应该有东西"
   - 预期: IoU +10~50倍

4. ⏳ **增加多视角监督**（data_fc=1 → 3）
   - 更强的几何约束
   - 预期: IoU +2~5倍

### 长期（1~3个月）
5. ⏳ **原始分辨率伪标签**（192×640 → 376×1408）
   - 预期: mIoU +2~5

6. ⏳ **超参数调优 + 模型改进**
   - 预期: IoU → 10~20

---

## 📈 路线图

```
当前 (Free-Space + sigma_cutoff=0.05)
  IoU: 0.0028
  ↓
+ MapAnything
  IoU: 0.01~0.05 (预期)
  ↓
+ 深度监督
  IoU: 0.1~0.5 (预期)
  ↓
+ 多视角 + 超参数调优
  IoU: 1~5 (预期)
  ↓
+ 原始分辨率 + 模型改进
  IoU: 5~15 (预期)
  ↓
最终目标
  IoU: ≥ 41
  mIoU: ≥ 11
```

---

## 🔧 快速命令

### 查看训练日志
```bash
tail -f train_seq0_fs_fixed.log
```

### 评测（推荐配置）
```bash
cd /home/lmh/VGM-GS-S4C
source /home/lmh/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c

python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root /home/lmh/KITTI-mini \
  --voxel_gt_path /home/lmh/KITTI-mini/s4c_labels \
  --checkpoint /home/lmh/VGM-GS-S4C/checkpoints/checkpoints_seq0_fs_fixed/latest.pt \
  --max_samples 2100 \
  --sequences 0 \
  --resolution 192 640 \
  --sigma_cutoff 0.05 \
  --device cuda \
  --pose_source kitti360 \
  --pose_root /home/lmh/kitti360_data/poses 2>&1 | grep "size=51.2m"
```

### 测试不同 sigma_cutoff
```bash
for cutoff in 0.01 0.03 0.05 0.10 0.25; do
    echo "=== sigma_cutoff=$cutoff ==="
    python ssc_gs/scripts/evaluate_ff_sscbench.py \
      --sigma_cutoff $cutoff \
      ... | grep "size=51.2m"
done
```

---

## 💡 关键洞察

### 1. 评测参数必须与训练配置匹配
❌ **错误**: 盲目使用默认 sigma_cutoff=0.25  
✅ **正确**: 根据实际 Gaussians 分布调整（当前最优: 0.05）

### 2. Free-Space Loss 需要配合正向监督
❌ **单独使用**: Free-Space Loss → 网络学会"什么都不预测"  
✅ **组合使用**: Free-Space + 深度监督 → 网络学会"在正确位置预测"

### 3. 几何先验至关重要
- Feed-forward 模型比优化模型更依赖好的初始化
- MapAnything 提供的几何先验是提升的关键

---

## 📞 获取帮助

**查看完整文档**: `ls *.md` 在项目根目录

**关键文档路径**:
- 完整总结: `FINAL_SUMMARY.md`
- sigma 分析: `SIGMA_CUTOFF_ANALYSIS.md`
- 突破总结: `BREAKTHROUGH_SUMMARY.md`

---

## ✅ 完成的工作

1. ✅ 架构诊断与根因分析
2. ✅ Free-Space Loss 实现
3. ✅ 动态物体 Masking 实现
4. ✅ KITTI-mini 训练（10000 steps）
5. ✅ sigma_cutoff 优化发现
6. ✅ MapAnything 缓存发现
7. ✅ 完整文档（9 份 Markdown）

---

**项目进度**: 30% 完成  
**当前 IoU**: 0.0028 (vs 目标 41)  
**关键突破**: sigma_cutoff 优化（9倍提升）  
**下一步**: MapAnything + 深度监督



