# 快速总结

## 当前状态（2026-01-08）

### 最佳结果
```
IoU: 0.0028 (vs 目标 41)
配置: Free-Space Loss λ=0.5 + sigma_cutoff=0.05
数据: seq=0 训练 → seq=0 评测
```

---

## 🎯 三大核心问题

### 1. Gaussians 数量太少 ⭐⭐⭐
```
当前: ~600 个
需要: ~10,000+ 个
影响: 覆盖不足 → 大量漏检 (fn >> tp)
```

**解决方案**: 启用 MapAnything 初始化
- 缓存已就绪: 400 个点云文件
- 预期: IoU 0.0028 → 0.05~0.2 (20~70倍!)

### 2. sigma_cutoff 设置不当 ⭐⭐
```
默认: 0.25 → IoU: 0.0003
优化: 0.05 → IoU: 0.0028 (9倍提升!)
```

**已解决**: 使用 sigma_cutoff=0.05 评测

### 3. Free-Space Loss 是负监督 ⭐
```
效果: 训练 loss 下降，但 IoU 仍低
原因: 只告诉"哪里不该有"，没告诉"哪里该有"
```

**解决方案**: 
- 短期: MapAnything（几何先验）
- 中期: 深度监督（正向监督）

---

## 📊 效果预期

| 优化措施 | IoU | 提升倍数 |
|---------|-----|---------|
| Baseline | 0.0006 | 1x |
| + Free-Space (σ=0.25) | 0.0003 | 0.5x ❌ |
| + Free-Space (σ=0.05) | 0.0028 | 4.7x ✅ |
| **+ MapAnything** | **0.05~0.2** | **20~70x** ⭐ |
| + 深度监督 | 0.5~2.0 | 200~1000x |
| + 多视角 + 调优 | 5~15 | 2000~6000x |
| **目标** | **≥ 41** | **~20000x** |

---

## 🚀 行动计划

### 立即（今天）
1. ✅ sigma_cutoff 优化（已完成）
2. ⏳ 修复 MapAnything 加载

### 本周
3. 添加深度监督（DepthAnything3）
4. 增加多视角（data_fc=3）

### 本月
5. 原始分辨率伪标签
6. 学习式 Densification

---

## 📄 关键文档

1. **DENSIFICATION_ANALYSIS.md** - Gaussians 数量不足 + Feed-Forward Densification 方案
2. **SIGMA_CUTOFF_ANALYSIS.md** - sigma 参数优化
3. **EVALUATION_ANALYSIS.md** - Free-Space Loss 局限性
4. **README_CURRENT_STATUS.md** - 完整状态

---

## 💡 核心洞察

1. **Gaussians 数量是瓶颈**: 600 个点无法覆盖完整场景
2. **sigma_cutoff 必须匹配训练**: 不同配置 → 不同最优值
3. **负监督不够**: Free-Space Loss 需要配合正向监督
4. **Feed-Forward 可以 Densification**: 通过学习式方法，而非梯度式



