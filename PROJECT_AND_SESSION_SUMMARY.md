# VGM-GS-S4C 项目状态与会话总结（自动生成）

生成时间：2026-01-13  
作者：本次 Cursor 会话整理

---

## 1. 项目概述（设计思路，来自 `Arch2.txt`）

目标：实现 **自监督的语义场景补全（Semantic Scene Completion, SSC）/占用预测**，从场景的部分 2D 观测（单/多视角图像）恢复 3D 几何占用与语义分布。

融合三条路线：
- **S4C**：通过渲染回多视角图像与语义分割图，使用 RGB 与伪语义标签进行自监督训练。
- **GaussianFormer**：用 3D Gaussians 表示场景，并通过 self-encoding（Gaussian↔Voxel）+ image-cross attention + refinement 迭代优化高斯属性。
- **MapAnything**：从图像推理点云，为 Gaussians 提供更可靠的几何初始化，缓解纯 2D 监督导致的深度/几何歧义与冷启动问题。

本项目主路线：**MapAnything 初始化 Gaussians → FFSceneModel 多阶段 refinement → GSplat 渲染 → S4C 风格多视角监督（RGB/语义/free-space 等）**。

---

## 2. 本次会话 Debug 总结（为什么 IoU 极低 & 如何改进）

### 2.1 最早的现象
- 训练 30/100 epochs 后评估 occ IoU 约为 \(10^{-3}\) 量级。
- 即使降低 `sigma_cutoff`（比如 0.05/0.01）也无法明显提升。

### 2.2 核心定位方法
在 `ssc_gs/scripts/evaluate_ff_sscbench.py` 中通过 debug 输出（或临时插桩）重点观察：
- **Gaussian Count**（几百 vs 几万）
- **inside_grid**（高斯中心落入 SSCBench 网格的比例）
- **pred_depth[min/med/max]**（是否塌陷成常数）
- **sigma quantile / occ_rate**（体素化后占用稀疏程度）
- TP/FP/FN（是否“数量对但位置不重叠”）

### 2.3 关键根因（早期 IoU≈1e-3）
在早期 ckpt 中，训练参数记录显示：
- `free_space_lambda = 0.0`（默认关闭）

对应现象（典型）：
- `pred_depth` 近乎常数（例如 ~36m），深度头塌陷；
- 大量 `means_velo` 超出 SSCBench 网格范围，`inside_grid` 很低；
- 预测占用即使“数量接近 GT”，但位置与 GT 几乎不重叠 → TP 极小 → IoU 极低。

结论：**只调 `sigma_cutoff` 无法解决“位置错位/不重叠”问题；free-space loss 是关键几何约束。**

### 2.4 启用 MapAnything + free-space 后的改善
你用本地 MapAnything 权重 + `--mapanything_force_recompute` + `--free_space_lambda 0.5` 训练后，评估结果提升到：
- `size=51.2m best_occ_iou≈0.0146 (sigma≈0.05)`（相对之前显著提升，但仍不理想）

这说明 pipeline 方向正确，后续仍需针对：
- FP 仍偏高（sigma/opacity/scales 与 voxelization 匹配）
- semantic mIoU 很低（语义头/监督质量/label mapping 等）
做进一步优化。

---

## 3. 当前代码状态（本次会话中做过/讨论过的关键改动）

### 3.1 MapAnything 权重（离线）
本地权重目录：
- `/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything/`
  - `config.json`
  - `model.safetensors`

注意：你在会话中对 `ssc_gs/initialize/mapanything_init.py` 做过“硬编码本地权重路径”的改动（用于离线加载）。

### 3.2 MapAnything cache key（评估侧）
评估脚本 `evaluate_ff_sscbench.py` 中 cache key 被改为按：
- `sample_index = seq_id_int * 1_000_000 + frame_id`

并增加注释说明：**评估 dataset 的 index 顺序/长度不稳定，用 `dataset index` 作为 cache key 会有错帧风险。**

### 3.3 初始化策略（DINO vs MapAnything）
会话中曾编写 `ssc_gs/scripts/check_gaussian_init.py` 用于对比：
- MapAnything cached `init_points_velo` vs DINO self-encoding `means_velo` 的范围与 inside_grid。

观测结论（典型样本）：
- MapAnything cached 点云 inside_grid 可达 ~80%+；
- DINO self-encoding 可能 inside_grid ~10%~20% 且 Z/Y 范围异常，容易造成错位与低 IoU。

同时，根据你的要求，曾将 **DINO self-encoding 初始化禁用**（缺 `init_points_velo` 直接报错）。  
（若你后续想恢复“可回退”策略，需要重新评估训练稳定性/可用性。）

---

## 4. Loss 设计与当前组合（来自 `ff_train.py` / `losses.py`）

训练总损失（`ff_train.py`）：
\[
L = L_{photo} + \lambda_{sem}L_{sem} + \lambda_{vox}L_{vox} + \lambda_{smooth}L_{smooth} + \lambda_{fs}L_{fs}
\]

### 4.1 photo（RGB 重建）
- 形式：\((1-\lambda)\,L1 + \lambda\,SSIM\)
- 开关：`--supervise_rgb`
- 参数：`--ssim_lambda`（默认 0.2）

### 4.2 sem（伪语义监督）
- 形式：渲染后的 per-pixel class prob + NLL（忽略 255）
- 参数：`--sem_lambda`（默认 1.0），`--ignore_index`（默认 255）
- 动态物体掩码：`--mask_dynamic_objects`（可减少噪声监督）

### 4.3 smooth（深度平滑）
- edge-aware depth smoothness（对 keyframe token 深度）
- 参数：`--smooth_lambda`（默认 0.01）

### 4.4 free-space（关键几何约束）
- 输入：渲染器输出的 `renders.depth` 与 `renders.alpha`（自监督几何先验）
- 参数：`--free_space_lambda`（默认 **0.0**，必须显式打开），`--free_space_num_samples`（默认 64）
- 作用：强制“表面前方应该为空”，否则深度易塌陷为常数。

### 4.5 voxel_reg（可选）
- 参数：`--voxel_reg_weight`（默认 0.0）

---

## 5. 默认设置与当前常用配置（关键项表）

来自 `ssc_gs/ff_train.py` argparse：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--lr` | 1e-4 | Adam 学习率 |
| `--batch_size` | 1 | |
| `--data_fc` | 3 | 多视角窗口帧数（supervise view 通常=2） |
| `--width` / `--height` | 640 / 192 | 训练渲染分辨率；设为 0 会走 native resolution |
| `--ssim_lambda` | 0.2 | photo loss 里 SSIM 权重 |
| `--sem_lambda` | 1.0 | 语义监督权重 |
| `--smooth_lambda` | 0.01 | 深度平滑权重 |
| `--free_space_lambda` | 0.0 | **默认关闭（历史 bug 根因）** |
| `--free_space_num_samples` | 64 | free-space 采样点数 |
| `--mapanything_max_points` | 20000 | 初始化点云上限 |
| `--mapanything_cached_only` | False | True 时必须 cache 命中 |
| `--mapanything_force_recompute` | False | True 时强制重算 cache |
| `--mapanything_local_files_only` | False | True 时离线加载本地权重 |

---

## 6. 使用指南（训练/评估/Debug）

### 6.1 MapAnything（本地权重 + 重算 cache）训练模板

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate vgm-gs-s4c
export PYTHONPATH="/home/lmh/VGM-GS-S4C:$PYTHONPATH"
export TORCH_CUDA_ARCH_LIST="8.9"

python ssc_gs/ff_train.py \
  --kitti360_data_path "/home/lmh/KITTI-mini" \
  --kitti360_pose_path "/home/lmh/KITTI-mini/poses" \
  --pseudo_seg_path "/home/lmh/KITTI-mini/mask2former_cityscapes_swinl" \
  --pseudo_seg_subfolder "data_rect" \
  --ckpt_dir "/home/lmh/VGM-GS-S4C/EXP-mapanything-recompute" \
  --epochs 30 \
  --lr 1e-4 \
  --batch_size 1 \
  --width 640 --height 192 \
  --shuffle \
  --log_every 10 \
  --save_every 200 \
  --supervise_rgb \
  --mask_dynamic_objects \
  --free_space_lambda 0.5 \
  --free_space_num_samples 64 \
  --mapanything_hf_model_name "/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything" \
  --mapanything_cache_dir "/home/lmh/KITTI-mini/ssc_gs_pointcloud_cache" \
  --mapanything_local_files_only \
  --mapanything_force_recompute
```

### 6.2 原始分辨率（native resolution）训练
`ff_train.py` 的 `--width/--height` 默认就是 640/192，**不传不会变 native**。  
要启用 native resolution，请显式：
- `--width 0 --height 0`

### 6.3 评估（SSCBench）
```bash
python ssc_gs/scripts/evaluate_ff_sscbench.py \
  --sscbench_data_root "/home/lmh/KITTI-mini" \
  --voxel_gt_path "/home/lmh/KITTI-mini/s4c_labels" \
  --pose_root "/home/lmh/KITTI-mini/poses" \
  --sequences 0 \
  --checkpoint "/path/to/latest.pt" \
  --resolution 192 640 \
  --sigma_sweep 0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5
```

若评估也要走 native resolution：
- 增加 `--native_resolution`

### 6.4 初始化检查脚本
用于检查 MapAnything init 点云/模型输出高斯中心是否在合理范围：
- `ssc_gs/scripts/check_gaussian_init.py`

---

## 7. 会话里最重要的经验结论（建议长期保留）

1. **IoU 极低（1e-3）多数不是“阈值问题”，而是“几何错位/不重叠”问题。**
2. **free-space loss 必须启用**，否则深度容易塌陷为常数（导致点大规模出网格）。
3. MapAnything cached 点云通常 inside_grid 很高（~80%+），比 DINO 自编码初始化可靠得多。
4. 评估侧 cache key 推荐用 `(seq_id, frame_id)`，避免 dataset index 变化导致静默错帧。

