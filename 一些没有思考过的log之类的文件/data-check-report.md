# 数据集完整性检查报告

## 一、当前数据位置

```
/home/lmh/sscbench-mini-500/
├── calibration/           ✅ 标定文件
│   ├── perspective.txt
│   ├── calib_cam_to_velo.txt
│   ├── calib_cam_to_pose.txt
│   ├── image_02.yaml
│   └── image_03.yaml
├── poses/                 ✅ 位姿文件（11个序列）
│   ├── 2013_05_28_drive_0000_sync/
│   ├── 2013_05_28_drive_0002_sync/
│   ├── ...
│   └── 2013_05_28_drive_0018_sync/
├── data_2d_raw/           ⚠️ 只有 sequence 9 的图像
│   └── 2013_05_28_drive_0009_sync/
│       └── image_00/
│           └── data_rect/    500 帧，1408×376
└── s4c_labels/            ✅ Voxel GT（S4C refined 版本）
    └── 2013_05_28_drive_0009_sync/
        └── *.npy            500 个，(256,256,32) float32
```

---

## 二、完整测试链路需求分析

### 2.1 评测链路（`evaluate_ff_sscbench.py`）

| 数据项 | 状态 | 说明 |
|--------|------|------|
| 图像 `data_2d_raw/.../data_rect/` | ✅ | 500 帧 sequence 9 |
| 位姿 `poses/.../poses.txt` | ✅ | 13247 行 |
| 标定 `calibration/perspective.txt` | ✅ | K, P_rect 完整 |
| 标定 `calibration/calib_cam_to_velo.txt` | ✅ | 3×4 矩阵 |
| Voxel GT `s4c_labels/` | ✅ | (256,256,32) |
| **模型 checkpoint** | ❓ | 需要训练产出 |
| **MapAnything cache** | ❌ | 未生成 |

**结论**：评测链路**几乎可用**，缺少：
1. 训练好的模型 checkpoint
2. MapAnything 点云缓存（或在线推理能力）

---

### 2.2 训练链路（`ff_train.py`）

| 数据项 | 默认路径 | 实际状态 | 说明 |
|--------|----------|----------|------|
| 图像 | `/data/lmh_data/KITTI360/data_2d_raw/` | ❌ 缺失 | 只有 seq9 的 500 帧在 mini 中 |
| 位姿 | `/data/lmh_data/KITTI360/poses/` | ⚠️ 部分 | mini 中有 poses，但路径不同 |
| 伪标签 | `/data/lmh_data/KITTI360/panoptic_deeplab...` | ❌ 完全缺失 | 训练必需 |
| 标定 | 自动从 `data_path` 推导 | ⚠️ | 需要正确组织目录 |

**结论**：训练链路**不可用**，主要缺失：
1. **伪语义标签**（关键阻塞项）
2. 更多训练序列的图像数据

---

## 三、关键缺失项详细说明

### 3.1 ❌ 伪语义标签（**最关键**）

**训练必需**：`ff_train.py` 通过 `--pseudo_seg_path` 加载

**期望结构**：
```
panoptic_deeplab_R101_os32_cityscapes_hr/
├── 2013_05_28_drive_0009_sync/
│   ├── image_00/
│   │   └── data_192x640/
│   │       ├── 0000000000.png
│   │       ├── 0000000001.png
│   │       └── ...
│   └── image_01/
│       └── data_192x640/
│           └── ...
└── ...
```

**生成方式**：
1. 使用 Panoptic-DeepLab 推理 KITTI-360 图像
2. 或按计划使用 Mask2Former 生成原始分辨率版本

---

### 3.2 ⚠️ MapAnything 点云缓存

**可选但推荐**：离线预计算可节省训练显存

**期望结构**：
```
mapanything_cache/
├── 00000000.npz    # sample_index -> points_world
├── 00000001.npz
└── ...
```

**生成方式**：
- 首次运行 `ff_train.py` 时自动生成（需要 MapAnything 权重）
- 或使用 `--mapanything_cached_only` 跳过在线推理

---

### 3.3 ⚠️ 训练序列图像

当前只有 sequence 9 的 500 帧（评测用）

**完整训练需要**（参考 S4C）：
- sequence 0, 2, 3, 4, 5, 6, 7, 10 用于训练
- sequence 9 用于评测

---

## 四、最小可行测试方案

### 方案 A：仅验证评测链路（不训练）

**需要**：
1. ✅ 已有：图像、位姿、标定、Voxel GT
2. 🔧 需要：任意模型 checkpoint（可用随机初始化测试）
3. 🔧 需要：MapAnything 缓存或在线推理

**命令示例**：
```bash
cd /home/lmh/VGM-GS-S4C

# 使用随机模型测试评测链路（预期 IoU ≈ 0）
python ssc_gs/scripts/evaluate_ff_sscbench.py \
    -ssc /home/lmh/sscbench-mini-500 \
    -vgt /home/lmh/sscbench-mini-500/s4c_labels \
    -cp checkpoints/latest.pt \
    --sequences 9 \
    --native_resolution \
    --disable_mapanything_init \
    --debug_first_n 5
```

---

### 方案 B：最小训练验证（仅 sequence 9）

**需要生成**：
1. 伪语义标签（192×640 或原始分辨率）

**快速生成伪标签脚本**：
```bash
# 使用 Panoptic-DeepLab 预训练模型（需安装 detectron2）
python -m segmentation.inference \
    --config configs/cityscapes/panoptic_deeplab/panoptic_deeplab_R101_os32_cityscapes.yaml \
    --input /home/lmh/sscbench-mini-500/data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect/ \
    --output /home/lmh/sscbench-mini-500/panoptic_deeplab/2013_05_28_drive_0009_sync/image_00/data_192x640/
```

---

## 五、数据目录重组建议

为适配代码默认路径，建议创建符号链接：

```bash
# 创建统一数据目录
mkdir -p /home/lmh/kitti360_data

# 链接现有数据
ln -s /home/lmh/sscbench-mini-500/data_2d_raw /home/lmh/kitti360_data/data_2d_raw
ln -s /home/lmh/sscbench-mini-500/poses /home/lmh/kitti360_data/poses
ln -s /home/lmh/sscbench-mini-500/calibration /home/lmh/kitti360_data/calibration

# 运行训练时使用
python ssc_gs/ff_train.py \
    --kitti360_data_path /home/lmh/kitti360_data \
    --kitti360_pose_path /home/lmh/kitti360_data/poses \
    --pseudo_seg_path /home/lmh/kitti360_data/panoptic_deeplab \
    ...
```

---

## 六、优先级行动清单

| 优先级 | 任务 | 说明 |
|--------|------|------|
| **P0** | 生成伪语义标签 | 训练阻塞项 |
| **P1** | 测试评测链路 | 使用随机模型验证数据加载 |
| **P2** | 预计算 MapAnything 缓存 | 节省训练显存 |
| **P3** | 下载更多训练序列 | 提升泛化能力 |

---

## 七、总结

| 链路 | 状态 | 阻塞项 |
|------|------|--------|
| **评测** | ⚠️ 接近可用 | checkpoint + MapAnything |
| **训练** | ❌ 不可用 | **伪语义标签** |

**下一步建议**：
1. 先跑通评测链路（用 `--disable_mapanything_init` + 随机模型）
2. 生成 sequence 9 的伪语义标签（Panoptic-DeepLab 或 Mask2Former）
3. 在 mini 数据上验证训练能否启动

---

*生成时间：2026-01-07*

