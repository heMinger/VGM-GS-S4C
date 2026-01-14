## 项目背景与目标

### 项目名称
基于大模型先验与高斯体细化的自监督语义场景补全（Self-Supervised Semantic Scene Completion with Large-Model Prior and Gaussian Refinement）

### 背景
- 目标任务：Semantic Scene Completion（SSC），输出 **Occupancy（占据）** 与 **Semantic Completion（语义补全）**。
- 关键约束：**仅使用单目图像序列**，训练阶段不使用 3D Ground Truth；监督信号来自 **2D 图像**与**2D 语义伪标签**。
- 参考/复用基础：S4C、GaussianFormer、gsplat（仓库链接在对话中出现，后续实现与评测需对齐其协议与工具）。

### 核心目标（对话已确认）
- **推理阶段**：输入 **单张 RGB**（允许使用相机内参 \(K\)，允许使用 KITTI-360 固定标定外参），**feed-forward** 推理；不做 test-time 优化。
- **训练阶段**：保留 **2D 监督**以实现自监督（photometric + 语义伪标签），并引入 **自由空间/射线一致性**约束提升 occupancy 可辨识性与可收敛性。
- **评测协议**：严格按 **SSCBench KITTI-360**（与 S4C 完全一致，包括其修正后的 voxel GT 与映射）。

---

## 业务目标、用户价值、成功指标（KPI/验收标准，如有）

### 用户价值
- 在无 3D GT 前提下，仅用单目输入推理输出 3D 占据与语义补全，降低标注与传感器依赖。

### 成功指标（对话已确认最低期望）
- **IoU ≥ 41**
- **mIoU ≥ 11**
- 评测口径：SSCBench KITTI-360（与 S4C 一致）。

---

## 范围：包含/不包含的内容

### 包含
- 数据集：KITTI-360（数据目录目标：`/data/lmh_data/KITTI360`，为对话中给定路径；实际存在性为“缺失/待确认”）。
- 伪标签：2D 语义伪标签（现有为 192×640；决定重新生成原始分辨率版本）。
- Pipeline 四阶段：输入与特征提取、几何初始化、场景细化演进、渲染与自监督训练。
- 训练使用多帧监督视角（相邻多帧 + 未来随机侧视角混合）；推理单帧。
- 输出转换：Gaussians → 体素网格（对齐 SSCBench）。
- 动态物体处理：训练时对动态类做 mask/降权（photo/sem/free-space 一致处理）。

### 不包含（或当前未在对话中讨论到，需标注）
- 不包含：逐场景 test-time 优化 / per-scene mapping（已明确不做）。
- 缺失/待确认：具体训练资源（GPU 型号/显存）、训练时长预算、上线部署形态（云/本地）、隐私合规要求、持续集成方案。

---

## 需求清单（逐条）

### 功能需求

#### FR-01 单目输入与多视角自监督训练
- **描述**：训练阶段以单目图像序列为数据源，对每个样本选择一个 encoder 视角（单帧输入）并用其他视角做自监督监督（相邻多帧 + 未来随机侧视角混合）。
- **优先级**：P0
- **触发条件/前置条件**：可读取 KITTI-360 图像、位姿/标定、2D 伪语义标签。
- **输出结果**：可训练并收敛的模型（feed-forward）。

#### FR-02 几何初始化：MapAnything 初始化高斯体
- **描述**：使用 MapAnything 从输入视角（单张 RGB + \(K\)；训练可提供小窗口多帧）得到初始 3D 点集，并实例化为 3D Gaussians（位置继承点云坐标，其他属性按标准初始化）。
- **优先级**：P0
- **触发条件/前置条件**：MapAnything 可用；KITTI-360 标定/位姿可读取；输入预处理与 \(K\) 一致。
- **输出结果**：初始化高斯集合（用于后续 refinement）。
- **替代方案（对话提到）**：离线 teacher 蒸馏、伪深度反投影初始化、或“高斯仅训练用、推理直接输出体素”（均为已讨论替代路径，但第一版未选择）。

#### FR-03 强语义表征：Frozen DINOv2 特征 + Image Cross-Attention（ICA）
- **描述**：使用 Frozen DINOv2 提取 2D 强特征，使用 ICA 将 2D 语义/表征注入到 3D 高斯特征中，增强弱纹理区域理解。
- **优先级**：P0
- **触发条件/前置条件**：DINOv2 权重可用并冻结；有适配器/金字塔供 ICA 使用。
- **输出结果**：更新后的高斯 anchor features 与语义 logits。
- **缺失/待确认**：DINOv2 具体型号（ViT-Base/Large）、输出维度与适配器结构的最终取值。

#### FR-04 场景细化与补全：GaussianFormer 架构复用
- **描述**：复用 GaussianFormer 的核心三步：Self-Encoding（3D Interaction，如体素化+SparseConv）、ICA、Refinement Head；并支持 densification（基于梯度/opacity 的分裂/克隆）以实现“补全生长”。
- **优先级**：P0
- **触发条件/前置条件**：高斯属性齐全；可做体素化与（稀疏/稠密）3D CNN；可投影到图像特征空间。
- **输出结果**：细化后的高斯体集合（位置/尺度/opacity/语义等被优化）。
- **缺失/待确认**：densification 的触发规则、阈值与工程实现细节（对话仅描述“基于梯度与 opacity”，未给定具体策略）。

#### FR-05 高效渲染与多通道监督：gsplat
- **描述**：使用 gsplat 进行 RGB 与语义多通道光栅化渲染，执行 photometric loss 与 semantic loss。
- **优先级**：P0
- **触发条件/前置条件**：可从 Gaussians 渲染到给定分辨率；相机 \(K\)/pose 可用。
- **输出结果**：\(\hat I_{rgb}\)、\(\hat I_{sem}\) 及可用于损失计算的中间量（如 depth/alpha 等）。

#### FR-06 自监督占据约束：自由空间/射线一致性（已确认第一版默认加入）
- **描述**：加入 free-space / ray consistency 约束，使 occupancy 可收敛；第一版实现顺序：先用渲染深度 \(\hat D\) 跑通，再补充基于透射率 \(T(t)\) 的形式。
- **优先级**：P0
- **触发条件/前置条件**：可获得渲染深度或等价表面信息；相机模型与射线参数一致。
- **输出结果**：对 free-space 的明确惩罚项，提升 IoU 收敛上限。
- **替代方案（对话提到）**：加入伪深度正则（DepthAnything3 等）作为弱约束（第二阶段再做）。

#### FR-07 2D 语义伪标签生成（已确认：Mask2Former + Cityscapes 19 类 + 原始分辨率 + 置信度）
- **描述**：生成原始分辨率 2D 语义伪标签，标签空间为 Cityscapes 19 类（trainId），并保存每像素置信度供训练时降权/ignore。
- **优先级**：P0
- **触发条件/前置条件**：可运行 Mask2Former（Cityscapes 19 类）；能写入存储目录；与 KITTI-360 图像对齐。
- **输出结果**：原始分辨率的语义 label 与置信度（文件格式/路径：缺失/待确认）。
- **理由**：对齐 SSCBench/S4C 的 mapping，减少类别对齐风险。

#### FR-08 动态物体屏蔽（已确认第一版默认加入）
- **描述**：使用伪标签的 thing 类（car/person/rider 等）对动态区域做 mask/降权，避免 photometric/semantic/free-space 的冲突监督。
- **优先级**：P0
- **触发条件/前置条件**：伪标签可区分动态类别；训练时可对像素级损失做 mask/权重。
- **输出结果**：更稳定的训练与更高 IoU/mIoU 上限。
- **缺失/待确认**：thing 类具体列表与与 Cityscapes trainId 对应表。

#### FR-09 评测输出：对齐 SSCBench（与 S4C 一致）
- **描述**：模型输出的 Gaussians 需转换为 SSCBench 体素网格，并用 S4C/SSCBench 的脚本与映射评测（使用 S4C refine 过的 voxel GT）。
- **优先级**：P0
- **触发条件/前置条件**：可获取 cam/velo 外参（例如 `calib_cam_to_velo.txt`）与 pose（例如 `poses.txt`，是否使用：训练/推理/评测分别已讨论）。
- **输出结果**：与 SSCBench 兼容的 `.npy` 预测文件（文件命名/目录：缺失/待确认）。

### 非功能需求

#### NFR-01 一致性与可追溯
- **描述**：训练、推理、评测在分辨率、内参/外参、坐标系定义上必须一致；所有关键决策与配置可追溯。
- **优先级**：P0

#### NFR-02 可复现性
- **描述**：固定评测协议（SSCBench/S4C），输出可复现的指标；记录版本/配置/随机种子（具体做法缺失/待确认）。
- **优先级**：P0

#### NFR-03 性能与成本
- **描述**：支持原始分辨率训练/推理；使用 gsplat 提升渲染效率；MapAnything 推理成本需可控（具体吞吐/显存目标缺失/待确认）。
- **优先级**：P1

#### NFR-04 工程可维护性
- **描述**：模块边界清晰（初始化/特征/细化/渲染/监督/评测）；配置集中化；日志可定位（具体日志字段缺失/待确认）。
- **优先级**：P1

---

## 关键约束与假设

### 约束（对话已确认/明确允许）
- **数据约束**：不使用 3D GT 训练；仅用 2D photometric 与 2D 语义伪标签作为监督。
- **推理约束**：单张 RGB feed-forward；不做 test-time 优化。
- **标定/外参使用**：推理允许使用 KITTI-360 **内参 \(K\)** 与固定标定外参（如 cam↔velo），详见官方文档字段说明（[KITTI-360 documentation](https://www.cvlibs.net/datasets/kitti-360/documentation.php)）。
- **评测约束**：严格复用 SSCBench/S4C 的设定与修正 GT（[S4C](https://github.com/ahayler/s4c/tree/main)）。

### 假设（必须明确标注）
- **缺失/待确认**：MapAnything 在“单张 RGB + K”条件下的输出质量与尺度稳定性足以作为初始化（对话未给定实测结论）。
- **缺失/待确认**：Mask2Former Cityscapes 19 类在 KITTI-360 上的伪标签噪声水平可接受（未给定实际质量指标）。
- **缺失/待确认**：训练硬件资源足以支撑原始分辨率 + 多视角监督 + DINOv2 + gsplat（未给定资源）。

---

## 系统总体架构

### 组件/模块列表及职责边界

#### Phase 1：输入与预处理（Input & Pre-processing）
- **Dataset Loader（KITTI-360 / SSCBench）**：加载单目图像序列、标定、位姿；按采样策略输出训练视角集合。
- **Pseudo Label Provider**：提供 2D 语义伪标签与置信度（原始分辨率；Mask2Former）。
- **DINOv2 Feature Extractor（Frozen）**：输出 2D 特征（包含适配/伪多尺度支持；具体结构缺失/待确认）。

#### Phase 2：基于先验的初始化（Initialization）
- **MapAnything Initializer**：从单图（训练可给多帧窗口）预测点集 \(P_{init}\)，转换为高斯初值。
- **Gaussian Instantiation**：将 \(P_{init}\) → Gaussians（\(\mu\) 继承点；其他属性标准初始化）。

#### Phase 3：场景细化与补全（Refinement Loop）
复用 GaussianFormer 三步：
1) **Self-Encoding（3D Interaction）**：高斯体素化 → Sparse 3D CNN（MinkowskiEngine/SpConv）→ 去体素化，学习几何连续性与空洞填补。
2) **Image Cross-Attention（ICA）**：Query=高斯特征（含 PosEnc），Key/Value=DINOv2 特征图，注入语义表征。
3) **Refinement Head + Densification**：回归残差（\(\Delta \mu, \Delta s, \Delta RGB, \Delta Semantics\) 等），并基于梯度/opacity 做分裂/克隆以“补全生长”（细则缺失/待确认）。

#### Phase 4：渲染与自监督（Rendering & Supervision）
- **gsplat Renderer**：渲染 RGB 与语义（两 pass 或多通道一次性）。
- **Losses**：
  - \(L_{photo}\)：L1 + SSIM（对话已提到）。
  - \(L_{sem}\)：CrossEntropy（对话已提到；实际是否用置信度加权：已确认“会保存置信度”，具体权重形式缺失/待确认）。
  - **free-space/ray consistency loss**：已确认第一版加入；实现顺序：先用渲染深度 \(\hat D\) 跑通，再补透射率 \(T(t)\) 版本。
  - 平滑项：对话提到“平滑函数/深度平滑”，但具体形式与权重为缺失/待确认。
- **Dynamic Masking**：thing 类区域对 photo/sem/free-space 一致降权或 ignore。

### 模块间交互关系（数据流）
1. 输入单帧（推理）或多帧视角集合（训练）→ Dataset Loader 输出 RGB、\(K\)、pose、伪标签+置信度。
2. 冻结 DINOv2 从 RGB 提取 \(F_{dino}\)。
3. MapAnything 从 RGB(+K) 预测初始化点集 → 实例化 Gaussians。
4. Refinement Loop（Self-Encoding→ICA→Refinement）更新高斯属性与特征，并可 densify。
5. gsplat 渲染 \(\hat I_{rgb}\)、\(\hat I_{sem}\)（及 \(\hat D\)/alpha/透射率等）→ 计算 photo/sem/free-space 等损失 → 反向传播更新（除冻结模块）。
6. 推理时：单帧前向得到 Gaussians → 体素化 → 保存/评测。

### 部署形态
- **缺失/待确认**：本地/云、环境划分（dev/train/eval）、扩缩容策略。

---

## 数据设计

### 核心数据实体/表/集合
（注：当前讨论集中于研究代码与文件数据，不涉及数据库；以下以文件实体描述。）

#### Entity: Kitti360Frame
- **字段**
  - `sequence`：string（必填）
  - `frame_id`：int（必填）
  - `image_rgb`：路径或张量（必填）
  - `K`：3×3 float（必填；允许使用）
  - `T_cam_to_velo`：4×4 float（必填；允许使用，来自标定）
  - `pose`：4×4 float（训练/评测需要；推理是否需要全局位姿：未讨论“必须”，但评测会用 pose→world）
- **约束/索引**
  - (sequence, frame_id) 唯一。
- **来源**
  - KITTI-360 数据结构与标定字段见官方文档：[KITTI-360 documentation](https://www.cvlibs.net/datasets/kitti-360/documentation.php)。

#### Entity: PseudoSemanticLabel
- **字段**
  - `label_cityscapes_trainId`：H×W int（必填；原始分辨率；由 Mask2Former Cityscapes 19 类生成）
  - `confidence`：H×W float（必填；用于降权/ignore）
  - `meta`：可选（模型版本、阈值等；缺失/待确认）
- **约束**
  - 必须与对应 `Kitti360Frame.image_rgb` 完全对齐（同分辨率、同裁剪/变换）。
- **落盘位置**
  - **缺失/待确认**：具体目录结构与文件格式（png/npy 等）。

#### Entity: GaussianSet
- **字段（对话定义）**
  - 位置 \(\mu \in \mathbb{R}^3\)
  - 旋转 \(q \in \mathbb{R}^4\)
  - 缩放 \(s \in \mathbb{R}^3\)
  - 不透明度 \(\alpha \in \mathbb{R}\)
  - Anchor Feature \(f \in \mathbb{R}^C\)
  - 颜色（RGB 或 SH）
  - 语义 logits \(\in \mathbb{R}^{Classes}\)
- **约束**
  - 坐标系：训练中使用 world / 相机 / velodyne 的转换（评测时必须对齐 velodyne 体素网格）。
- **缺失/待确认**
  - 具体的坐标系选择（模型内部输出以 world 还是 camera 为主）与转换策略的最终定稿（对话中偏向“对齐 SSCBench velodyne grid”，但实现细节未完全定稿）。

#### Entity: SSCBenchVoxelPrediction
- **字段**
  - `occupancy`：256×256×32（或裁剪后的尺寸，按 SSCBench）float/bool（具体表示方式：sigma 或 seg>0；对话确认将评测与 S4C 对齐）
  - `semantic`：同形状 int（统一标签空间）
- **落盘**
  - **缺失/待确认**：输出文件命名/目录结构（通常 `<frame_id>.npy`，但未在对话中明确）。

### 数据流：从哪里来、如何处理、落到哪里
- KITTI-360 原始图像 + 标定/位姿 → 数据加载 → 输入模型/初始化/渲染。
- Mask2Former 生成原始分辨率伪标签 + 置信度 → 训练监督。
- 训练输出：模型 checkpoint、评测预测 `.npy`（具体路径缺失/待确认）。

### 数据保留/归档/删除策略
- **缺失/待确认**：日志、checkpoint、伪标签缓存、MapAnything cache 的保留周期与清理策略。

---

## 接口/API 规格（逐条列出）
说明：对话中未讨论“HTTP 服务接口”，已出现的是训练/评测脚本与关键模块类。此处按“**CLI 接口** + **Python 模块接口**”记录；若后续要做服务化，属于“缺失/待确认”。

### CLI-01 训练：Feed-forward（主线）
- **接口名与用途**：`ff_train.py`：feed-forward 训练（多视角自监督 + MapAnything 初始化 + gsplat 渲染监督）。
- **方法与路径**：CLI：`python ssc_gs/ff_train.py ...`
- **请求参数**：缺失/待确认（对话未给出完整命令行；仅确认将使用该脚本）。
- **响应结构**：stdout 日志 + checkpoint（路径/格式缺失/待确认）。
- **错误码与错误处理**：缺失/待确认（目前以异常/日志为主）。
- **权限/鉴权/限流**：不适用/未讨论。
- **幂等性与重试**：缺失/待确认（训练可中断恢复策略未讨论）。

### CLI-02 评测：SSCBench（feed-forward）
- **接口名与用途**：`evaluate_ff_sscbench.py`：对齐 S4C/SSCBench 的评测脚本。
- **方法与路径**：CLI：`python ssc_gs/scripts/evaluate_ff_sscbench.py ...`
- **请求参数**：关键参数含 `--sscbench_data_root/-ssc`、`--voxel_gt_path/-vgt`、`--checkpoint/-cp`（其余缺失/待确认）。
- **响应结构**：控制台输出 IoU/mIoU（按 size 12.8/25.6/51.2m）。
- **错误码与错误处理**：缺失/待确认。
- **鉴权/限流**：不适用。

### PY-01 MapAnything 初始化模块
- **接口名与用途**：`MapAnythingInitializer`：从输入视角（单图或窗口）推理点集并缓存。
- **方法与路径**：Python 类：`ssc_gs.initialize.mapanything_init.MapAnythingInitializer`
- **请求参数**：
  - `images_m11_chw`：List[Tensor]（[-1,1]）
  - `K_norm_list`：List[Tensor]（S4C 归一化内参）
  - `camtoworld_list`：List[Tensor]
  - `image_paths`/`images_raw_01_chw`：可选（原始分辨率输入）
  - `sample_index`：缓存 key
- **响应结构**：`points_world: Tensor[N,3]`
- **错误处理**：依赖缺失时抛异常；缓存缺失时可选报错（cached-only）。
- **鉴权/限流**：不适用。

### PY-02 模型前向
- **接口名与用途**：`FFSceneModel.forward(...)`：输入单/多视角，输出世界坐标系 Gaussians（及中间量）。
- **方法与路径**：Python 类：`ssc_gs.ff.scene_model.FFSceneModel`
- **请求参数**：`imgs_m11_chw`, `Ks_norm`, `camtoworlds`, `encoder_index`, `supervise_indices`, `init_points_world`, `T_velo_to_cam`, `voxel_grid`, ...
- **响应结构**：dict（`means_world`, `scales`, `opacities`, `rgb`, `sem_logits`, `pred_depth` 等）
- **错误处理**：shape 校验失败抛异常。

---

## 关键流程（用步骤编号）

### 主流程（happy path）
1. **数据准备**：下载 KITTI-360（图像+标定+位姿）；生成/准备 Mask2Former 原始分辨率伪标签与置信度；准备 SSCBench voxel GT（与 S4C refined 版本一致）。
2. **训练采样**：每个样本选 encoder 视角（单帧），采样监督视角（相邻多帧 + 未来随机侧视角混合）。
3. **特征提取**：Frozen DINOv2 提取 2D 特征（含适配器/金字塔）。
4. **初始化**：MapAnything 从（单图或窗口）预测点集 → 初始化 Gaussians。
5. **细化**：Self-Encoding（3D Interaction）→ ICA → Refinement Head（可 densify）。
6. **渲染**：gsplat 渲染 RGB/语义/深度等。
7. **损失**：
   - photometric（L1+SSIM）
   - semantic CE（使用原始分辨率伪标签 + 置信度加权；动态类 mask）
   - free-space/ray consistency（先 \(\hat D\)，后 \(T(t)\)）
   - 平滑项（缺失/待确认具体形式）
8. **反传更新**：更新可学习模块参数（DINOv2 冻结）。
9. **评测**：Gaussians → SSCBench 体素；按 S4C/SSCBench 评测输出 IoU/mIoU。

### 异常流程与边界条件（覆盖对话讨论）
- **MapAnything 输出尺度/几何不稳定**：可能导致 ICA 错位与 free-space 约束不可信（缓解：动态 mask、置信度门控/降权；这些为“对话提到但未最终定稿/缺失”）。
- **伪语义噪声**：Mask2Former 错误会污染训练（缓解：保存置信度并加权/忽略，已确认）。
- **动态物体污染**：若不 mask 会造成 free-space 与语义冲突（已确认将 mask）。
- **分辨率不一致**：若图像 resize/crop 与 \(K\) 不一致会系统性偏差（已讨论并强调；第一版决定用原始分辨率并重生成原始伪标签）。
- **评测坐标系错配**：必须对齐 velodyne 体素网格；需要 cam↔velo 标定与 pose（允许使用；具体实现细节缺失/待确认）。

### 状态机/状态流转
- **不适用/未讨论**（当前为离线训练/推理管线）。

---

## 实现方案（可直接动手的工程说明）

### 代码结构建议（目录/模块拆分）
- **缺失/待确认**：最终仓库结构。已讨论模块名/术语应至少包含：
  - `datasets/`：KITTI-360 / SSCBench loader 与采样
  - `initialize/`：MapAnything 初始化、缓存
  - `models/`：Frozen DINOv2、GaussianFormer 风格 refiner（Self-Encoding/ICA/Head）
  - `render/`：gsplat 封装
  - `losses/`：photo/sem/free-space/smoothness/masking
  - `scripts/`：训练、评测、伪标签生成/检查

### 关键算法/策略（含输入输出）
（仅记录对话确认的内容，不引入新设计。）
- **初始化**：MapAnything：RGB(+K) → 点集 \(P_{init}\) → Gaussians。
- **细化循环**：Self-Encoding → ICA → Refinement Head（可 densify）。
- **监督**：
  - \(L_{photo}\)：L1+SSIM
  - \(L_{sem}\)：CE（使用 Mask2Former Cityscapes 19 类原始分辨率标签；带置信度；动态 mask）
  - free-space/ray consistency：先 \(\hat D\)，再 \(T(t)\)

### 配置项清单（名称、含义、默认值、推荐范围）
（对话未给出最终配置系统；以下为“缺失/待确认”。）
- 数据路径：`/data/lmh_data/KITTI360`、伪标签目录、voxel GT 目录
- 训练采样：相邻多帧数、未来随机侧视角采样规则
- MapAnything：模型名、缓存目录、点数上限
- DINOv2：型号、输出维度、adapter 维度
- loss 权重：photo/sem/free-space/smoothness/动态 mask 权重与阈值
- 渲染分辨率：原始分辨率（已确认偏好），以及是否支持多尺度监督（缺失/待确认）

### 依赖与版本建议
- 依赖库：S4C、GaussianFormer、gsplat、MapAnything（均在对话中给出参考仓库）
- **缺失/待确认**：具体版本 pin（例如 gsplat 版本、PyTorch 版本、CUDA 版本）。

---

## 测试与验收

### 单元测试点清单（缺失/待确认具体实现后补齐）
- 数据加载与对齐：RGB/K/外参/pose/伪标签分辨率一致性检查
- MapAnything 初始化输出的 shape/坐标系检查
- Gaussians → 渲染输出维度与数值范围检查
- Gaussians → 体素化与 SSCBench 对齐检查
- 动态 mask 是否正确屏蔽 photo/sem/free-space 的贡献

### 集成测试点清单
- 端到端：训练 1 个 batch 能 forward/backward（无 NaN/爆炸）
- 评测：能在 SSCBench sequence 09 上跑通并输出指标（与 S4C 一致口径）

### 验收用例（Given/When/Then）与验收口径
- **AC-01 指标验收**
  - Given：按 SSCBench/S4C 协议准备数据与 refined voxel GT
  - When：训练完成并在 sequence 09 跑评测
  - Then：输出 **IoU ≥ 41 且 mIoU ≥ 11**
- **AC-02 推理输入约束验收**
  - Given：单张 RGB + 内参 \(K\)（允许使用固定标定外参）
  - When：执行推理
  - Then：不依赖额外帧/不做 test-time 优化即可输出 SSCBench 体素预测
- **缺失/待确认**：更多验收用例（速度/显存/吞吐）未讨论。

### 监控与告警
- **缺失/待确认**：训练日志指标、异常告警、可视化方式。

---

## 风险、权衡与未决事项

### 风险列表（风险描述、触发条件、影响、缓解措施）
- **R1 MapAnything 单图初始化不稳定**
  - 触发：单图缺乏视差/运动信息导致尺度或几何崩溃
  - 影响：ICA 错位、free-space 监督失真、IoU 难达标
  - 缓解：训练窗口多帧辅助（训练允许）；动态 mask；后续可引入 teacher/蒸馏（对话提到替代方案）
- **R2 伪语义噪声**
  - 触发：Mask2Former 在远处/小目标/反光等失败
  - 影响：语义监督污染，mIoU 下滑
  - 缓解：保存像素置信度并加权/ignore（已确认）
- **R3 动态物体冲突**
  - 触发：车/人等移动导致 photo/sem/free-space 不一致
  - 影响：训练不稳定、IoU 上限受限
  - 缓解：动态 thing 类 mask/降权（已确认）
- **R4 坐标系/标定错配**
  - 触发：cam↔velo 外参或 pose 使用错误，或分辨率导致投影不一致
  - 影响：体素化落点偏移，IoU “暗损”
  - 缓解：严格按 KITTI-360 标定文件字段使用（[KITTI-360 documentation](https://www.cvlibs.net/datasets/kitti-360/documentation.php)）；加入 sanity check（硬体素化等，具体实现未在对话中确认）

### 未决事项（Open Questions）
（仅列对话未提供/不确定的信息，要求你补充。）
1. **Mask2Former 具体实现与输出格式**：保存为 png/npy？置信度保存为 logits/entropy/margin？目录结构如何组织？
- 决策：离线预处理，只保存硬标签以节省空间，但在训练时应用“置信度过滤”。
- 使用官方预训练的 Mask2Former Swin-L (/home/lmh/Mask2Former/ckpt/Swin-L.pkl)，在 Cityscapes 上预训练的版本（因为 KITTI-360 也是城市场景）。
- 输出格式： 参考 /home/lmh/KITTI-mini/mask2former_cityscapes_swinl_in21k_384_90k_ar_crop_192x640, 区别是我们生成原始分辨率的结果
  - 图像 (.png)：保存为 uint8 格式的单通道图像。像素值为 TrainID (0-18)。
  - 文件名：{frame_id:010d}.png。
  - 不保存 Logits/Entropy：为了节省 I/O 和存储，我们不保存全图 float logits。
  - 置信度策略：在预处理脚本中，如果 Mask2Former 对某像素的最高 class score < 0.8（阈值可调），直接将其 Label 设为 255 (Ignore Index)。训练时 CrossEntropy Loss 会自动忽略这些像素。
  - 目录结构：
/home/lmh/KITTI-mini/
└── mask2former_pseudolabels/
    └── 2013_05_28_drive_0000_sync/
        └── 0000000000.png
2. **动态 thing 类清单**：哪些 Cityscapes trainId 视为动态并需要 mask？（car/person/rider/truck/bus/motorcycle/bicycle…是否全包含）
3. **free-space/ray consistency 的精确定义与权重**：\(\hat D\) 版与 \(T(t)\) 版的具体公式、采样点数、阈值与 schedule。
4. **DINOv2 具体型号与 adapter 设计**：ViT-Base/Large？out_dim=256？是否需要伪多尺度以及实现方式？
5. **densification 策略**：分裂/克隆触发条件（基于哪些梯度、opacity 阈值）、最大点数/裁剪策略。
6. **训练资源与性能目标**：GPU/显存、batch size、目标训练时间、是否需要 mixed precision、吞吐需求。
7. **数据路径与实际可用性**：KITTI-360、poses、SSCBench voxel GT、伪标签输出目录的实际路径与权限。
- KITTI-360: /home/lmh/KITTI-mini
- KITTI-360 poses: /home/lmh/KITTI-mini/poses
- SSCBench voxel GT: /home/lmh/KITTI-mini/s4c_labels
- 伪标签输出: /home/lmh/KITTI-mini/mask2former_cityscapes_swinl_in21k_384_90k_ar_crop_192x640 (可能需要后续处理 生成原始分辨率的伪标签)
8. **评测输出文件规范**：预测 `.npy` 的目录结构、命名（frame_id），是否需要保存中间 debug（sigma、segs、可视化）。

---

## “20 个问题”对齐记录（必须保留）

> 说明：对话中实际问答超过 20 个；此处 **全部纳入**。表格中“你问的问题原文/我的回答要点”均尽量保留对话原词；“关联章节编号”以本文档章节名定位。

| 问题编号 | 你问的问题原文 | 我的回答要点 | 最终结论/决策 | 关联到文档的章节编号 |
|---:|---|---|---|---|
| 1 | 你训练时是否使用 KITTI-360 提供的精确相机位姿与标定来做多帧重投影/渲染监督？ | D：有官方位姿但不确定是否需要优化；采样类似 S4C；推理单视角 | 先固定官方位姿为主，后续可小幅 refinement 做 ablation（是否做 refinement：未作为第一版必须项） | 关键约束与假设 / 风险 R4 |
| 2 | 你最终的评测是不是严格对齐 SSCBench KITTI-360 的协议？ | A：按 SSCBench/S4C，GT 使用 S4C refine 过版本 | 评测完全对齐 S4C/SSCBench | KPI/验收标准；评测需求 FR-09 |
| 3 | 你是否会引入自由空间/射线一致性或伪深度等几何约束？ | 目标更好效果；A/B/C 都可加；伪深度可能难调；MapAnything 已用于初始化 | 第一版默认加入 B（free-space），伪深度作为后续增益项 | FR-06；风险 R1/R4 |
| 4 | 推理阶段“单视角输入”的含义是哪种？ | A：像 S4C 一样单张图 feed-forward，不做 test-time 优化；GaussianFormer 也支持非逐场景优化 | 推理为单图 feed-forward | 背景与目标；范围；约束 |
| 5 | 推理时如何获得/表示 3D Gaussians？A/B/C/D | 预期：单张图经 MapAnything 初始化高斯→三步细化→体素化评估 | 采用“单图 MapAnything 初始化 + GaussianFormer 三步细化” | FR-02/FR-04 |
| 6 | 推理时 MapAnything 输入形式？A/B/C | 只给单张 RGB（保持 S4C 一致） | 推理 MapAnything 只依赖单帧 RGB（并允许 K） | 关键约束与假设；风险 R1 |
| 7 | 推理时是否允许使用相机内参 K？ | A：允许 | 推理允许使用 \(K\) | 约束；数据实体 Kitti360Frame |
| 8 | 评测体素网格坐标系选择？A/B/C | 复用 S4C；应该是 velodyne 坐标系 | 对齐 velodyne 局部体素（SSCBench） | FR-09；数据实体 SSCBenchVoxelPrediction |
| 9 | 推理时是否允许使用 cam→velo 外参？ | 允许（引用 KITTI-360 文档） | 推理允许使用固定标定外参（cam↔velo） | 约束；数据设计 |
| 10 | 图像分辨率/预处理是什么？A/B/C | 当前：等比例缩放+crop（可能与 S4C 不一致）；更高分辨率最好 | 决定第一版使用原始分辨率（并生成原始分辨率伪标签） | 分辨率一致性（NFR-01） |
| 11 | 具体预处理细节（缩放到多少、crop、是否更新K） | 你要求检查实现；你觉得可能用原始分辨率 | 进入“实现检查”阶段（后续确认 ff_train 走原始分辨率且无 crop） | NFR-01；风险 R4 |
| 12 | 伪语义标签是否有原始分辨率版本？A/B/C | 目前只有 192×640；可以重生成原始分辨率 | 第一版将重生成原始分辨率伪标签 | FR-07 |
| 13 | split 是否包含右目 image_01？A/B/C | 你说不确定且先定思路 | 思路上建议只用左目 image_00 训练/推理（实现细节待确认） | 范围；FR-01 |
| 14 | 训练多视角采样：相邻多帧 vs 未来侧视角？A/B/C | A（相邻多帧 + 未来随机侧视角混合） | 训练采样策略确定为混合 | FR-01 |
| 15 | 192×640 伪标签与原图训练：对齐策略 A/B/C（第一版默认） | 你选 C：重生成原始分辨率伪标签 | 第一版：重生成原始分辨率伪标签 | FR-07 |
| 16 | 伪标签模型选择：Panoptic-DeepLab vs Mask2Former | 你选 B：Mask2Former | 伪标签生成采用 Mask2Former | FR-07 |
| 17 | Mask2Former 伪标签来源：Cityscapes 19 类 vs 其它 | 你不确定，要求我判断；我建议 A（Cityscapes 19） | 选择 Cityscapes 19 类以对齐 S4C mapping | FR-07；约束 |
| 18 | 是否保存每像素置信度用于降权/忽略？A/B | 你选 A | 保存置信度并用于训练加权/ignore | FR-07；FR-08 |
| 19 | 第一版几何约束选择 A/B/C/D（为达 IoU≥41） | 你问“先测试 B？”；我建议第一版就加 B | 第一版默认加入 free-space/ray consistency | FR-06 |
| 20 | 确认第一版默认设定为 B？ | 你确认 | 第一版：加入 free-space | FR-06 |
| 21 | free-space 具体用 \(\hat D\) 还是 \(T(t)\) 或结合？A/B/C | 你选 C | 第一版：先用 \(\hat D\) 跑通，再补 \(T(t)\) | FR-06（实现顺序） |
| 22 | 是否屏蔽动态物体区域？A/B | 你问“建议什么？”；我建议 A；你确认 | 第一版：动态类 mask/降权 | FR-08 |

---

## 质量自检（输出最后一节）

### 不遗漏清单（我已逐项检查并覆盖）
- **需求**：单图推理、2D 自监督、MapAnything 初始化、DINOv2+ICA、GaussianFormer 三步细化、gsplat 渲染监督、free-space 约束、动态 mask、SSCBench 对齐评测、目标 IoU/mIoU。
- **接口**：按对话内容仅覆盖 CLI（训练/评测）与 Python 模块接口；未出现的服务化 API 均标注缺失。
- **数据**：KITTI-360（图像/标定/位姿）、伪标签（Mask2Former Cityscapes 19 + 置信度 + 原始分辨率）、Gaussians 属性集合、SSCBench 体素预测对齐。
- **边界条件**：分辨率与 \(K\) 一致性、坐标系错配风险、动态污染、伪标签噪声、MapAnything 单图稳定性风险。
- **验收**：明确 IoU/mIoU 门槛与评测口径。
- **风险**：至少覆盖 MapAnything 单图、伪标签噪声、动态、坐标系/标定错配。
- **未决事项**：把对话中未给定的“必须落地信息”列为待确认问题清单。
- **问题对齐表**：纳入全部问答（超过 20 个也全部列出）。

### 来源声明
- **来自对话原文**：所有已确认决定（推理设定、评测协议、伪标签选择与置信度、free-space 约束与实现顺序、动态 mask、训练视角采样策略、目标 IoU/mIoU 等）均直接来自对话问答。
- **缺失/待确认**：凡对话未提供或不确定的信息（例如伪标签落盘格式、损失公式与权重、DINOv2 具体型号与 adapter、densification 细则、训练资源与性能指标、输出文件规范、配置系统与版本 pin 等）均在相应章节标注，并在“未决事项”汇总。


