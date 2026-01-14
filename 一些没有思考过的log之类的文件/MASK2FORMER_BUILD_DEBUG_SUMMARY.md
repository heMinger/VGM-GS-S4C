# Mask2Former CUDA Extension Build 问题调试总结

## 日期: 2026-01-10

## 问题描述
在 `vgm-gs-s4c` conda 环境中编译 Mask2Former 的 MultiScaleDeformableAttention CUDA 扩展时遇到多个错误。

## 调试过程与发现的问题

### 1. CUDA_HOME 未设置
**错误信息:**
```
OSError: CUDA_HOME environment variable is not set. Please set it to your CUDA install root.
```

**原因:** PyTorch 无法自动检测 CUDA 安装路径。

**解决方案:** 设置 `CUDA_HOME=/home/lmh/anaconda3/envs/vgm-gs-s4c`

---

### 2. PyTorch CUDA 不可用
**发现:**
```python
torch.cuda.is_available() = False
torch.version.cuda = None
torch.cuda._is_compiled() = False
```

**原因:** 原有 PyTorch 安装损坏，缺少多个依赖库:
- liblapack.so.3, libcblas.so.3, libblas.so.3
- libsleef.so.3, libomp.so
- libprotobuf.so.29.3.0
- 多个 libabsl 库

**解决方案:** 重新安装 PyTorch:
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**结果:**
```python
torch.cuda.is_available() = True
torch.version.cuda = 12.1
torch.cuda.device_count() = 1
```

---

### 3. CUDA 版本不匹配
**错误信息:**
```
RuntimeError: The detected CUDA version (13.1) mismatches the version that was used to compile PyTorch (12.1).
```

**原因:** Conda 环境安装了 CUDA 13.1 toolkit，但 PyTorch 需要 CUDA 12.1。

**解决方案:**
```bash
conda install -y cuda-nvcc=12.1 cuda-cudart=12.1 cuda-toolkit=12.1 -c nvidia --force-reinstall
```

**验证:**
```bash
nvcc --version
# Cuda compilation tools, release 12.1, V12.1.105
```

---

### 4. GPU 架构未知
**错误信息:**
```
ValueError: Unknown CUDA arch (10.0) or GPU not supported
```

**原因:** RTX 5880 Ada 的 compute capability 是 8.9，但某些检测逻辑返回了错误的 10.0。

**解决方案:** 显式设置 CUDA 架构:
```bash
export TORCH_CUDA_ARCH_LIST="8.9"
```

---

### 5. GCC 版本过高
**错误信息:**
```
error: #error -- unsupported GNU version! gcc versions later than 12 are not supported!
```

**原因:** Conda 环境的 GCC 是 15.2.0，CUDA 12.1 只支持 GCC ≤ 12。

**解决方案:**
```bash
conda install -y gxx_linux-64=12.4 gcc_linux-64=12.4 -c conda-forge
```

**验证:**
```bash
x86_64-conda-linux-gnu-cc --version
# x86_64-conda-linux-gnu-cc (conda-forge gcc 12.4.0-2) 12.4.0
```

---

### 6. 缺少 CUDA 头文件 (nv/target)
**错误信息:**
```
fatal error: nv/target: No such file or directory
```

**原因:** CUDA CCCL 头文件不在默认 include 路径中。

**解决方案:** 修改 `setup.py` 添加 include 路径:
```python
cuda_targets_include = os.path.join(CUDA_HOME, "targets", "x86_64-linux", "include")
```

---

### 7. 缺少 thrust/complex.h
**错误信息:**
```
fatal error: thrust/complex.h: No such file or directory
```

**原因:** Thrust 库在 CCCL 子目录中。

**解决方案:** 添加 CCCL 目录到 include 路径:
```python
cuda_cccl_include = os.path.join(cuda_targets_include, "cccl")
```

---

### 8. CCCL 头文件版本不匹配 (已解决)
**错误信息:**
```
error: #error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"
```

**原因:** `cuda-cccl_linux-64` 包是 13.1.78 版本，与 CUDA 12.1 编译器不兼容。

**解决方案:** 
1. 降级 `cuda-cccl` 到 12.1:
```bash
conda install -y cuda-cccl=12.1 -c nvidia
```

2. 修改 setup.py **不包含 CCCL 子目录**:
```python
# 只添加 targets include，不添加 cccl 子目录
cuda_targets_include = os.path.join(CUDA_HOME, "targets", "x86_64-linux", "include")
if os.path.exists(cuda_targets_include):
    include_dirs.append(cuda_targets_include)
    extra_compile_args["nvcc"].append(f"-I{cuda_targets_include}")
```

---

## ✅ 最终解决 - 编译成功!

**编译命令:**
```bash
cd /home/lmh/Mask2Former/mask2former/modeling/pixel_decoder/ops
rm -rf build
CUDA_HOME=/home/lmh/anaconda3/envs/vgm-gs-s4c TORCH_CUDA_ARCH_LIST="8.9" python setup.py build install
```

**验证:**
```python
import torch
import MultiScaleDeformableAttention
print('MultiScaleDeformableAttention imported successfully!')
```

---

## 最终环境状态

| 组件 | 版本 | 状态 |
|------|------|------|
| NVIDIA Driver | 580.95.05 | ✅ |
| Driver CUDA | 13.0 | ✅ |
| GPU | RTX 5880 Ada (sm_89) | ✅ |
| PyTorch | 2.3.1+cu121 | ✅ |
| PyTorch CUDA | 12.1 | ✅ |
| nvcc (conda) | 12.1.105 | ✅ |
| GCC (conda) | 12.4.0 | ✅ |
| cuda-cccl | 12.1.109 | ✅ |
| MultiScaleDeformableAttention | 1.0 | ✅ 已安装 |

---

## 后续问题: detectron2 编译失败

编译完 MultiScaleDeformableAttention 后，发现 detectron2 也需要重新编译，但遇到了 CUDA 头文件版本冲突:

**错误信息:**
```
cublas_api.h: error: identifier "cudaEmulationSpecialValuesSupport" is undefined
cusolverDn.h: error: identifier "cudaEmulationStrategy_t" is undefined
```

**原因:** Conda 环境中的 CUDA 头文件来自不同版本的混合安装，导致符号定义不一致。

---

## 替代方案

### 方案 1: 使用 Hugging Face Transformers 的 Mask2Former (推荐)

不依赖 detectron2，直接使用 Hugging Face 实现:

```python
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
from PIL import Image

processor = Mask2FormerImageProcessor.from_pretrained(
    "facebook/mask2former-swin-large-cityscapes-semantic"
)
model = Mask2FormerForUniversalSegmentation.from_pretrained(
    "facebook/mask2former-swin-large-cityscapes-semantic"
)

image = Image.open("path/to/image.png")
inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs.to("cuda"))
# outputs.class_queries_logits -> (batch, queries, num_classes)
# outputs.masks_queries_logits -> (batch, queries, H, W)
```

安装:
```bash
pip install transformers
```

### 方案 2: 创建全新的 conda 环境

使用严格版本控制创建干净环境:

```bash
conda create -n mask2former python=3.10
conda activate mask2former
# 只安装 PyTorch pip 版本，不安装 conda CUDA toolkit
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
# 安装预编译的 detectron2
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.3/index.html
```

### 方案 3: 使用 Docker 容器

使用 NVIDIA NGC 提供的预配置容器:

```bash
docker pull nvcr.io/nvidia/pytorch:23.10-py3
docker run --gpus all -it -v /home/lmh:/home/lmh nvcr.io/nvidia/pytorch:23.10-py3
```

---

## 已修改的文件

1. `/home/lmh/Mask2Former/mask2former/modeling/pixel_decoder/ops/setup.py`
   - 添加了 CUDA targets include 路径（用于解决 nv/target 头文件缺失问题）

---

## 完整的构建命令 (仅 MultiScaleDeformableAttention)

```bash
cd /home/lmh/Mask2Former/mask2former/modeling/pixel_decoder/ops
rm -rf build
export CUDA_HOME=/home/lmh/anaconda3/envs/vgm-gs-s4c
export TORCH_CUDA_ARCH_LIST="8.9"
python setup.py build install
```

---

## 验证命令

```python
import torch
import MultiScaleDeformableAttention
print('MultiScaleDeformableAttention imported successfully!')
# 输出: MultiScaleDeformableAttention imported successfully!
```

---

## 相关参考

- KITTI-360 数据路径: `/home/lmh/KITTI-mini`
- Mask2Former 检查点: `/home/lmh/Mask2Former/ckpt/Swin-L.pkl`
- 项目目标: 生成原始分辨率的 Cityscapes 19 类语义伪标签
- Hugging Face Mask2Former: https://huggingface.co/facebook/mask2former-swin-large-cityscapes-semantic

