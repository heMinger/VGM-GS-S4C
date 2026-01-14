#!/usr/bin/env python3
"""诊断 CUDA 架构检测问题"""
import os
import sys

print("=" * 60)
print("CUDA 架构诊断")
print("=" * 60)

# 1. 检查环境变量
print("\n1. 环境变量:")
print(f"   TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST', 'NOT SET')}")

# 2. 检查 PyTorch
try:
    import torch
    print(f"\n2. PyTorch 信息:")
    print(f"   Version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            cap = torch.cuda.get_device_capability(i)
            print(f"      Compute capability: {cap[0]}.{cap[1]} (arch {cap[0]}{cap[1]})")
    
    # 3. 检查 PyTorch 的 CUDA 架构检测
    print(f"\n3. PyTorch CUDA 架构检测:")
    try:
        from torch.utils.cpp_extension import _get_cuda_arch_flags
        # 确保环境变量设置
        if 'TORCH_CUDA_ARCH_LIST' not in os.environ:
            os.environ['TORCH_CUDA_ARCH_LIST'] = '8.9'
            print(f"   设置 TORCH_CUDA_ARCH_LIST=8.9")
        
        print(f"   TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST')}")
        flags = _get_cuda_arch_flags()
        print(f"   CUDA arch flags: {flags}")
    except Exception as e:
        print(f"   错误: {e}")
        import traceback
        traceback.print_exc()
        
except ImportError:
    print("\n2. PyTorch 未安装或无法导入")

print("\n" + "=" * 60)

