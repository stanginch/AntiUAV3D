# Based on Deformable DETR.
# Copyright (c) 2020 SenseTime. All rights reserved.
# Licensed under Apache 2.0. See third_party/Apache-2.0.txt.
# Adapted from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0.

from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


def get_extensions():
    if not torch.cuda.is_available() or CUDA_HOME is None:
        raise RuntimeError("构建可变形注意力扩展需要 CUDA 环境。")

    source_dir = Path(__file__).resolve().parent / "src"
    sources = [source_dir / "vision.cpp", source_dir / "cuda" / "ms_deform_attn_cuda.cu"]
    return [CUDAExtension(
        "MultiScaleDeformableAttention",
        [str(source) for source in sources],
        include_dirs=[str(source_dir)],
        extra_compile_args={"nvcc": [
            "-DCUDA_HAS_FP16=1",
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]},
    )]


setup(
    name="MultiScaleDeformableAttention",
    version="1.0",
    author="Weijie Su",
    url="https://github.com/fundamentalvision/Deformable-DETR",
    description="PyTorch Wrapper for CUDA Functions of Multi-Scale Deformable Attention",
    ext_modules=get_extensions(),
    cmdclass={"build_ext": BuildExtension},
)
