/*!
**************************************************************************************************
* Based on Deformable DETR.
* Copyright (c) 2020 SenseTime. All rights reserved.
* Licensed under Apache 2.0. See third_party/Apache-2.0.txt.
**************************************************************************************************
* Adapted from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0.
**************************************************************************************************
*/

#pragma once

#include "cuda/ms_deform_attn_cuda.h"


at::Tensor
ms_deform_attn_forward(
    const at::Tensor &value, 
    const at::Tensor &spatial_shapes,
    const at::Tensor &level_start_index,
    const at::Tensor &sampling_loc,
    const at::Tensor &attn_weight,
    const int im2col_step)
{
    TORCH_CHECK(value.is_cuda(), "Not implemented on the CPU");
    return ms_deform_attn_cuda_forward(
        value, spatial_shapes, level_start_index, sampling_loc, attn_weight, im2col_step);
}

std::vector<at::Tensor>
ms_deform_attn_backward(
    const at::Tensor &value, 
    const at::Tensor &spatial_shapes,
    const at::Tensor &level_start_index,
    const at::Tensor &sampling_loc,
    const at::Tensor &attn_weight,
    const at::Tensor &grad_output,
    const int im2col_step)
{
    TORCH_CHECK(value.is_cuda(), "Not implemented on the CPU");
    return ms_deform_attn_cuda_backward(
        value, spatial_shapes, level_start_index, sampling_loc, attn_weight, grad_output, im2col_step);
}

