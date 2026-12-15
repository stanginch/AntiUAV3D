/*!
**************************************************************************************************
* Based on Deformable DETR.
* Copyright (c) 2020 SenseTime. All rights reserved.
* Licensed under Apache 2.0. See third_party/Apache-2.0.txt.
**************************************************************************************************
* Adapted from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0.
**************************************************************************************************
*/

#include "ms_deform_attn.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ms_deform_attn_forward", &ms_deform_attn_forward, "ms_deform_attn_forward");
  m.def("ms_deform_attn_backward", &ms_deform_attn_backward, "ms_deform_attn_backward");
}
