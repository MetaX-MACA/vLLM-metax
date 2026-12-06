# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch

_all_gather_single = getattr(torch.distributed, "all_gather_single", None)
if _all_gather_single is not None:
    torch.distributed.all_gather_into_tensor = _all_gather_single
