# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch


def named_stream(name):
    if name == "current":
        return torch.npu.current_stream()
    if not hasattr(named_stream, name):
        setattr(named_stream, name, torch.npu.Stream())
    return getattr(named_stream, name)


from vllm.distributed import GroupCoordinator


class SPManager:

    def __init__(self, tok:int, sp_group: GroupCoordinator):
        self.sp_group = sp_group
        self.sp_size = sp_group.world_size
        self.sp_rank = sp_group.rank_in_group
        assert self.sp_size > 0
        self.tok = tok
        self.sp_len = -(-tok // self.sp_size)

    def align_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) > 0
        if x.size(0) % self.sp_size == 0:
            return x
        align = -(-x.size(0) // self.sp_size) * self.sp_size
        y = x.new_zeros(align, *x.shape[1:])
        y[:x.size(0)] = x
        return y

    def slice_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) == self.tok
        a = min(self.tok, self.sp_rank * self.sp_len)
        b = min(self.tok, a + self.sp_len)
        if b == a + self.sp_len:
            return x[a:b]
        y = x.new_zeros(self.sp_len, *x.shape[1:])
        if b > a:
            y[:b - a] = x[a:b]
        return y

    def ag_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) == self.sp_len
        return self.sp_group.all_gather(x, dim=0)[:self.tok]

    def ag_tokens_padded(self, x: torch.Tensor) -> torch.Tensor:
        """Like ag_tokens but tolerates padded input (x.size(0) >= sp_len)."""
        return self.sp_group.all_gather(x, dim=0)[:self.tok]
