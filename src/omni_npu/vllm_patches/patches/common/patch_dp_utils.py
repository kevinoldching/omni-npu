# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch

from vllm.v1.worker import dp_utils
from vllm.config import ParallelConfig
from vllm.logger import init_logger

logger = init_logger(__name__)

from omni_npu.vllm_patches.core import VLLMPatch, register_patch

@register_patch("DPUtilsPatch", dp_utils)
class DPUtilsPatch(VLLMPatch):
    _attr_names_to_apply = ["_synchronize_dp_ranks"]

    @staticmethod
    def _synchronize_dp_ranks(
        num_tokens_unpadded: int,
        num_tokens_padded: int,
        should_attempt_ubatching: bool,
        cudagraph_mode: int,
        parallel_config: ParallelConfig,
    ) -> tuple[bool, torch.Tensor | None, int]:
        """
        1. Decides if each DP rank is going to microbatch. Either all ranks
        run with microbatching or none of them do.

        2. Determines the total number of tokens that each rank will run.
        When running microbatched or if cudagraph is enabled (synced across ranks),
        all ranks will be padded out so that they run with the same number of tokens.

        3. Synchronizes cudagraph_mode across ranks by taking the minimum.

        Returns: tuple[
            should_ubatch: Are all DP ranks going to microbatch
            num_tokens_after_padding: A tensor containing the total number of
            tokens per-microbatch for each DP rank including any DP padding.
            synced_cudagraph_mode: The synchronized cudagraph mode (min across ranks)
        ]

        """
        assert num_tokens_padded >= num_tokens_unpadded

        # Coordinate between the DP ranks via an All Reduce
        # to determine the total number of tokens that each rank
        # will run and if we are using ubatching or not.
        tensor = dp_utils._run_ar(
            should_ubatch=should_attempt_ubatching,
            orig_num_tokens_per_ubatch=num_tokens_unpadded,
            padded_num_tokens_per_ubatch=num_tokens_padded,
            cudagraph_mode=cudagraph_mode,
            parallel_config=parallel_config,
        )

        # Synchronize cudagraph_mode across ranks first (take min).
        # This is needed before DP padding decision since we use the synced
        # cudagraph mode to determine whether DP padding is needed.
        synced_cudagraph_mode = dp_utils._post_process_cudagraph_mode(tensor)

        # Check conditions for microbatching
        should_ubatch = dp_utils._post_process_ubatch(tensor, parallel_config.num_ubatches)

        # DP padding is needed when cudagraph is enabled (synced across ranks)
        # or when ubatching/DBO is active (ubatching requires uniform batch
        # sizes across DP ranks currently).
        # Use the synced runtime cudagraph mode rather than the compilation config
        # so we can avoid padding when cudagraph is not enabled for this step.
        should_dp_pad = synced_cudagraph_mode != 0 or should_ubatch or parallel_config.enable_expert_parallel

        # Pad all DP ranks up to the maximum token count across ranks if
        # should_dp_pad is True
        num_tokens_after_padding = dp_utils._post_process_dp_padding(
            tensor,
            should_dp_pad,
        )

        return should_ubatch, num_tokens_after_padding, synced_cudagraph_mode
