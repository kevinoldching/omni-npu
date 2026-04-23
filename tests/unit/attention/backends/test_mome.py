# SPDX-License-Identifier: MIT
# Covers NPUMomeAttentionMetadataBuilder.build non-prefix-cache path (seq diff + masked_fill).
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import omni_npu.attention.backends.mome as mome_mod
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


class TestNPUMomeAttentionMetadataBuilder(unittest.TestCase):
    def test_build_masks_zero_len_slots_when_prefix_caching_disabled(self):
        """
        When enable_prefix_caching is False, cache_indices come from block_table[:, 0];
        zero-length query segments get PAD_SLOT_ID (mome.py ~255-256).
        """
        b = mome_mod.NPUMomeAttentionMetadataBuilder.__new__(
            mome_mod.NPUMomeAttentionMetadataBuilder
        )
        b.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            model_config=SimpleNamespace(max_model_len=4096),
            scheduler_config=SimpleNamespace(max_num_seqs=16),
            speculative_config=None,
        )
        b.compilation_config = SimpleNamespace(
            max_cudagraph_capture_size=None,
            cudagraph_mode=MagicMock(
                has_full_cudagraphs=MagicMock(return_value=False)
            ),
        )
        b.mome_block_size = 16
        b.reorder_batch_threshold = 1
        b.num_spec = 0
        b.use_spec_decode = False
        b.decode_cudagraph_max_bs = 16
        b.kv_cache_spec = MagicMock(block_size=16)
        b.cache_indices_tensor = torch.zeros(16, dtype=torch.int32)
        b.num_computed_tokens = torch.zeros(16, dtype=torch.int32)
        b.num_accepted_tokens = torch.zeros(16, dtype=torch.int32)
        b.block_idx_last_computed_token = None
        b.block_idx_first_scheduled_token = None
        b.block_idx_last_scheduled_token = None

        # Two decode rows; first request has 0 new tokens (diff segment 0)
        common = SimpleNamespace(
            num_reqs=2,
            query_start_loc=torch.tensor([0, 0, 1], dtype=torch.int32),
            block_table_tensor=torch.tensor([[42], [43]], dtype=torch.int32),
            max_query_len=1,
        )
        common.compute_num_computed_tokens = lambda: torch.tensor(
            [0, 0, 0], dtype=torch.int32
        )
        common.seq_lens = torch.tensor([1, 0], dtype=torch.int32)

        with patch.object(
            mome_mod,
            "split_decodes_and_prefills",
            return_value=(2, 0, 2, 0),
        ):
            out = b.build(0, common, fast_build=False)

        self.assertEqual(int(out.cache_indices[0].item()), int(PAD_SLOT_ID))
        self.assertEqual(int(out.cache_indices[1].item()), 43)
