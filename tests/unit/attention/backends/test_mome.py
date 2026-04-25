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
            query_start_loc=torch.tensor([0, 1, 1], dtype=torch.int32),
            seq_lens=torch.tensor([1, 0], dtype=torch.int32),
            block_table_tensor=torch.tensor([[42], [43]], dtype=torch.int32),
            max_query_len=1,
        )

        def _compute_num_computed_tokens():
            q_lens = common.query_start_loc[1:] - common.query_start_loc[:-1]
            return common.seq_lens - q_lens

        common.compute_num_computed_tokens = _compute_num_computed_tokens

        with patch.object(
            mome_mod,
            "split_decodes_and_prefills",
            return_value=(2, 0, 2, 0),
        ):
            out = b.build(0, common, fast_build=False)

        self.assertEqual(int(out.cache_indices[0].item()), 42)
        self.assertEqual(int(out.cache_indices[1].item()), int(PAD_SLOT_ID))

    def test_update_block_table_prefix_caching_full_cudagraph_copies_block_indices(self):
        b = mome_mod.NPUMomeAttentionMetadataBuilder.__new__(
            mome_mod.NPUMomeAttentionMetadataBuilder
        )
        b.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        )
        b.compilation_config = SimpleNamespace(
            cudagraph_mode=MagicMock(
                has_full_cudagraphs=MagicMock(return_value=True)
            ),
        )
        b.decode_cudagraph_max_bs = 8
        b.cache_indices_tensor = torch.full((8, 4), -1, dtype=torch.int32)
        b.num_computed_tokens = torch.full((8,), -1, dtype=torch.int32)
        b.num_accepted_tokens = torch.full((8,), -1, dtype=torch.int32)
        b.block_idx_last_computed_token = torch.full((8,), -1, dtype=torch.int32)
        b.block_idx_first_scheduled_token = torch.full((8,), -1, dtype=torch.int32)
        b.block_idx_last_scheduled_token = torch.full((8,), -1, dtype=torch.int32)

        decode_meta = SimpleNamespace(
            cache_indices=torch.tensor([[99, 99, 99, 99], [88, 88, 88, 88]], dtype=torch.int32),
            num_computed_tokens=torch.tensor([9, 9], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([7, 7], dtype=torch.int32),
            block_idx_last_computed_token=torch.tensor([5, 5], dtype=torch.int32),
            block_idx_first_scheduled_token=torch.tensor([6, 6], dtype=torch.int32),
            block_idx_last_scheduled_token=torch.tensor([7, 7], dtype=torch.int32),
        )
        metadata = SimpleNamespace(
            num_prefills=0,
            num_decodes=2,
            cache_indices=torch.tensor([[99, 99, 99, 99], [88, 88, 88, 88]], dtype=torch.int32),
            num_computed_tokens=torch.tensor([9, 9], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([7, 7], dtype=torch.int32),
            block_idx_last_computed_token=torch.tensor([0, 1], dtype=torch.int32),
            block_idx_first_scheduled_token=torch.tensor([2, 3], dtype=torch.int32),
            block_idx_last_scheduled_token=torch.tensor([4, 5], dtype=torch.int32),
            prefill=None,
            decode=decode_meta,
        )
        blk_table = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32)

        out = b.update_block_table(metadata, blk_table, slot_mapping=torch.empty(0, dtype=torch.int32))

        self.assertTrue(torch.equal(out.cache_indices, blk_table))
        self.assertTrue(torch.equal(b.cache_indices_tensor[:2], blk_table))

        self.assertTrue(torch.equal(out.block_idx_last_computed_token, torch.tensor([0, 1], dtype=torch.int32)))
        self.assertTrue(torch.equal(out.block_idx_first_scheduled_token, torch.tensor([2, 3], dtype=torch.int32)))
        self.assertTrue(torch.equal(out.block_idx_last_scheduled_token, torch.tensor([4, 5], dtype=torch.int32)))

        self.assertEqual(
            out.block_idx_last_computed_token.storage().data_ptr(),
            b.block_idx_last_computed_token.storage().data_ptr(),
        )
        self.assertEqual(
            out.block_idx_first_scheduled_token.storage().data_ptr(),
            b.block_idx_first_scheduled_token.storage().data_ptr(),
        )
        self.assertEqual(
            out.block_idx_last_scheduled_token.storage().data_ptr(),
            b.block_idx_last_scheduled_token.storage().data_ptr(),
        )

        self.assertTrue(torch.equal(out.decode.cache_indices, blk_table))
        self.assertTrue(torch.equal(out.decode.block_idx_last_computed_token, torch.tensor([0, 1], dtype=torch.int32)))
        self.assertTrue(torch.equal(out.decode.block_idx_first_scheduled_token, torch.tensor([2, 3], dtype=torch.int32)))
        self.assertTrue(torch.equal(out.decode.block_idx_last_scheduled_token, torch.tensor([4, 5], dtype=torch.int32)))
