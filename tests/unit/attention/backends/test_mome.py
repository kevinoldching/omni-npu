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

    # ---- Tests for _update_cache_indices_for_flashcomm2 ----

    def test_update_cache_indices_for_flashcomm2_shape_and_values(self):
        """
        _update_cache_indices_for_flashcomm2 should produce cache_indices_rearranged
        of shape (bsz * state_len * rearrange_ratio, 2) where:
          - column 0 broadcasts the per-request cache index
          - column 1 is arange(state_len * rearrange_ratio) tiled per request
        """
        b = mome_mod.NPUMomeAttentionMetadataBuilder.__new__(
            mome_mod.NPUMomeAttentionMetadataBuilder
        )
        b.state_len = 3  # e.g. kernel_width - 1 + num_spec = 2 + 1

        fc2_metadata = SimpleNamespace(rearrange_ratio=None, cache_indices_rearranged=None)
        cache_indices = torch.tensor([10, 20, 30], dtype=torch.int32)  # bsz=3

        b._update_cache_indices_for_flashcomm2(fc2_metadata, cache_indices)

        rearrange_ratio = 4
        bsz = 3
        state_len = 3
        expected_shape = (bsz * state_len * rearrange_ratio, 2)
        self.assertEqual(fc2_metadata.cache_indices_rearranged.shape, expected_shape)
        self.assertEqual(fc2_metadata.rearrange_ratio, rearrange_ratio)

        # Verify column 0: each block of state_len*rearrange_ratio rows has the same cache index
        col0 = fc2_metadata.cache_indices_rearranged[:, 0].view(bsz, -1)
        for i, idx in enumerate([10, 20, 30]):
            self.assertTrue(torch.all(col0[i] == idx))

        # Verify column 1: repeats arange(state_len * rearrange_ratio) for each request
        col1 = fc2_metadata.cache_indices_rearranged[:, 1].view(bsz, -1)
        expected_col1 = torch.arange(state_len * rearrange_ratio, dtype=torch.int32)
        for i in range(bsz):
            self.assertTrue(torch.equal(col1[i], expected_col1))

    # ---- Tests for _build_for_flashcomm2 ----

    def _make_builder_for_flashcomm2(self, state_len=3):
        """Helper to create a builder with minimal attributes for _build_for_flashcomm2."""
        b = mome_mod.NPUMomeAttentionMetadataBuilder.__new__(
            mome_mod.NPUMomeAttentionMetadataBuilder
        )
        b.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=False),
        )
        b.state_len = state_len
        return b

    def _make_common_for_flashcomm2(self, query_start_loc, seq_lens, num_reqs):
        """Helper to build a CommonAttentionMetadata-like namespace for flashcomm2 tests."""
        qsl = torch.tensor(query_start_loc, dtype=torch.int32)
        common = SimpleNamespace(
            num_reqs=num_reqs,
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            num_computed_tokens_cpu=torch.zeros(num_reqs, dtype=torch.int32),
        )
        return common

    @patch("omni_npu.attention.backends.mome.get_tp_group")
    def test_build_for_flashcomm2_single_rank(self, mock_get_tp_group):
        """With tp_size=1, all tokens go to rank 0."""
        mock_tp = MagicMock()
        mock_tp.world_size = 1
        mock_tp.rank_in_group = 0
        mock_get_tp_group.return_value = mock_tp

        b = self._make_builder_for_flashcomm2(state_len=3)
        # 2 requests: 3 tokens and 2 tokens = 5 total tokens
        common = self._make_common_for_flashcomm2(
            query_start_loc=[0, 3, 5], seq_lens=[3, 2], num_reqs=2,
        )
        cache_indices = torch.tensor([100, 200], dtype=torch.int32)

        result = b._build_for_flashcomm2(common, cache_indices)

        self.assertEqual(result.padded_local_size, 5)
        self.assertEqual(result.local_size, [5])
        self.assertEqual(result.token_range, [[0, 5]])
        self.assertEqual(result.req_idx_start, [0])
        self.assertEqual(result.req_idx_end, [2])
        self.assertEqual(result.max_local_reqs, 2)
        # qsl_local should match original qsl
        self.assertTrue(torch.equal(
            result.qsl_local, torch.tensor([0, 3, 5], dtype=torch.int32)
        ))
        # cache_indices_rearranged should be populated
        self.assertIsNotNone(result.cache_indices_rearranged)

    @patch("omni_npu.attention.backends.mome.get_tp_group")
    def test_build_for_flashcomm2_two_ranks_even_split(self, mock_get_tp_group):
        """
        With tp_size=2 and 4 tokens from a single request,
        tokens split evenly: rank 0 gets [0,2), rank 1 gets [2,4).
        """
        mock_tp = MagicMock()
        mock_tp.world_size = 2
        mock_tp.rank_in_group = 0
        mock_get_tp_group.return_value = mock_tp

        b = self._make_builder_for_flashcomm2(state_len=3)
        # 1 request with 4 tokens
        common = self._make_common_for_flashcomm2(
            query_start_loc=[0, 4], seq_lens=[4], num_reqs=1,
        )
        cache_indices = torch.tensor([50], dtype=torch.int32)

        result = b._build_for_flashcomm2(common, cache_indices)

        self.assertEqual(result.padded_local_size, 2)
        self.assertEqual(result.local_size, [2, 2])
        self.assertEqual(result.token_range, [[0, 2], [2, 4]])
        # rank 0 owns the single request (it spans both ranks)
        self.assertEqual(result.req_idx_start[0], 0)
        self.assertEqual(result.req_idx_end[0], 1)
        # qsl_local for rank 0 should be [0, 2]
        self.assertTrue(torch.equal(
            result.qsl_local, torch.tensor([0, 2], dtype=torch.int32)
        ))
