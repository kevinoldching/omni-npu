# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from omni_npu.layers.utils import SPManager


def _make_sp_group(world_size: int, rank: int):
    """Minimal mock GroupCoordinator for SPManager (no distributed needed)."""
    sg = SimpleNamespace()
    sg.world_size = world_size
    sg.rank_in_group = rank
    sg.all_gather = MagicMock(
        side_effect=lambda x, dim=0: torch.cat([x] * world_size, dim=dim)
    )
    return sg


class TestSPManagerInit(unittest.TestCase):

    def test_sp_len_exact(self):
        """tok divisible by sp_size -> sp_len == tok // sp_size."""
        m = SPManager(tok=12, sp_group=_make_sp_group(4, 0))
        self.assertEqual(m.sp_len, 3)
        self.assertEqual(m.tok, 12)
        self.assertEqual(m.sp_size, 4)

    def test_sp_len_ceil(self):
        """tok not divisible -> sp_len == ceil(tok / sp_size)."""
        m = SPManager(tok=10, sp_group=_make_sp_group(4, 0))
        self.assertEqual(m.sp_len, 3)  # ceil(10/4)

    def test_sp_len_single_rank(self):
        m = SPManager(tok=7, sp_group=_make_sp_group(1, 0))
        self.assertEqual(m.sp_len, 7)

    def test_rank_stored(self):
        m = SPManager(tok=8, sp_group=_make_sp_group(4, 3))
        self.assertEqual(m.sp_rank, 3)


class TestSPManagerAlignTokens(unittest.TestCase):

    def test_already_aligned_is_noop(self):
        """When tok divisible by sp_size, align_tokens returns the same tensor."""
        m = SPManager(tok=12, sp_group=_make_sp_group(4, 0))
        x = torch.arange(12, dtype=torch.float32).unsqueeze(1)
        out = m.align_tokens(x)
        self.assertTrue(torch.equal(out, x))

    def test_pads_to_multiple(self):
        """Unaligned: output size == ceil(tok/sp_size)*sp_size, tail is zeros."""
        m = SPManager(tok=10, sp_group=_make_sp_group(4, 0))
        x = torch.ones(10, 3, dtype=torch.float32)
        out = m.align_tokens(x)
        self.assertEqual(out.size(0), 12)  # ceil(10/4)*4
        self.assertTrue(torch.equal(out[:10], x))
        self.assertTrue(torch.equal(out[10:], torch.zeros(2, 3)))

    def test_non_divisible_3ranks(self):
        m = SPManager(tok=7, sp_group=_make_sp_group(3, 0))
        x = torch.randn(7, 16)
        out = m.align_tokens(x)
        self.assertEqual(out.size(0), 9)  # ceil(7/3)*3

    def test_extra_dims_preserved(self):
        m = SPManager(tok=5, sp_group=_make_sp_group(2, 0))
        x = torch.randn(5, 8, 4)
        out = m.align_tokens(x)
        self.assertEqual(out.shape, (6, 8, 4))
        self.assertTrue(torch.equal(out[:5], x))


class TestSPManagerSliceTokens(unittest.TestCase):

    def _all_rank_slices(self, tok, sp_size):
        """Verify every token is covered exactly once across all ranks."""
        x = torch.arange(tok, dtype=torch.float32)
        sp_len = -(-tok // sp_size)
        seen = torch.zeros(tok)
        for rank in range(sp_size):
            m = SPManager(tok=tok, sp_group=_make_sp_group(sp_size, rank))
            self.assertEqual(m.sp_len, sp_len)
            sliced = m.slice_tokens(x)
            self.assertEqual(sliced.size(0), sp_len)
            a = min(tok, rank * sp_len)
            b = min(tok, a + sp_len)
            seen[a:b] += 1
        self.assertTrue(torch.all(seen == 1).item())

    def test_exact_divisible(self):
        self._all_rank_slices(12, 4)

    def test_not_divisible(self):
        self._all_rank_slices(10, 4)

    def test_not_divisible_3ranks(self):
        self._all_rank_slices(7, 3)

    def test_last_rank_padding(self):
        """tok=10, sp=4: rank 3 gets 1 real token + 2 zero-padded."""
        m = SPManager(tok=10, sp_group=_make_sp_group(4, 3))
        x = torch.arange(10, dtype=torch.float32)
        sliced = m.slice_tokens(x)
        self.assertEqual(sliced.size(0), 3)
        self.assertAlmostEqual(sliced[0].item(), 9.0)
        self.assertAlmostEqual(sliced[1].item(), 0.0)  # pad
        self.assertAlmostEqual(sliced[2].item(), 0.0)  # pad

    def test_single_rank_returns_all(self):
        m = SPManager(tok=5, sp_group=_make_sp_group(1, 0))
        x = torch.arange(5, dtype=torch.float32)
        self.assertTrue(torch.equal(m.slice_tokens(x), x))

    def test_slice_preserves_extra_dims(self):
        m = SPManager(tok=6, sp_group=_make_sp_group(3, 1))
        x = torch.randn(6, 8)
        sliced = m.slice_tokens(x)
        self.assertEqual(sliced.shape, (2, 8))
        self.assertTrue(torch.equal(sliced, x[2:4]))


class TestSPManagerAgTokens(unittest.TestCase):

    def test_ag_tokens_trims_to_tok(self):
        """all_gather returns sp_size*sp_len; ag_tokens trims to tok."""
        sp_size, tok = 4, 10
        sp_len = -(-tok // sp_size)  # 3
        sg = _make_sp_group(sp_size, 0)
        m = SPManager(tok=tok, sp_group=sg)

        x = torch.arange(sp_len, dtype=torch.float32)
        out = m.ag_tokens(x)
        self.assertEqual(out.size(0), tok)
        sg.all_gather.assert_called_once_with(x, dim=0)

    def test_ag_tokens_exact_no_trim(self):
        """When tok divisible, no trimming occurs."""
        sp_size, tok = 4, 12
        sp_len = tok // sp_size  # 3
        sg = _make_sp_group(sp_size, 0)
        m = SPManager(tok=tok, sp_group=sg)
        x = torch.ones(sp_len)
        out = m.ag_tokens(x)
        self.assertEqual(out.size(0), tok)

    def test_ag_tokens_padded_trims_to_tok(self):
        """ag_tokens_padded has same trimming behaviour as ag_tokens."""
        sp_size, tok = 2, 5
        sp_len = -(-tok // sp_size)  # 3
        sg = _make_sp_group(sp_size, 0)
        m = SPManager(tok=tok, sp_group=sg)
        x = torch.ones(sp_len)
        out = m.ag_tokens_padded(x)
        self.assertEqual(out.size(0), tok)


if __name__ == "__main__":
    import sys
    sys.exit(unittest.main())
