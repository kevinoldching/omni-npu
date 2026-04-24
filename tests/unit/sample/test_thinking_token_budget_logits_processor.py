# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Unit tests for ThinkingTokenBudgetLogitsProcessor (aligned with v1 implementation)."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from omni_npu.v1.config import ReasoningConfig
from omni_npu.v1.sample.logits_processor import ThinkingTokenBudgetLogitsProcessor
from vllm.config import VllmConfig, SchedulerConfig
from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality


@dataclass
class ParamsWithArgs:
    extra_args: dict[str, Any] | None = None


def _make_processor(
        *,
        max_num_seqs: int = 4,
        think_start: list[int] | None = None,
        think_end: list[int] | None = None,
        reasoning_config: object | None = "default",
) -> ThinkingTokenBudgetLogitsProcessor:
    scheduler_config = MagicMock(spec=SchedulerConfig)
    scheduler_config.max_num_seqs = max_num_seqs

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.scheduler_config = scheduler_config
    if reasoning_config == "default":
        rc = MagicMock(spec=ReasoningConfig)
        rc.think_start_token_ids = think_start or [100]
        rc.think_end_token_ids = think_end or [200]
        vllm_config.reasoning_config = rc
    else:
        vllm_config.reasoning_config = reasoning_config

    device = torch.device("cpu")
    return ThinkingTokenBudgetLogitsProcessor(vllm_config, device, is_pin_memory=False)


class TestThinkingTokenBudgetLogitsProcessor(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = _make_processor()

    def test_is_argmax_invariant(self) -> None:
        self.assertFalse(self.processor.is_argmax_invariant())

    def test_find_last_sequence_index(self) -> None:
        self.assertEqual(
            ThinkingTokenBudgetLogitsProcessor._find_last_sequence_index(
                [1, 2, 3, 1, 2, 3, 4], [1, 2]
            ),
            3,
        )
        self.assertEqual(
            ThinkingTokenBudgetLogitsProcessor._find_last_sequence_index(
                [1, 2, 3], [9, 9]
            ),
            -1,
        )
        self.assertEqual(
            ThinkingTokenBudgetLogitsProcessor._find_last_sequence_index(
                [1, 2], []
            ),
            -1,
        )

    def test_init_state_entry_from_prompt_in_think(self) -> None:
        prompt_ids = [1, 2, 100, 3, 4]
        state = self.processor._init_state_entry(prompt_ids, thinking_token_budget=10)
        self.assertTrue(state["in_think"])
        self.assertEqual(state["think_count"], 2)
        self.assertFalse(state["in_end"])
        self.assertIs(state["prompt_tok_ids"], prompt_ids)
        self.assertEqual(state["check_count_down"], 10)

    def test_init_state_entry_think_closed_in_prompt(self) -> None:
        prompt_ids = [1, 100, 3, 200, 5]
        state = self.processor._init_state_entry(prompt_ids, thinking_token_budget=10)
        self.assertFalse(state["in_think"])
        self.assertEqual(state["think_count"], 0)

    def test_init_state_entry_no_prompt_tok_ids(self) -> None:
        state = self.processor._init_state_entry(None, thinking_token_budget=3)
        self.assertFalse(state["in_think"])
        self.assertEqual(state["check_count_down"], 3)
        self.assertIsNone(state["prompt_tok_ids"])

    def test_init_state_entry_budget_zero_while_in_think_sets_in_end(self) -> None:
        prompt_ids = [100, 1, 2]  # unclosed think after 100
        state = self.processor._init_state_entry(prompt_ids, thinking_token_budget=0)
        self.assertTrue(state["in_think"])
        self.assertTrue(state["in_end"])
        self.assertEqual(state["check_count_down"], 0)

    def test_update_think_state_countdown_short_circuit(self) -> None:
        state = {
            "in_think": True,
            "in_end": False,
            "check_count_down": 3,
            "output_tok_ids": [1, 2, 3],
            "prev_output_length": 0,
        }
        self.processor._update_think_state(state)
        self.assertEqual(state["check_count_down"], 2)
        # did not require new token parsing
        self.assertEqual(state.get("prev_output_length", 0), 0)

    def test_update_think_state_empty_output_returns(self) -> None:
        state = {
            "in_end": True,
            "in_think": False,
            "check_count_down": 0,
            "output_tok_ids": [],
            "prev_output_length": 0,
            "end_count": 0,
            "thinking_token_budget": 5,
        }
        self.processor._update_think_state(state)
        # still in_end; no new tokens
        self.assertTrue(state.get("in_end", False))
        self.assertEqual(state.get("end_count", 0), 0)

    def test_update_think_state_no_length_growth(self) -> None:
        state = {
            "in_think": True,
            "in_end": False,
            "think_count": 1,
            "thinking_token_budget": 5,
            "output_tok_ids": [1, 2, 3],
            "prev_output_length": 3,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertEqual(state["prev_output_length"], 3)

    def test_update_think_state_enters_in_end_when_budget_reached(self) -> None:
        # check_count_down must be 0 so this step parses new tokens; otherwise
        # the early countdown return skips output processing.
        state = {
            "in_think": True,
            "in_end": False,
            "think_count": 4,
            "thinking_token_budget": 5,
            "output_tok_ids": [10, 11, 12, 13, 14],
            "prev_output_length": 4,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertTrue(state["in_end"])
        self.assertFalse(state["in_think"])
        self.assertEqual(state["end_count"], 0)

    def test_update_think_state_recent_start_only(self) -> None:
        state = {
            "in_think": False,
            "in_end": False,
            "think_count": 0,
            "prev_output_length": 0,
            "output_tok_ids": [102, 103, 100],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertTrue(state["in_think"])
        self.assertEqual(state["think_count"], 0)

    def test_update_think_state_start_after_end_in_recent(self) -> None:
        # both markers present in recent; start after end -> re-enter think (inner branch)
        self.processor.think_start_token_ids = [100]
        self.processor.think_end_token_ids = [101]
        state = {
            "in_think": False,
            "in_end": False,
            "think_count": 0,
            "prev_output_length": 0,
            "output_tok_ids": [101, 104, 100],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertTrue(state["in_think"])
        # end at 0, start at 2: think_count = len - (2 + 1) = 0
        self.assertEqual(state["think_count"], 0)

    def test_update_think_state_start_before_end_in_recent(self) -> None:
        # recent: start ... end -> leave think
        self.processor.think_start_token_ids = [10]
        self.processor.think_end_token_ids = [20]
        state = {
            "in_think": True,
            "in_end": False,
            "think_count": 1,
            "prev_output_length": 0,
            "output_tok_ids": [10, 1, 2, 20, 3],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertFalse(state["in_think"])
        self.assertEqual(state["think_count"], 0)

    def test_update_think_state_recent_end_only(self) -> None:
        self.processor.think_start_token_ids = [10]
        self.processor.think_end_token_ids = [20]
        state = {
            "in_think": True,
            "in_end": False,
            "think_count": 2,
            "prev_output_length": 1,
            "output_tok_ids": [1, 20, 2],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertFalse(state["in_think"])

    def test_update_think_state_continues_in_think_increments_count(self) -> None:
        self.processor.think_start_token_ids = [10]
        self.processor.think_end_token_ids = [20]
        state = {
            "in_think": True,
            "in_end": False,
            "think_count": 1,
            "prev_output_length": 1,
            "output_tok_ids": [10, 1, 2, 3],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertTrue(state["in_think"])
        # new_tokens are [1,2,3] (length 3) after the initial think token
        self.assertEqual(state["think_count"], 4)

    def test_update_think_state_in_end_mode_exits_after_full_end_seq(self) -> None:
        proc = _make_processor(think_start=[10], think_end=[200, 201])
        state = {
            "in_think": False,
            "in_end": True,
            "end_count": 0,
            "prev_output_length": 5,
            "output_tok_ids": [1, 2, 3, 4, 5, 6],
            "thinking_token_budget": 7,
            "check_count_down": 0,
        }
        proc._update_think_state(state)
        self.assertTrue(state["in_end"])
        self.assertEqual(state["end_count"], 1)

        state["output_tok_ids"] = [1, 2, 3, 4, 5, 6, 7]
        state["prev_output_length"] = 6
        proc._update_think_state(state)
        self.assertFalse(state["in_end"])
        self.assertEqual(state["end_count"], 0)
        self.assertEqual(state["check_count_down"], 7)

    def test_update_think_state_in_end_mode_single_end_token(self) -> None:
        state = {
            "in_think": False,
            "in_end": True,
            "end_count": 0,
            "prev_output_length": 5,
            "output_tok_ids": [1, 2, 3, 4, 5, 6],
            "thinking_token_budget": 10,
            "check_count_down": 0,
        }
        self.processor._update_think_state(state)
        self.assertFalse(state["in_end"])
        self.assertEqual(state["end_count"], 0)

    def test_apply_unchanged_when_disabled(self) -> None:
        p = _make_processor(reasoning_config=None)
        p._state[0] = {"in_end": True, "end_count": 0}
        logits = torch.zeros((1, 100), dtype=torch.float32)
        out = p.apply(logits)
        self.assertIs(out, logits)
        self.assertEqual(out[0, 0].item(), 0.0)

    def test_apply_unchanged_when_no_state(self) -> None:
        self.processor._state = {}
        logits = torch.zeros((1, 50), dtype=torch.float32)
        out = self.processor.apply(logits)
        self.assertIs(out, logits)

    def test_apply_forces_end_token_logits(self) -> None:
        self.processor._state[0] = {
            "in_end": True,
            "end_count": 0,
            "output_tok_ids": [100, 1, 2, 3, 4, 5],
            "thinking_token_budget": 10,
            "prev_output_length": 6,
        }
        logits = torch.zeros((2, 1000), dtype=torch.float32)
        updated = self.processor.apply(logits)
        self.assertEqual(updated[0, 200].item(), 1e9)
        self.assertEqual(updated[1, 200].item(), 0.0)

    def test_apply_multi_token_end_uses_index_by_end_count(self) -> None:
        proc = _make_processor(think_start=[1], think_end=[300, 301])
        proc._state[0] = {
            "in_end": True,
            "end_count": 1,
            "output_tok_ids": [],
            "thinking_token_budget": 1,
        }
        logits = torch.zeros((1, 1000), dtype=torch.float32)
        out = proc.apply(logits)
        self.assertEqual(out[0, 301].item(), 1e9)
        self.assertEqual(out[0, 300].item(), 0.0)

    def test_apply_no_in_end_does_not_touch_logits(self) -> None:
        self.processor._state[0] = {
            "in_end": False,
            "in_think": True,
            "end_count": 0,
        }
        logits = torch.zeros((1, 100), dtype=torch.float32)
        out = self.processor.apply(logits)
        self.assertTrue(torch.all(out == 0))

    def test_apply_in_end_on_wrong_index_skips_logit_scatter(self) -> None:
        """Batch row i only consults _state[i]; extra keys do not get logits written."""
        self.processor._state[1] = {
            "in_end": True,
            "end_count": 0,
            "output_tok_ids": [],
            "thinking_token_budget": 1,
        }
        logits = torch.zeros((1, 200), dtype=torch.float32)
        out = self.processor.apply(logits)
        # has_active_thinking True, but no row index in range(batch_size) is in_end
        self.assertTrue(torch.all(out == 0))

    def test_update_state_skips_when_disabled(self) -> None:
        p = _make_processor(reasoning_config=None)
        bu = MagicMock()
        bu.added = [
            (0, ParamsWithArgs({"thinking_token_budget": 1}), [1, 2, 3], []),
        ]
        bu.removed = []
        bu.moved = []
        p._state[0] = {"dummy": 1}
        p.update_state(bu)
        # early return: added not applied
        self.assertEqual(p._state[0], {"dummy": 1})

    def test_update_state_batch_update_none_still_runs_state_updates(self) -> None:
        self.processor._state[0] = {
            "in_think": True,
            "in_end": False,
            "check_count_down": 2,
            "output_tok_ids": [],
        }
        self.processor.update_state(None)
        self.assertEqual(self.processor._state[0]["check_count_down"], 1)

    def test_update_state_add_with_budget(self) -> None:
        bu = MagicMock()
        bu.added = [
            (0, ParamsWithArgs({"thinking_token_budget": 10}), [1, 2, 100], [5, 5]),
        ]
        bu.removed = []
        bu.moved = []
        self.processor.update_state(bu)
        self.assertIn(0, self.processor._state)
        self.assertEqual(self.processor._state[0]["output_tok_ids"], [5, 5])
        self.assertTrue(self.processor._state[0]["in_think"])

    def test_update_state_add_without_extra_args_drops(self) -> None:
        self.processor._state[0] = {"keep": 1}
        p = ParamsWithArgs()
        p.extra_args = None
        bu = MagicMock()
        bu.added = [(0, p, None, [])]
        bu.removed = []
        bu.moved = []
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)

    def test_update_state_add_empty_extra_args_drops(self) -> None:
        self.processor._state[0] = {"keep": 1}
        bu = MagicMock()
        bu.added = [(0, ParamsWithArgs({}), [1, 2], [])]
        bu.removed = []
        bu.moved = []
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)

    def test_update_state_add_params_without_extra_args_attr_drops(self) -> None:
        self.processor._state[0] = {"keep": 1}
        bu = MagicMock()
        bu.added = [(0, object(), [1, 2], [])]
        bu.removed = []
        bu.moved = []
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)

    def test_update_state_add_missing_budget_key_drops(self) -> None:
        self.processor._state[0] = {"keep": 1}
        bu = MagicMock()
        bu.added = [
            (0, ParamsWithArgs({"other": 1}), [1, 2], []),
        ]
        bu.removed = []
        bu.moved = []
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)

    def test_update_state_removed(self) -> None:
        self.processor._state[0] = {"x": 1}
        bu = MagicMock()
        bu.added = []
        bu.removed = [0]
        bu.moved = []
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)

    def test_update_state_moved_unidirectional(self) -> None:
        self.processor._state[5] = {"data": "a"}
        bu = MagicMock()
        bu.added = []
        bu.removed = []
        bu.moved = [(5, 10, MoveDirectionality.UNIDIRECTIONAL)]
        self.processor.update_state(bu)
        self.assertNotIn(5, self.processor._state)
        self.assertEqual(self.processor._state[10]["data"], "a")

    def test_update_state_moved_swap(self) -> None:
        a = {
            "in_think": False,
            "in_end": False,
            "think_count": 0,
            "output_tok_ids": [],
            "prev_output_length": 0,
            "thinking_token_budget": 0,
            "end_count": 0,
            "check_count_down": 0,
        }
        b = {
            "in_think": True,
            "in_end": False,
            "think_count": 0,
            "output_tok_ids": [1],
            "prev_output_length": 0,
            "thinking_token_budget": 3,
            "end_count": 0,
            "check_count_down": 0,
        }
        self.processor._state[0] = a
        self.processor._state[1] = b
        bu = MagicMock()
        bu.added = []
        bu.removed = []
        bu.moved = [(0, 1, MoveDirectionality.SWAP)]
        self.processor.update_state(bu)
        self.assertIs(self.processor._state[0], b)
        self.assertIs(self.processor._state[1], a)

    def test_update_state_moved_one_side_empty_swap(self) -> None:
        self.processor._state[0] = {
            "in_end": True,
            "end_count": 0,
            "output_tok_ids": [],
            "thinking_token_budget": 1,
        }
        bu = MagicMock()
        bu.added = []
        bu.removed = []
        bu.moved = [(0, 1, MoveDirectionality.SWAP)]
        self.processor.update_state(bu)
        self.assertNotIn(0, self.processor._state)
        self.assertIn(1, self.processor._state)


if __name__ == "__main__":
    unittest.main()
