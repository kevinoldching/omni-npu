# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Custom op wrappers for NPUPanguSparseAttention sub-paths.

These wrappers encapsulate kernel calls that mutate kv_cache / conv_states
or take view-of-input as parameters. By marking them as opaque custom ops
(with appropriate mutates_args), we hide the in-place mutations from
torch.compile / AOT autograd's functionalization pass, while keeping the
surrounding compute traceable so it can be fused / kernel-controlled.

The corresponding caller sites in npu_pangu.py replace direct method
calls (e.g. self._apply_SWA_attention_decode, self._npu_kvrmsnorm_rope_cache)
with the wrapped torch.ops.vllm.<op_name>(...) calls.

Importing this module at the bottom of npu_pangu.py triggers registration.
"""

from typing import Optional

import torch

from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lookup_layer_and_attn_metadata(layer_name: str):
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata.get(f"{layer.prefix}.attn")
    return layer, attn_metadata


def _indexer_cache_tuple(
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    kv_cache_2: Optional[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    if kv_cache_2 is None:
        return (kv_cache_0, kv_cache_1)
    return (kv_cache_0, kv_cache_1, kv_cache_2)


# ---------------------------------------------------------------------------
# npu_pangu_swa_decode: wraps _apply_SWA_attention_decode
# ---------------------------------------------------------------------------

def npu_pangu_swa_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    layer, attn_metadata = _lookup_layer_and_attn_metadata(layer_name)
    return layer._apply_SWA_attention_decode(
        q_nope, q_pe, (kv_cache_0, kv_cache_1), attn_metadata,
    )


def npu_pangu_swa_decode_fake(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    layer, _ = _lookup_layer_and_attn_metadata(layer_name)
    num_tokens = q_nope.size(0)
    return torch.empty(
        (num_tokens, layer.num_local_heads * layer.v_head_dim),
        device=q_nope.device, dtype=q_nope.dtype,
    )


direct_register_custom_op(
    op_name="npu_pangu_swa_decode",
    op_func=npu_pangu_swa_decode,
    mutates_args=[],
    fake_impl=npu_pangu_swa_decode_fake,
    dispatch_key="PrivateUse1",
)


# ---------------------------------------------------------------------------
# npu_pangu_indexer_cache_and_li: wraps indexer cache update + lightning indexer
# ---------------------------------------------------------------------------

def npu_pangu_indexer_cache_and_li(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    kv_cache_2: Optional[torch.Tensor],
    slot_mapping_2d: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    layer, attn_metadata = _lookup_layer_and_attn_metadata(layer_name)
    kv_cache = _indexer_cache_tuple(kv_cache_0, kv_cache_1, kv_cache_2)
    layer.indexer._update_indexer_cache(k, slot_mapping_2d, kv_cache)
    return layer.indexer._apply_lightning_indexer(
        q, weights, attn_metadata, kv_cache,
    )


def npu_pangu_indexer_cache_and_li_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    kv_cache_2: Optional[torch.Tensor],
    slot_mapping_2d: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    layer, _ = _lookup_layer_and_attn_metadata(layer_name)
    return torch.empty(
        (q.size(0), 1, layer.indexer.index_topk),
        device=q.device,
        dtype=torch.int32,
    )


direct_register_custom_op(
    op_name="npu_pangu_indexer_cache_and_li",
    op_func=npu_pangu_indexer_cache_and_li,
    mutates_args=[],
    fake_impl=npu_pangu_indexer_cache_and_li_fake,
    dispatch_key="PrivateUse1",
)


# ---------------------------------------------------------------------------
# npu_pangu_kv_cache_update: wraps _npu_kvrmsnorm_rope_cache (single kv input)
# Only applicable to paths that return a 2-tuple (kv_cache, topk_indices),
# i.e. DSA or absorb paths. Non-absorb prefill returns 3 tensors and is
# kept on the original direct call.
# ---------------------------------------------------------------------------

def npu_pangu_kv_cache_update(
    kv: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer, attn_metadata = _lookup_layer_and_attn_metadata(layer_name)
    kv_cache, _ = layer._npu_kvrmsnorm_rope_cache(
        kv, (kv_cache_0, kv_cache_1), cos, sin, attn_metadata, None,
    )
    return kv_cache


def npu_pangu_kv_cache_update_fake(
    kv: torch.Tensor,
    kv_cache_0: torch.Tensor,
    kv_cache_1: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(kv_cache_0), torch.empty_like(kv_cache_1)


direct_register_custom_op(
    op_name="npu_pangu_kv_cache_update",
    op_func=npu_pangu_kv_cache_update,
    mutates_args=[],
    fake_impl=npu_pangu_kv_cache_update_fake,
    dispatch_key="PrivateUse1",
)


# ---------------------------------------------------------------------------
# npu_pangu_mome_fc2_scatter_and_return: wraps the FC2 mome scatter step
# ---------------------------------------------------------------------------

def npu_pangu_mome_fc2_scatter_and_return(
    gathered_results: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_indices_rearranged: torch.Tensor,
    all_caches: torch.Tensor,
    rearrange_ratio: int,
) -> torch.Tensor:
    _, state_len, dim = all_caches.shape
    torch.ops.custom.npu_ai_infra_scatter_block_update_(
        kv_cache.view(-1, state_len * rearrange_ratio, dim // rearrange_ratio),
        cache_indices_rearranged,
        all_caches.view(-1, dim // rearrange_ratio),
    )
    return gathered_results


def npu_pangu_mome_fc2_scatter_and_return_fake(
    gathered_results: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_indices_rearranged: torch.Tensor,
    all_caches: torch.Tensor,
    rearrange_ratio: int,
) -> torch.Tensor:
    return torch.empty_like(gathered_results)


direct_register_custom_op(
    op_name="npu_pangu_mome_fc2_scatter_and_return",
    op_func=npu_pangu_mome_fc2_scatter_and_return,
    mutates_args=[],
    fake_impl=npu_pangu_mome_fc2_scatter_and_return_fake,
    dispatch_key="PrivateUse1",
)


# ---------------------------------------------------------------------------
# npu_pangu_mome_conv: wraps npu_ai_infra_fused_causal_conv1d (mode 0 / mode 1)
# Replaces direct conv1d calls inside _apply_MOME's SP branch and the
# layer.forward call on non-Ascend950 path.
# ---------------------------------------------------------------------------

def npu_pangu_mome_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_computed_tokens: torch.Tensor,
    block_idx_first_scheduled_token: Optional[torch.Tensor],
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
    pad_slot_id: int,
    max_query_len: int,
    block_size: int,
    mode: int,
    inplace: bool,
) -> torch.Tensor:
    if mode == 0:
        return torch.ops.custom.npu_ai_infra_fused_causal_conv1d(
            x,
            weight,
            conv_states,
            query_start_loc=query_start_loc,
            cache_indices=None,
            num_accepted_tokens=None,
            num_computed_tokens=num_computed_tokens,
            residual_connection=1,
            conv_mode=1,
            inplace=inplace,
        )

    return torch.ops.custom.npu_ai_infra_fused_causal_conv1d(
        x,
        weight,
        conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        num_accepted_tokens=num_accepted_tokens,
        num_computed_tokens=num_computed_tokens,
        block_idx_first_scheduled_token=block_idx_first_scheduled_token,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        pad_slot_id=pad_slot_id,
        max_query_len=max_query_len,
        residual_connection=1,
        block_size=block_size,
        conv_mode=1,
        inplace=inplace,
    )


def npu_pangu_mome_conv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_computed_tokens: torch.Tensor,
    block_idx_first_scheduled_token: Optional[torch.Tensor],
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
    pad_slot_id: int,
    max_query_len: int,
    block_size: int,
    mode: int,
    inplace: bool,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="npu_pangu_mome_conv",
    op_func=npu_pangu_mome_conv,
    mutates_args=[],
    fake_impl=npu_pangu_mome_conv_fake,
    dispatch_key="PrivateUse1",
)


# ---------------------------------------------------------------------------
# npu_pangu_kv_down_mome_inplace: KV-down MoME with whole-kv input
#
# Use case: _kv_down_mome's non-Ascend950 path needs to apply MoME conv
# inplace on kv[:, :kv_lora_rank] without an explicit cat afterwards.
# Declaring mutates_args=["x"] on npu_pangu_mome_conv when x is a slice
# triggers AOT's view-input-mutation assertion. This specialized wrapper
# takes the WHOLE kv (a leaf tensor from kv_a_proj) so mutates_args=["kv"]
# is safe — kv is not a view. Slice + inplace happen inside the opaque op.
# ---------------------------------------------------------------------------

def npu_pangu_kv_down_mome_inplace(
    kv: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_computed_tokens: torch.Tensor,
    block_idx_first_scheduled_token: Optional[torch.Tensor],
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
    pad_slot_id: int,
    max_query_len: int,
    block_size: int,
    kv_lora_rank: int,
) -> torch.Tensor:
    torch.ops.custom.npu_ai_infra_fused_causal_conv1d(
        kv[:, :kv_lora_rank],
        weight,
        conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        num_accepted_tokens=num_accepted_tokens,
        num_computed_tokens=num_computed_tokens,
        block_idx_first_scheduled_token=block_idx_first_scheduled_token,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        pad_slot_id=pad_slot_id,
        max_query_len=max_query_len,
        residual_connection=1,
        block_size=block_size,
        conv_mode=1,
        inplace=True,
    )
    return kv


def npu_pangu_kv_down_mome_inplace_fake(
    kv: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_computed_tokens: torch.Tensor,
    block_idx_first_scheduled_token: Optional[torch.Tensor],
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
    pad_slot_id: int,
    max_query_len: int,
    block_size: int,
    kv_lora_rank: int,
) -> torch.Tensor:
    return kv


direct_register_custom_op(
    op_name="npu_pangu_kv_down_mome_inplace",
    op_func=npu_pangu_kv_down_mome_inplace,
    mutates_args=["kv"],
    fake_impl=npu_pangu_kv_down_mome_inplace_fake,
    dispatch_key="PrivateUse1",
)
