# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""
Patch for MLAAttention to support NPU's separated KV cache structure.

vLLM gpu uses a unified kv_c_and_k_pe_cache tensor, while NPU uses separated
kv_cache: Tuple[Tensor, Tensor] where:
  - kv_cache[0] = kv_c_cache (compressed KV)
  - kv_cache[1] = k_pe_cache (position encoding)

This patch modifies MLAAttention.forward_impl() and related methods to pass
separated KV cache to NPUMLAImpl.
"""

import torch
import torch_npu
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from omni_npu.vllm_patches.core import VLLMPatch, register_patch


_ORIGIN_process_weights_after_loading = MLAAttention.process_weights_after_loading


@register_patch("NPUMlaAttention", MLAAttention)
class NPUMlaAttention(VLLMPatch):
    """Patch for MLAAttention to support NPU's separated KV cache structure.

    This patch modifies the forward() method to:
    1. Keep passing separated KV cache tuple to impl methods
    2. Adapt the forward_impl to handle NPU-specific logic
    """

    _attr_names_to_apply = [
        'forward_impl',
        '_forward_mla',
        '_forward_dsa',
        '_v_up_proj_mla',
        '_v_up_proj_dsa',
        'process_weights_after_loading',
    ]

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        _ORIGIN_process_weights_after_loading(self, act_dtype)
        self.impl.W_UK_T = self.W_UK_T

    def forward_impl(
        self,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache,  # Tuple[Tensor, Tensor] for NPU
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Adapt start: NPU forward_impl changes
        # Key changes from vLLM:
        # - kv_cache is Tuple[Tensor, Tensor] instead of single Tensor
        # - Pass separated cache to impl.forward_mha and impl.forward_mqa for forward_mla
        # - move forward in NPUDSAImpl to this function
        if self.use_sparse:
            output_padded = self._forward_dsa(q, k_c_normed, k_pe, kv_cache,
                                              attn_metadata, output,
                                              output_scale, output_block_scale)
        else:
            output_padded = self._forward_mla(q, k_c_normed, k_pe, kv_cache,
                                              attn_metadata, output,
                                              output_scale, output_block_scale)
        # Adapt end: NPU forward_impl changes
        return output_padded

    def _forward_mla(
        self,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache,  # Tuple[Tensor, Tensor] for NPU
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ):
        from vllm.model_executor.layers.attention.mla_attention import SparseMLAAttentionImpl

        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for MLA")
        if attn_metadata is None:
            _ = torch.empty(
                (
                    self.chunked_prefill_workspace_size,
                    self.num_heads,
                    self.qk_nope_head_dim + self.v_head_dim,
                ),
                device=k_c_normed.device,
                dtype=k_c_normed.dtype,
            )
            return output.fill_(0)
        if self.impl.dcp_world_size == -1:
            from vllm.distributed.parallel_state import get_dcp_group
            self.impl.dcp_world_size = get_dcp_group().world_size
        num_actual_toks = attn_metadata.num_actual_tokens
        output_padded = output
        output = output[:num_actual_toks, ...]
        q = q[:num_actual_toks, ...]
        k_c_normed = k_c_normed[:num_actual_toks, ...]
        k_pe = k_pe[:num_actual_toks, ...]
        is_sparse_impl = isinstance(self.impl, SparseMLAAttentionImpl)
        if is_sparse_impl:
            num_mqa_tokens = q.size(0)
            num_mha_tokens = 0
        else:
            assert (attn_metadata.num_decodes is not None
                    and attn_metadata.num_prefills is not None
                    and attn_metadata.num_decode_tokens is not None)
            num_mqa_tokens = attn_metadata.num_decode_tokens
            num_mha_tokens = q.size(0) - num_mqa_tokens
        if num_mha_tokens > 0:
            output[num_mqa_tokens:] = self.impl.forward_mha(
                q[num_mqa_tokens:],
                k_c_normed[num_mqa_tokens:],
                k_pe[num_mqa_tokens:],
                kv_cache,  # Pass separated cache
                attn_metadata,
                self._k_scale)
        if num_mqa_tokens > 0:
            mqa_q_nope, mqa_q_pe = q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
            mqa_q_nope = mqa_q_nope.transpose(0, 1)
            # Adapt start: NPU-specific decode Q projection
            # NPU doesn't support FP8 attention or q_pad_num_heads
            N, B, P = mqa_q_nope.shape
            _, _, L = self.W_UK_T.shape
            mqa_ql_nope = torch.bmm(mqa_q_nope, self.W_UK_T)
            mqa_ql_nope = mqa_ql_nope.transpose(0, 1)
            mqa_q = (mqa_ql_nope, mqa_q_pe)
            # Adapt end: NPU-specific decode Q projection
            attn_out, _ = self.impl.forward_mqa(
                mqa_q,
                kv_cache,  # Pass separated cache
                attn_metadata,
                self,
            )
            output[:num_mqa_tokens] = self._v_up_proj_mla(attn_out)
        return output_padded

    def _forward_dsa(
        self,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,  # key in unified attn
        k_pe: torch.Tensor,  # value in unified attn
        kv_cache,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for NPUDSAImpl"
            )

        if attn_metadata is None:
            # During the profile run try to simulate to worse case output size
            # for `self.kv_b_proj(kv_c_normed)` in `_compute_prefill_context`
            # since this can be large
            _ = torch.empty(
                (
                    self.chunked_prefill_workspace_size,
                    self.num_heads,
                    self.qk_nope_head_dim + self.v_head_dim,
                ),
                device=k_c_normed.device,
                dtype=k_c_normed.dtype,
            )

            # The zero fill is required when used with DP + EP
            # to ensure all ranks within a DP group compute the
            # same expert outputs.
            return output.fill_(0)

        num_actual_toks = attn_metadata.num_actual_tokens
        assert isinstance(kv_cache, (list, tuple)), f"{type(kv_cache)=}."
        assert len(kv_cache) == 3, f"{len(kv_cache)=}."
        k_nope, k_rope, _ = kv_cache
        assert isinstance(k_nope, torch.Tensor) and isinstance(k_rope, torch.Tensor), \
            f"{type(k_nope)=}, {type(k_rope)=}."
        assert k_nope.numel() > 0 and k_rope.numel() > 0, \
            f"{k_nope.shape=}, {k_rope.shape=}"

        # Inputs and outputs may be padded for CUDA graphs
        output_padded = output
        output = output[:num_actual_toks, ...]
        q = q[:num_actual_toks, ...]

        assert (attn_metadata.num_decodes is not None
                and attn_metadata.num_prefills is not None
                and attn_metadata.num_decode_tokens is not None)

        # write the latent and rope to kv cache
        if k_nope.numel() > 0:
            slots = attn_metadata.slot_mapping.view(-1, 1)
            torch_npu.npu_scatter_nd_update_(k_nope.view(-1, k_nope.shape[-1]),
                                             slots, k_c_normed)
            torch_npu.npu_scatter_nd_update_(k_rope.view(-1, k_rope.shape[-1]),
                                             slots, k_pe.squeeze(1))

        # do attn absorb prolog
        q_nope, q_pe = self.impl._absorb_prolog(q)
        # call attn
        attn_out = self.impl._apply_sparse_attention(q_nope, q_pe, kv_cache,
                                                     attn_metadata)
        # v_up projection
        self._v_up_proj_dsa(attn_out, out=output)

        return output_padded

    def _v_up_proj_mla(self, x: torch.Tensor):
        x = x.view(self.num_heads, -1, self.kv_lora_rank)

        # Multiply (N, B, L) x (N, L, V) -> (N, B, V)
        out2 = torch.bmm(x, self.W_UV)
        out_new = out2.transpose(0, 1).contiguous().view(
            -1, self.num_heads * self.v_head_dim)
        return out_new

    def _v_up_proj_dsa(self, x: torch.Tensor, out: torch.Tensor):
        x = x.transpose(0, 1)
        x = x.view(self.num_heads, -1, self.kv_lora_rank)

        # Multiply (N, B, L) x (N, L, V) -> (N, B, V)
        out2 = torch.bmm(x, self.W_UV)
        out_new = out2.transpose(0, 1).contiguous().view(
            -1, self.num_heads * self.v_head_dim)
        out.copy_(out_new)  # Copy result
