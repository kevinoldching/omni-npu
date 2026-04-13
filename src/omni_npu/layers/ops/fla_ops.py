# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
import torch_npu
import omni_custom_ops
import torch.nn.functional as F
from math import log
from typing import Optional, Union
from vllm.model_executor.custom_op import CustomOp
import torch.nn as nn

class Qwen3NextNpuRotaryEmbedding(nn.Module):
    """
    Strict 4D-compliant RoPE implementation for Ascend NPUs.
    Safely routes to npu_rotary_mul (D=128) or npu_interleave_rope (D=64).
    """
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float = 1000000.0,
        is_neox_style: bool = True,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style
        self.dtype = dtype or torch.get_default_dtype()

        self._generate_cos_sin_cache()

    def _generate_cos_sin_cache(self):
        inv_freq = 1.0 / (self.base ** (
            torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device="npu") / self.rotary_dim
        ))
        t = torch.arange(self.max_position_embeddings, device="npu", dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        
        if self.is_neox_style:
            emb = torch.cat((freqs, freqs), dim=-1)
        else:
            emb = torch.stack((freqs, freqs), dim=-1).reshape(freqs.shape[0], -1)

        self.register_buffer("cos_cached", torch.cos(emb).to(self.dtype), persistent=False)
        self.register_buffer("sin_cached", torch.sin(emb).to(self.dtype), persistent=False)

    def _apply_rotary_emb_fallback(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.is_neox_style:
            x1, x2 = torch.chunk(x, 2, dim=-1)
            x_new = torch.cat((-x2, x1), dim=-1)
        else:
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            x_new = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return x * cos + x_new * sin

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        positions = positions.flatten()
        num_tokens = positions.shape[0]
        num_q_heads = query.shape[-1] // self.head_size
        num_k_heads = key.shape[-1] // self.head_size

        cos = torch.index_select(self.cos_cached, dim=0, index=positions).view(1, num_tokens, 1, self.rotary_dim).contiguous()
        sin = torch.index_select(self.sin_cached, dim=0, index=positions).view(1, num_tokens, 1, self.rotary_dim).contiguous()
        q_view = query.view(1, num_tokens, num_q_heads, self.head_size).contiguous()
        k_view = key.view(1, num_tokens, num_k_heads, self.head_size).contiguous()

        if self.rotary_dim < self.head_size:
            q_rot, q_pass = q_view[..., :self.rotary_dim], q_view[..., self.rotary_dim:]
            k_rot, k_pass = k_view[..., :self.rotary_dim], k_view[..., self.rotary_dim:]
        else:
            q_rot, k_rot = q_view, k_view

        if self.is_neox_style and self.rotary_dim == 128:
            q_embed = torch_npu.npu_rotary_mul(q_rot, cos, sin)
            k_embed = torch_npu.npu_rotary_mul(k_rot, cos, sin)

        elif not self.is_neox_style and self.rotary_dim == 64:
            q_rot_trans = q_rot.transpose(1, 2).contiguous()
            k_rot_trans = k_rot.transpose(1, 2).contiguous()
            cos_trans = cos.transpose(1, 2).contiguous()
            sin_trans = sin.transpose(1, 2).contiguous()
            
            q_embed = torch_npu.npu_interleave_rope(q_rot_trans, cos_trans, sin_trans).transpose(1, 2)
            k_embed = torch_npu.npu_interleave_rope(k_rot_trans, cos_trans, sin_trans).transpose(1, 2)

        else:
            q_embed = self._apply_rotary_emb_fallback(q_rot, cos, sin)
            k_embed = self._apply_rotary_emb_fallback(k_rot, cos, sin)

        if self.rotary_dim < self.head_size:
            q_embed = torch.cat((q_embed, q_pass), dim=-1)
            k_embed = torch.cat((k_embed, k_pass), dim=-1)

        return q_embed.view_as(query), k_embed.view_as(key)
@CustomOp.register("omni_gemma_rms_norm")
class GemmaRMSNorm(CustomOp):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
    
    @staticmethod
    def forward_static(
        weight: torch.Tensor,
        variance_epsilon: float,
        x: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """npu implementation of gemma rms norm"""
        orig_dtype = x.dtype
        if residual is not None:
            if orig_dtype == torch.float16:
                x = x + residual.float()
            else:
                x = x + residual
            residual = x
        # x = torch_npu.npu_gemma_rms_norm(x, weight, variance_epsilon)[0] # the gemma kernel is not working in graph mode
        x = torch_npu.npu_rms_norm(x, weight + 1.0, variance_epsilon)[0]
        x = x.to(orig_dtype)
        return x if residual is None else (x, residual)
    
    def forward_native(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        return self.forward_static(
            self.weight,
            self.variance_epsilon,
            x,
            residual,
        )

def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    initial_state = initial_state.contiguous()
    assert inplace_final_state == True
    eq_len = cu_seqlens is None
    contiguous_states = ssm_state_indices is None
    bs = q.shape[0] if eq_len else len(cu_seqlens) - 1
    T = q.shape[1] // bs
    hv_over_h = v.shape[-2] // q.shape[-2]
    if scale is None:
        scale = k.shape[-1]**-0.5
    #Apply QK L2 norm if enabled teeheehee
    if use_qk_l2norm_in_kernel:
        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
        k = k / (torch.linalg.norm(k, dim=-1, keepdim=True) + 1e-6)
    q = q * scale
    g = g.exp()
    q = q.repeat(1, 1, 1, hv_over_h).reshape(v.shape)
    k = k.repeat(1, 1, 1, hv_over_h).reshape(v.shape)
    indices_0 = torch.arange(bs, device=q.device) * T
    if not contiguous_states:
        if num_accepted_tokens is None:
            indices = ssm_state_indices.view(-1)[indices_0]
        else:
            indices = ssm_state_indices.view(-1)[indices_0 + num_accepted_tokens]
    else:
        indices = indices_0 if eq_len else cu_seqlens[:-1]
    S = initial_state[indices].to(torch.float32).transpose(-1,-2) #[bs, C, D, E]
    #reshape for tensor operation
    A, tbs, C, D = q.shape
    E = v.shape[-1]
    q = q.reshape(A, bs, T, C, D)
    k = k.reshape(A, bs, T, C, D)
    v = v.reshape(A, bs, T, C, E)
    g = g.reshape(A, bs, T, C)
    beta = beta.reshape(A, bs, T, C)
    o = []
    for t in range(T):
        q_t = q[0, :, t].to(torch.float32) #[bs, C, D]
        k_t = k[0, :, t].to(torch.float32) #[bs, C, D]
        v_t = v[0, :, t].to(torch.float32) #[bs, C, E]
        g_t = g[0, :, t].to(torch.float32) #[bs, C]
        beta_t = beta[0, :, t].to(torch.float32) #[bs, C]
        S = g_t.view(bs, C, 1, 1) * S
        x = torch.einsum('abc,abcd->abd', k_t, S) #[bs, C, E]
        y = beta_t.unsqueeze(-1) * (v_t - x) #[bs, C, E]
        S_ = k_t.unsqueeze(-1) * y.unsqueeze(-2) #[bs, C, D, E]
        S = S + S_ #[bs, C, D, E]
        o_t = torch.einsum('abc,abcd->abd', q_t, S) #[bs, C, E]
        if not contiguous_states:
            indices = ssm_state_indices.view(-1)[indices_0 + t]
        else:
            indices = cu_seqlens[:-1] + t if eq_len else indices_0 + t
        torch_npu.npu_scatter_nd_update_(initial_state, indices.unsqueeze(1), S.to(torch.bfloat16).transpose(-1,-2))
        o.append(o_t.to(torch.bfloat16))
    o = torch.cat(o, dim = 1)
    o = o.contiguous().reshape(A, tbs, C, E)
    return o, initial_state.contiguous()

# --- npu implementation of fused_recurrent_gated_delta_rule_fwd FUNCTION ---
def _fused_recurrent_gated_delta_rule_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    actual_seqlens: Optional[torch.LongTensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    #Apply QK L2 norm if enabled teeheehee
    if use_qk_l2norm_in_kernel:
        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
        k = k / (torch.linalg.norm(k, dim=-1, keepdim=True) + 1e-6)
    _, T, Nk, Dk = q.shape
    _, _, Nv, Dv = v.shape
    q = q.reshape(T, Nk, Dk)
    k = k.reshape(T, Nk, Dk)
    v = v.reshape(T, Nv, Dv)
    beta = beta.reshape(T, Nv)
    g = g.reshape(T, Nv)
    # Call the NPU reference implementation
    o = torch_npu.npu_recurrent_gated_delta_rule(
        query=q.to(torch.bfloat16),
        key=k.to(torch.bfloat16),
        value=v.to(torch.bfloat16),
        state=initial_state.to(torch.bfloat16),
        beta=beta.to(torch.bfloat16),
        scale=scale,
        actual_seq_lengths=actual_seqlens.to(torch.int32),
        ssm_state_indices=ssm_state_indices.view(-1).to(torch.int32),
        num_accepted_tokens= None if num_accepted_tokens is None else num_accepted_tokens.to(torch.int32) + 1,
        g=None if g is None else g.to(torch.float32),
        gk=None,
    )
    return o, initial_state  # Placeholder for final_state

def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    actual_seqlens: torch.LongTensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = _fused_recurrent_gated_delta_rule_npu(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=g.contiguous(),
            beta=beta.contiguous(),
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            actual_seqlens=actual_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    return o, final_state


def chunk_gated_delta_rule_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size=128,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    initial_dtype: torch.dtype = None,
):
    if initial_dtype is None:
        initial_dtype = query.dtype
    query = query.contiguous()
    key = key.contiguous()
    if use_qk_l2norm_in_kernel:
        query = F.normalize(query, p=2, dim=-1)
        key = F.normalize(key, p=2, dim=-1)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]
    batch_size, num_qk_heads, sequence_length, k_head_dim = key.shape
    num_v_heads = value.shape[1]
    v_head_dim = value.shape[-1]
    scale = 1 / (k_head_dim**0.5)
    query.mul_(scale)
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size)).repeat_interleave(num_v_heads // num_qk_heads, dim=1)
    key = F.pad(key, (0, 0, 0, pad_size)).repeat_interleave(num_v_heads // num_qk_heads, dim=1)
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size)).unsqueeze(-1)
    g = F.pad(g, (0, pad_size))
    sequence_length_padded = sequence_length + pad_size
    v_beta = value * beta
    k_beta = key * beta
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = (g.unsqueeze(-1) -
                   g.unsqueeze(-2)).exp().float()
    mask = torch.triu(torch.ones(chunk_size,
                                    chunk_size,
                                    dtype=torch.bool,
                                    device=query.device),
                        diagonal=0)
    attn = -(
        (k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    attn_inv = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device).repeat((tuple(attn.shape)[:-2] + (1, 1)))
    attn = attn_inv - attn
    attn = torch.ops.custom.npu_lower_triangular_inverse(attn)

    value = attn @ v_beta
    gexp = g.exp()
    k_cumdecay = attn @ (k_beta * gexp.unsqueeze(-1))

    query_view = query.reshape(query.shape[0], query.shape[1], -1, chunk_size, query.shape[-1])
    key_trans = key.reshape(key.shape[0], key.shape[1], -1, chunk_size, key.shape[-1]).transpose(-1, -2)
    qk = query_view @ key_trans
    mask = torch.triu(torch.ones(chunk_size,
                                    chunk_size,
                                    dtype=torch.bool,
                                    device=query.device),
                        diagonal=1)
    attn_score = qk * decay_mask.masked_fill_(mask, 0)

    gexp = gexp.unsqueeze(-1)
    qgexp = query * gexp

    kgexp = (g[:, :, :, -1, None] - g[:, :, :]).exp()[..., None]
    kgexp = key * kgexp

    initial_state_ = (torch.zeros(batch_size, num_v_heads, v_head_dim, k_head_dim).to(value) if initial_state is None else initial_state.to(value))
    state_fp32 = initial_state_.to(torch.float32)
    attn_inter_out, v_new_out = torch.ops.custom.npu_chunk_gated_delta_rule_recurrence(
        state_fp32,
        kgexp.squeeze(0),
        value.squeeze(0),
        k_cumdecay.squeeze(0),
        qgexp.squeeze(0),
        gexp.squeeze(0),
        torch.ones(1, dtype=torch.int32, device=query.device) * sequence_length_padded,
    )
    core_attn_out = attn_inter_out + attn_score @ v_new_out
    initial_state_ = state_fp32.to(initial_state_.dtype)

    if not output_final_state:
        initial_state_ = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0],
                                          core_attn_out.shape[1], -1,
                                          core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1,
                                            2).contiguous().to(initial_dtype)
    return core_attn_out, initial_state_


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    batch_size = initial_state.shape[0]
    core_attn_outs = []
    last_recurrent_states = []
    initial_dtype = q.dtype
    chunk_size = 128
    for b_idx in range(batch_size):
        start, end = cu_seqlens[b_idx], cu_seqlens[b_idx + 1]
        cur_q = q[:, start:end, ...].contiguous()
        cur_k = k[:, start:end, ...].contiguous()
        cur_v = v[:, start:end, ...]
        cur_g = g[:, start:end, ...]
        cur_b = beta[:, start:end, ...]
        cur_state = initial_state[b_idx].unsqueeze(0)

        core_attn_out, initial_state_ = chunk_gated_delta_rule_npu(
                                            query=cur_q,
                                            key=cur_k,
                                            value=cur_v,
                                            g=cur_g,
                                            beta=cur_b,
                                            chunk_size=chunk_size,
                                            initial_state=cur_state,
                                            output_final_state=True,
                                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                            initial_dtype=initial_dtype,
                                        )
        core_attn_outs.append(core_attn_out)
        last_recurrent_states.append(initial_state_)

    core_attn_out_non_spec = torch.cat(core_attn_outs, dim=1)
    last_recurrent_states = torch.cat(last_recurrent_states, dim=0)
    return core_attn_out_non_spec, last_recurrent_states

def chunk_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    batch_size = initial_state.shape[0]
    core_attn_outs = []
    last_recurrent_states = []
    for b_idx in range(batch_size):
        start, end = cu_seqlens[b_idx], cu_seqlens[b_idx + 1]
        cur_q = q[:, start:end, ...].contiguous()
        cur_k = k[:, start:end, ...].contiguous()
        cur_v = v[:, start:end, ...]
        cur_g = g[:, start:end, ...]
        cur_b = beta[:, start:end, ...]
        cur_state = initial_state[b_idx].unsqueeze(0)

        chunk_size = 128
        initial_dtype = cur_q.dtype
        if use_qk_l2norm_in_kernel:
            cur_q = F.normalize(cur_q, p=2, dim=-1)
            cur_k = F.normalize(cur_k, p=2, dim=-1)
        cur_q, cur_k, cur_v, cur_b, cur_g = [
            x.transpose(1, 2).contiguous().to(torch.float32)
            for x in (cur_q, cur_k, cur_v, cur_b, cur_g)
        ]

        bs, num_qk_heads, sequence_length, k_head_dim = cur_k.shape
        num_v_heads = cur_v.shape[1]
        v_head_dim = cur_v.shape[-1]
        scale = 1 / (k_head_dim**0.5)
        cur_q.mul_(scale)
        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        cur_q = F.pad(cur_q, (0, 0, 0, pad_size)).repeat_interleave(num_v_heads // num_qk_heads, dim=1)
        cur_k = F.pad(cur_k, (0, 0, 0, pad_size)).repeat_interleave(num_v_heads // num_qk_heads, dim=1)
        cur_v = F.pad(cur_v, (0, 0, 0, pad_size))
        cur_b = F.pad(cur_b, (0, pad_size)).unsqueeze(-1)
        cur_g = F.pad(cur_g, (0, pad_size))
        sequence_length_padded = sequence_length + pad_size
        v_beta = cur_v * cur_b
        k_beta = cur_k * cur_b
        # reshape to chunks
        cur_q, cur_k, cur_v, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
            for x in (cur_q, cur_k, cur_v, k_beta, v_beta)
        ]
        cur_g = cur_g.reshape(cur_g.shape[0], cur_g.shape[1], -1, chunk_size)
        mask = torch.triu(torch.ones(chunk_size,
                                    chunk_size,
                                    dtype=torch.bool,
                                    device=cur_q.device),
                        diagonal=0)

        # chunk decay
        cur_g = cur_g.cumsum(dim=-1)
        decay_mask = (cur_g.unsqueeze(-1) -
                    cur_g.unsqueeze(-2)).exp().float()
        attn = -(
            (k_beta @ cur_k.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
        lg = int(log(chunk_size, 2))

        block_size = 1
        attn_inv = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device).repeat((tuple(attn.shape)[:-2] + (1, 1)))
        attn = attn_inv - attn
        for i in range(lg):
            block_num = chunk_size // block_size
            prod = attn @ attn_inv
            attn_inv_block = attn_inv.view(tuple(attn.shape)[:-2] + (block_num, block_size, block_num, block_size)).transpose(-2, -3)
            prod_block = prod.view(tuple(attn.shape)[:-2] + (block_num, block_size, block_num, block_size)).transpose(-2, -3)
            r0 = torch.arange(block_num // 2, device=attn.device) * 2
            r1 = r0 + 1
            attn_inv_block[:, :, :, r1, r0, :, :] = -attn_inv_block[..., r1, r1, :, :] @ prod_block[..., r1, r0, :, :]
            attn_inv = attn_inv_block.transpose(-2, -3).view(tuple(attn_inv_block.shape)[:-4] + (chunk_size, chunk_size))
            block_size *= 2
        attn = attn_inv

        cur_v = attn @ v_beta
        gexp = cur_g.exp()
        k_cumdecay = attn @ (k_beta * gexp.unsqueeze(-1))

        last_recurrent_state = (torch.zeros(bs, num_v_heads,
                                            k_head_dim, v_head_dim).to(cur_v) if
                                cur_state is None else cur_state.to(cur_v))

        core_attn_out = torch.zeros_like(cur_v)
        mask = torch.triu(torch.ones(chunk_size,
                                    chunk_size,
                                    dtype=torch.bool,
                                    device=cur_q.device),
                        diagonal=1)
        query_view = cur_q.reshape(cur_q.shape[0], cur_q.shape[1], -1, chunk_size, cur_q.shape[-1])
        key_trans = cur_k.reshape(cur_k.shape[0], cur_k.shape[1], -1, chunk_size, cur_k.shape[-1]).transpose(-1, -2)
        qk = query_view @ key_trans
        attn_score = qk * decay_mask.masked_fill_(mask, 0)

        gexp = cur_g[:, :, :, :, None].exp()
        qgexp = cur_q * gexp

        kgexp = (cur_g[:, :, :, -1, None] - cur_g[:, :, :]).exp()[..., None]
        kgexp = cur_k * kgexp

        k_cumdecay_qgexp = torch.cat([k_cumdecay, qgexp], dim=3)
        v_new_out = torch.zeros_like(cur_v)
        attn_inter_out = torch.zeros_like(cur_v)

        # for each chunk
        for i in range(0, sequence_length_padded // chunk_size):
            v_i = cur_v[:, :, i]
            attn = attn_score[:, :, i]
            v_prime_attn_inter = (k_cumdecay_qgexp[:, :, i]) @ last_recurrent_state
            v_prime = v_prime_attn_inter[:, :, :chunk_size]
            attn_inter = v_prime_attn_inter[:, :, chunk_size:]
            v_new = v_i - v_prime
            v_new_out[:, :, i] = v_new
            attn_inter_out[:, :, i] = attn_inter
            last_recurrent_state *= gexp[:, :, i, -1, :, None]
            last_recurrent_state += (kgexp[:, :, i]).transpose(-1, -2) @ v_new
        core_attn_out = attn_inter_out + attn_score @ v_new_out

        if not output_final_state:
            last_recurrent_state = None
        core_attn_out = core_attn_out.reshape(core_attn_out.shape[0],
                                            core_attn_out.shape[1], -1,
                                            core_attn_out.shape[-1])
        core_attn_out = core_attn_out[:, :, :sequence_length]
        core_attn_out = core_attn_out.transpose(1,
                                                2).contiguous().to(initial_dtype)
        # return core_attn_out, last_recurrent_state.transpose(-1,-2)

        core_attn_outs.append(core_attn_out)
        last_recurrent_states.append(last_recurrent_state.transpose(-1,-2))
    
    tar_dtype = core_attn_outs[0].dtype
    tar_device = core_attn_outs[0].device
    tar_shape = list(core_attn_outs[0].shape)
    tar_shape[1] = cu_seqlens[-1]
    core_attn_out_non_spec = torch.empty(tar_shape,
                                            dtype=tar_dtype,
                                            device=tar_device)
    for b_idx in range(batch_size):
        cur_core_attn_out = core_attn_outs[b_idx]
        start, end = cu_seqlens[b_idx], cu_seqlens[b_idx + 1]
        core_attn_out_non_spec[:, start:end, ...] = cur_core_attn_out
    last_recurrent_states = torch.cat(last_recurrent_states, dim=0)
    return core_attn_out_non_spec, last_recurrent_states
