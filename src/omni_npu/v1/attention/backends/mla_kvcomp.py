# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from dataclasses import dataclass
from typing import ClassVar, Optional, Tuple
import math

import torch

from vllm.attention.backends.abstract import AttentionLayer, AttentionType
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.common import (
    MLACommonBackend,
    MLACommonDecodeMetadata,
    MLACommonMetadata,
    MLACommonMetadataBuilder,
    MLACommonBaseImpl,
    QueryLenSupport,
    MLACommonPrefillMetadata
)
from vllm.v1.attention.backends.utils import (
    AttentionCGSupport,
    CommonAttentionMetadata
)
from vllm.v1.kv_cache_interface import AttentionSpec
from .mla import *

import ucm_custom_ops
from .kvcomp_hash_encoder import HashEncoder

logger = init_logger(__name__)

# KVComp configurations
# TODO: support config file
ENABLE_KVCOMP=True
KVCOMP_ENABLE_JUMP=True
KVCOMP_CHUNK_SIZE = 128
KVCOMP_MAX_TOPK= 4096 // KVCOMP_CHUNK_SIZE
KVCOMP_NUM_HIDDEN_LAYERS = 61
KVCOMP_FIX_JUMP_STEP=1
KVCOMP_FULLKV_LAYERS = tuple(list([0,1,2,3,4,5]))
KVCOMP_REUSE_LAYER_ID = []

if KVCOMP_ENABLE_JUMP:
    KVCOMP_COMPUTE_HAMMING_LAYERS = []
    for i in range(0, KVCOMP_NUM_HIDDEN_LAYERS):
        if KVCOMP_REUSE_LAYER_ID[i] == -1 and i not in KVCOMP_FULLKV_LAYERS:
            KVCOMP_COMPUTE_HAMMING_LAYERS.append(i)
    KVCOMP_COMPUTE_HAMMING_LAYERS = tuple(KVCOMP_COMPUTE_HAMMING_LAYERS)
else:
    KVCOMP_COMPUTE_HAMMING_LAYERS = tuple(range(0, KVCOMP_NUM_HIDDEN_LAYERS, KVCOMP_FIX_JUMP_STEP))
    for i in range(0, KVCOMP_NUM_HIDDEN_LAYERS):
        if i % KVCOMP_FIX_JUMP_STEP == 0:
            KVCOMP_REUSE_LAYER_ID[i] = -1
        else:
            KVCOMP_REUSE_LAYER_ID[i] = i - i % KVCOMP_FIX_JUMP_STEP



if ENABLE_KVCOMP:
    print('=======================kvcomp enabled=========================')
else:
    print('=======================kvcomp disabled=========================')
if KVCOMP_ENABLE_JUMP:
    print('=======================jump enabled=========================')
else:
    print('=======================jump disabled=========================')


class NPUKVCompMLABackend(NPUMLABackend):
    @staticmethod
    def get_name() -> str:
        return "NPUKVCompMLA"

    @staticmethod
    def get_metadata_cls() -> type["NPUKVCompMLAMetadata"]:
        return NPUKVCompMLAMetadata

    @staticmethod
    def get_builder_cls() -> type["NPUKVCompMLAMetadataBuilder"]:
        return NPUKVCompMLAMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["NPUKVCompMLAImpl"]:
        return NPUKVCompMLAImpl



@dataclass
class NPUKVCompMLADecodeMetadata(NPUMLADecodeMetadata):
    kvcomp_top_k_device: torch.Tensor = None
    kvcomp_top_k_cpu: torch.Tensor = None
    seq_lens_device: torch.Tensor = None
    seq_lens_cpu: torch.Tensor = None
    # seq_lens: original is device tensor
    max_seq_len: int = 0


@dataclass
class NPUKVCompMLAMetadata(MLACommonMetadata[NPUMLAMetadata]):
    num_decode_tokens_device: torch.Tensor  # kvcomp
    num_prefill_tokens_device: torch.Tensor # kvcomp
    slot_mapping_cpu: torch.Tensor
    device: torch.device


class NPUKVCompMLAMetadataBuilder(NPUMLAMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_uniform_spec_as_decode: ClassVar[bool] = True
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.VARLEN

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(
            kv_cache_spec, layer_names, vllm_config, device
        )

    def _build_decode(
        self,
        block_table_tensor: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        seq_lens_device: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        query_start_loc_device: torch.Tensor,
        num_decode_tokens: int,
        dcp_tot_seq_lens_device: torch.Tensor | None,
    ) -> NPUKVCompMLADecodeMetadata:
        metadata =  NPUMLADecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device.tolist(),
            query_cumlens=query_start_loc_device[1:].tolist(),
            dcp_tot_seq_lens=dcp_tot_seq_lens_device
        )
        top_k_device = ((seq_lens_device + (KVCOMP_CHUNK_SIZE-1)) // KVCOMP_CHUNK_SIZE).to(dtype=torch.int32)
        top_k_device = torch.clamp(top_k_device, min=1, max=KVCOMP_MAX_TOPK)
        top_k = ((seq_lens_cpu + (KVCOMP_CHUNK_SIZE-1)) // KVCOMP_CHUNK_SIZE).to(dtype=torch.int32)
        top_k = torch.clamp(top_k, min=1, max=KVCOMP_MAX_TOPK)
        max_seq_len = seq_lens_cpu.max()
        metadata.kvcomp_top_k_cpu = top_k
        metadata.kvcomp_top_k_device = top_k_device
        metadata.seq_lens_device = seq_lens_device
        metadata.max_seq_len = max_seq_len
        metadata.seq_lens_cpu = seq_lens_cpu
        return metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> NPUMLAMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decode_tokens_device = torch.tensor([metadata.num_decode_tokens], dtype=torch.int32) \
                                        .to(device=self.device, non_blocking=True)
        num_prefill_tokens = metadata.num_active_tokens - metadata.num_decode_tokens
        num_prefill_tokens_device = torch.tensor([num_prefill_tokens], dtype=torch.int32) \
                                        .to(device=self.device, non_blocking=True)
        slot_mapping_cpu = metadata.slot_mapping[:metadata.num_actual_tokens].to(device="cpu")
        metadata.num_decode_tokens_device = num_decode_tokens_device
        metadata.num_prefill_tokens_device = num_prefill_tokens_device
        metadata.slot_mapping_cpu = slot_mapping_cpu
        metadata.device = self.device
        return metadata


class NPUKVCompMLAImpl(NPUMLAImpl):
    can_return_lse_for_decode: bool = False
    SHARE_MASK_TRIL_SPARSE = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[list[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        logits_soft_cap: Optional[float],
        attn_type: str,
        kv_sharing_target_layer_name: Optional[str],
        # MLA Specific Arguments
        **mla_args,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            **mla_args,
        )
        self.kvcomp_initialized = False
        self.khash_nope_cache = None
        self.khash_rope_cache = None
        self.hash_encoder_nope = None
        self.hash_encoder_rope = None
        self.khash_zeros_full = None
        self.qhash_zeros_full = None
        self.kvcomp_chunk_size_full = None
        self.kvcomp_sparse_ratio = 0.3
        self.kvcomp_indices_full = None
        self.kvcomp_max_batch = 256
        self.kvcomp_max_block_per_seq = 2048

    def forward(
        self,
        layer: AttentionLayer,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,  # key in unified attn
        k_pe: torch.Tensor,  # value in unified attn
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        attn_metadata: NPUMLAMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # TODO how to get layer_id?
        layer_id = int(layer.layer_name.split('.')[2])
        if ENABLE_KVCOMP and self.kvcomp_initialized == False:
            device = attn_metadata.device
            # print(f'device: {device}')
            kv_cache_nope_shape = kv_cache[0].shape
            kv_cache_rope_shape = kv_cache[1].shape
            # print(f'kv_cache_nope_shape: {kv_cache_nope_shape}')  # torch.Size([21767, 128, 1, 512])
            # print(f'kv_cache_rope_shape: {kv_cache_rope_shape}')  # torch.Size([21767, 128, 1, 64])
            self.kvcomp_initialized = True
            self.kvcomp_indices_full = torch.zeros([self.kvcomp_max_batch, self.kvcomp_max_block_per_seq], dtype=torch.int32, device=device)
            self.kvcomp_chunk_size_full = torch.zeros([self.kvcomp_max_batch], dtype=torch.int32, device=device)
            self.kvcomp_chunk_size_full.fill_(KVCOMP_CHUNK_SIZE)
            if layer_id in KVCOMP_COMPUTE_HAMMING_LAYERS:
                # print(f'init khash cache for layer_id {layer_id}')
                self.khash_nope_cache = torch.empty([kv_cache_nope_shape[0], kv_cache_nope_shape[2], kv_cache_nope_shape[1], kv_cache_nope_shape[3]//8], dtype=torch.uint8, device=device)
                # print(f'self.khash_nope_cache.shape={self.khash_nope_cache.shape}')  # (num_blocks, num_kv_heads, block_size, compressed_head_dim_nope)
                self.khash_rope_cache = torch.empty([kv_cache_rope_shape[0], kv_cache_rope_shape[2], kv_cache_rope_shape[1], kv_cache_rope_shape[3]//8*2], dtype=torch.uint8, device=device)
                # print(f'self.khash_rope_cache.shape={self.khash_rope_cache.shape}')  # (num_blocks, num_kv_heads, block_size, compressed_head_dim_rope)
                self.hash_encoder_nope = HashEncoder(input_dim=kv_cache_nope_shape[3], hash_bits=kv_cache_nope_shape[3], dtype=torch.float16, device=device, is_orthogonal_matrix=True)
                self.hash_encoder_rope = HashEncoder(input_dim=kv_cache_rope_shape[3], hash_bits=kv_cache_rope_shape[3], dtype=torch.float16, device=device, is_orthogonal_matrix=True)

        assert output is not None, "Output tensor must be provided."

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported for MLACommonImpl"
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

        if self.dcp_world_size is None:
            self.dcp_world_size = get_dcp_group().world_size

        fp8_attention = self.kv_cache_dtype.startswith("fp8")

        num_actual_toks = attn_metadata.num_actual_tokens

        # Inputs and outputs may be padded for CUDA graphs
        output_padded = output
        output = output[:num_actual_toks, ...]
        q = q[:num_actual_toks, ...]
        k_c_normed = k_c_normed[:num_actual_toks, ...]
        k_pe = k_pe[:num_actual_toks, ...]

        assert (
            attn_metadata.num_decodes is not None
            and attn_metadata.num_prefills is not None
            and attn_metadata.num_decode_tokens is not None
        )

        # kvcomp
        if ENABLE_KVCOMP and (layer_id not in KVCOMP_FULLKV_LAYERS) and \
            (layer_id in KVCOMP_COMPUTE_HAMMING_LAYERS):
            # compute k hash
            device = q.device
            num_actual_toks = attn_metadata.num_actual_tokens
            k_c_normed = k_c_normed[:num_actual_toks, ...]
            k_pe = k_pe[:num_actual_toks, ...]
            khash_nope = self.hash_encoder_nope.encode(k_c_normed)
            khash_rope = self.hash_encoder_rope.encode(k_pe)
            # print(f'khash_nope.shape={khash_nope.shape}')  # torch.Size([4218, 1, 64]) in vllm_ascend
            # print(f'khash_rope.shape={khash_rope.shape}')  # torch.Size([4218, 1, 8]) in vllm_ascend
            khash_nope_new = khash_nope.transpose(0, 1).reshape(-1, khash_nope.shape[-1]).contiguous()  # 融合num_kv_head维
            # print(f'khash_nope_new.shape={khash_nope_new.shape}')  # torch.Size([4218, 64])
            khash_rope_new = khash_rope.transpose(0, 1).reshape(-1, khash_rope.shape[-1]).contiguous()  # 融合num_kv_head维
            # print(f'khash_rope_new.shape={khash_rope_new.shape}')  # torch.Size([4218, 8])
            if self.khash_zeros_full == None or self.khash_zeros_full.numel() < khash_rope_new.numel():
                self.khash_zeros_full = torch.zeros(khash_rope_new.shape, dtype=khash_rope_new.dtype).to(device=device, non_blocking=True)
            khash_zeros = self.khash_zeros_full[:khash_rope_new.shape[0]]
            khash_rope_new_pad = torch.cat((khash_rope_new, khash_zeros), dim=-1).contiguous()
            ucm_custom_ops.reshape_and_cache_bnsd(
                khash_nope_new,
                self.khash_nope_cache,
                attn_metadata.slot_mapping,
                attn_metadata.num_prefill_tokens_device,
                self.khash_nope_cache
            )

            ucm_custom_ops.reshape_and_cache_bnsd(
                khash_rope_new_pad,
                self.khash_rope_cache,
                attn_metadata.slot_mapping,
                attn_metadata.num_prefill_tokens_device,
                self.khash_rope_cache
            )
            pass

        has_decode = attn_metadata.num_decodes > 0
        has_prefill = attn_metadata.num_prefills > 0
        num_decode_tokens = attn_metadata.num_decode_tokens

        decode_q = q[:num_decode_tokens]

        prefill_q = q[num_decode_tokens:]
        prefill_k_pe = k_pe[num_decode_tokens:]
        prefill_k_c_normed = k_c_normed[num_decode_tokens:]

        # write the latent and rope to kv cache
        if kv_cache.numel() > 0:
            ops.concat_and_cache_mla(
                k_c_normed,
                k_pe.squeeze(1),
                kv_cache,
                attn_metadata.slot_mapping.flatten(),
                kv_cache_dtype=self.kv_cache_dtype,
                scale=layer._k_scale,
            )

        if fp8_attention:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())

        if has_prefill:
            self._forward_prefill(
                prefill_q,
                prefill_k_c_normed,
                prefill_k_pe,
                kv_cache,
                attn_metadata,
                layer._k_scale,
                output=output[num_decode_tokens:],
            )

        if has_decode:
            assert attn_metadata.decode is not None

            decode_q_nope, decode_q_pe = decode_q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )

            # Convert from (B, N, P) to (N, B, P)
            decode_q_nope = decode_q_nope.transpose(0, 1)

            if self.q_pad_num_heads is not None:
                B, N, L = decode_q_pe.shape
                decode_pe_padded = decode_q_pe.new_empty((B, self.q_pad_num_heads, L))
                decode_pe_padded.resize_((B, N, L))
                decode_pe_padded.copy_(decode_q_pe)
                decode_q_pe = decode_pe_padded

            if self.is_aiter_triton_fp8_bmm_enabled:
                # Multiply+Transpose (N, B, P)x(N, P, L)->(N, B, L)->(B, N, L)
                decode_ql_nope = rocm_aiter_ops.triton_fp8_bmm(
                    decode_q_nope,
                    self.W_K,
                    self.W_K_scale,
                    group_size=128,
                    transpose_bm=True,
                )
            else:
                # Pads the head_dim if necessary (for the underlying kernel)
                N, B, P = decode_q_nope.shape
                _, _, L = self.W_UK_T.shape

                if self.q_pad_num_heads is not None:
                    decode_ql_nope = decode_q_nope.new_empty(
                        (self.q_pad_num_heads, B, L)
                    )
                    decode_ql_nope.resize_((N, B, L))
                else:
                    decode_ql_nope = decode_q_nope.new_empty((N, B, L))

                # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
                torch.bmm(decode_q_nope, self.W_UK_T, out=decode_ql_nope)

                # Convert from (N, B, L) to (B, N, L)
                decode_ql_nope = decode_ql_nope.transpose(0, 1)

            if fp8_attention:
                ql_nope_shape = decode_ql_nope.shape
                decode_ql_nope, _ = ops.scaled_fp8_quant(
                    decode_ql_nope.reshape(
                        [ql_nope_shape[0], ql_nope_shape[1] * ql_nope_shape[2]]
                    ),
                    layer._q_scale,
                )
                decode_ql_nope = decode_ql_nope.reshape(ql_nope_shape)
                q_pe_shape = decode_q_pe.shape
                decode_q_pe, _ = ops.scaled_fp8_quant(
                    decode_q_pe.reshape([q_pe_shape[0], q_pe_shape[1] * q_pe_shape[2]]),
                    layer._q_scale,
                )
                decode_q_pe = decode_q_pe.reshape(q_pe_shape)

            decode_q = (decode_ql_nope, decode_q_pe)
            if self.dcp_world_size > 1:
                assert not fp8_attention, "DCP not support fp8 kvcache now."
                # concatenate decode_ql_nope and decode_q_pe -> (B, N, L + P)
                decode_q = torch.cat(decode_q, dim=-1)
                # decode_q do allgather in head dim.
                decode_q = get_dcp_group().all_gather(decode_q, dim=1)

            # TODO hash q and hamming
            if self.kvcomp and (layer_id not in attn_metadata.fullkv_layers):
                decode_meta = attn_metadata.decode
                origin_block_table = decode_meta.block_table
                device = origin_block_table.device
                origin_seq_lens = decode_meta.seq_lens                 
                seq_lens_device = decode_meta.seq_lens_device   # npu

                q_nope = decode_ql_nope
                q_pe = decode_q_pe

                if layer_id in attn_metadata.compute_hamming_layers:
                    # if torch.distributed.get_rank() == 0:
                    #     print(f'compute op hamming, layer_id={layer_id}')
                    batch_size = attn_metadata.num_decodes
                    # print(f'seq_lens_device={seq_lens_device}')

                    max_seq_len = decode_meta.max_seq_len
                    # print(f'max_seq_len={max_seq_len}')

                    chunk_size = self.kvcomp_chunk_size_full[:batch_size]
                    # print(f'chunk_size={chunk_size}')
                    top_k_device = decode_meta.kvcomp_top_k_device
                    tail_chunk_size = (seq_lens_device - 1) % KVCOMP_CHUNK_SIZE + 1
                    new_seq_lens = (top_k_device - 1) * KVCOMP_CHUNK_SIZE + tail_chunk_size

                    sink = 1
                    recent = 4
                    indices = self.kvcomp_indices_full[:batch_size]

                    # print(f'q_nope.shape={q_nope.shape}')            # (bs, 16, 512)
                    # print(f'q_pe.shape={q_pe.shape}')                # (bs, 16, 64)

                    qhash_nope = self.hash_encoder_nope.compute_hash(q_nope)
                    # print(f'qhash_nope.shape={qhash_nope.shape}')    # (bs, 16, 64)
                    qhash_rope = self.hash_encoder_rope.compute_hash(q_pe)
                    # print(f'qhash_rope.shape={qhash_rope.shape}')    # (bs, 16, 8)
                    qhash = torch.cat((qhash_nope, qhash_rope), dim=-1).contiguous()
                    # print(f'qhash.shape={qhash.shape}')              # (bs, 16, 72)
                    qhash_zeros = torch.zeros(qhash_rope.shape, dtype=qhash_rope.dtype, device=device)
                    # if self.qhash_zeros_full == None or self.qhash_zeros_full.numel() < qhash_rope.numel():
                    #         self.qhash_zeros_full = torch.zeros(qhash_rope.shape, dtype=qhash_rope.dtype).to(device=device, non_blocking=True)
                    # qhash_zeros = self.qhash_zeros_full[:qhash_rope.shape[0]]
                    # print(f'qhash_zeros.shape={qhash_zeros.shape}')  # (bs, 16, 8)
                    qhash_pad = torch.cat((qhash, qhash_zeros), dim=2).unsqueeze(2).contiguous()
                    # print(f'qhash_pad.shape={qhash_pad.shape}')      # (bs, 16, 1, 80)
                    # print(f'qhash_pad: {qhash_pad[0, 0, 0, :]}')
                    # print(f'qhash_pad is contiguous: {qhash_pad.is_contiguous()}')

                    # print(f'self.khash_nope_cache.shape={self.khash_nope_cache.shape}')  # torch.Size([5119, 1, 128, 64])
                    # print(f'self.khash_nope_cache={self.khash_nope_cache[1, 0, 0, :]}')

                    # print(f'self.khash_rope_cache.shape={self.khash_rope_cache.shape}')  # torch.Size([5119, 1, 128, 16])
                    # print(f'self.khash_rope_cache={self.khash_rope_cache[1, 0, 0, :]}')

                    # print(f'block_table: {block_table}')
                    # print(f'seq_lens: {seq_lens}')
                    # print(f'seq_lens_list: {seq_lens_list}')
                    # print(f'top_k_device={top_k_device}')

                    new_block_table = ucm_custom_ops.hamming_dist_top_k(
                        qhash_pad, 
                        self.khash_nope_cache,
                        self.khash_rope_cache,
                        top_k_device,
                        seq_lens_device,
                        chunk_size,
                        max_seq_len,
                        sink,
                        recent,
                        origin_block_table,
                        indices
                    )
                    # if torch.distributed.get_rank() == 0:
                    #     print(f'new_block_table[0] of layer_id {layer_id} = {new_block_table[0][:32]}')
                    attn_metadata.hamming_output_records[layer_id] = {
                        'new_block_table': new_block_table, 
                        'new_seq_lens': new_seq_lens}
                else:
                    # reuse_layer_id = layer_id // attn_metadata.jump_step * attn_metadata.jump_step
                    reuse_layer_id = attn_metadata.reuse_layer_id[layer_id]
                    hamming_output = attn_metadata.hamming_output_records[reuse_layer_id]
                    new_block_table = hamming_output['new_block_table']
                    # if torch.distributed.get_rank() == 0:
                    #     print(f'reuse op hamming, layer_id={layer_id}, reuse_layer_id={reuse_layer_id}')
                    new_seq_lens = hamming_output['new_seq_lens']
                    # if torch.distributed.get_rank() == 0:
                    #     print(f'reuse op hamming, layer_id={layer_id}, reuse_layer_id={reuse_layer_id}')
                    #     print(f'new_block_table[0] of layer_id {layer_id} = {new_block_table[0][:32]}')
                decode_meta.block_table = new_block_table
                decode_meta.seq_lens = new_seq_lens

            # call decode attn
            attn_out, lse = self._forward_decode(
                decode_q, kv_cache, attn_metadata, layer
            )

            # correct dcp attn_out with lse.
            if self.dcp_world_size > 1:
                attn_out = cp_lse_ag_out_rs(
                    attn_out,
                    lse,
                    get_dcp_group(),
                    is_lse_base_on_e=not getattr(self, "_use_fi_prefill", False),
                )

            # v_up projection
            self._v_up_proj(attn_out, out=output[:num_decode_tokens])

            if self.kvcomp and (layer_id not in attn_metadata.fullkv_layers):
                decode_meta.block_table = origin_block_table
                decode_meta.seq_lens = origin_seq_lens

        return output_padded
