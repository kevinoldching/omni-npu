"""
Minimal, self-contained NPU MLA attention with indexer backend for omni_npu.

This implementation currently delegates to the standard NPU attention
backend to remain fully self-contained and avoid external dependencies.
It satisfies vLLM's backend interface so the platform selector can
import and use it. We can iterate later with true MLA specialization.
"""

from dataclasses import dataclass
import os
from typing import ClassVar, Optional, Tuple, Any
import math

import torch
import torch_npu

from vllm.v1.attention.backend import (AttentionLayer, AttentionType,
                                       AttentionCGSupport,
                                       CommonAttentionMetadata, MLAAttentionImpl)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonBackend,
    MLACommonDecodeMetadata,
    MLACommonPrefillMetadata,
    MLACommonMetadata,
    MLACommonMetadataBuilder,
    QueryLenSupport,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from omni_npu.attention.backends.utils import register_attention_backend, SPManager, paged_cache
from omni_npu.model_config.config_loader.loader import model_extra_config

ENABLE_OMNI_CACHE = int(os.getenv("ENABLE_OMNI_CACHE", "0")) == 1

logger = init_logger(__name__)
NPUDSA = "NPUDSA"


@register_attention_backend(NPUDSA)
class NPUDSABackend(MLACommonBackend):
    @staticmethod
    def get_name() -> str:
        return NPUDSA

    @staticmethod
    def get_metadata_cls() -> type["NPUDSAMetadata"]:
        return NPUDSAMetadata

    @staticmethod
    def get_builder_cls() -> type["NPUDSAMetadataBuilder"]:
        return NPUDSAMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["NPUDSAImpl"]:
        return NPUDSAImpl

    @staticmethod
    def reshape_kv_cache(
        raw_tensor: torch.Tensor,
        num_blocks: int,
        kv_cache_spec: AttentionSpec,
    ) -> Tuple[torch.Tensor, ...]:
        kv_config = get_current_vllm_config().kv_transfer_config
        is_prefill = kv_config is None or kv_config.kv_role != "kv_consumer"
        block_size = kv_cache_spec.block_size
        dtype = kv_cache_spec.dtype
        raw_tensor = raw_tensor.view(dtype=dtype)
        if ENABLE_OMNI_CACHE and not is_prefill:
            shapes = [(num_blocks, block_size, 1, 128)] # for omni cache decode, only indexer is registered on device
        else:
            shapes = [(num_blocks, block_size, 1, 512), (num_blocks, block_size, 1, 64), (num_blocks, block_size, 1, 128)]
        sizes = [math.prod(shape) for shape in shapes]
        if raw_tensor.numel() != sum(sizes):
            raise RuntimeError(f"Raw tensor has {raw_tensor.numel()} elements, while"
                               f" the expected sizes for KV cache are {sizes}.")
        tensors = torch.split(raw_tensor, sizes)
        return tuple(t.view(shape) for t, shape in zip(tensors, shapes))


@dataclass
class NPUDSAPrefillMetadata(MLACommonPrefillMetadata):
    query_cumlens: torch.Tensor = None
    seq_lens: torch.Tensor = None

    prefix_meta: Optional[Any] = None
    slot_mapping: torch.Tensor = None

@dataclass
class NPUDSADecodeMetadata(MLACommonDecodeMetadata):
    query_cumlens: torch.Tensor
    mc2_mask: torch.Tensor = None
    slot_mapping: torch.Tensor = None


@dataclass
class NPUDSAMetadata(MLACommonMetadata[NPUDSADecodeMetadata]):
    pass


class NPUDSAMetadataBuilder(MLACommonMetadataBuilder[NPUDSAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.VARLEN

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(
            kv_cache_spec, layer_names, vllm_config, device, NPUDSAMetadata
        )
        self.prefill_metadata_cls = NPUDSAPrefillMetadata
        if self._use_fi_prefill:
            raise ValueError("Flashinfer should not be enabled.")
        if self._use_cudnn_prefill:
            raise ValueError("CUDNN should not be enabled.")
        if self.dcp_world_size > 1:
            raise ValueError("DCP should not be enabled.")
        if self.aot_schedule:
            raise ValueError("AOT schedule should be enabled.")
        self.uniform_decode_query_len = (
            1
            if not self.vllm_config.speculative_config
            else 1 + self.vllm_config.speculative_config.num_speculative_tokens
        )
        max_decode_tokens = self.vllm_config.scheduler_config.max_num_seqs * self.uniform_decode_query_len
        self.mc2_mask = torch.zeros(max_decode_tokens, dtype=torch.bool, device=current_platform.device_type)
        self.sink_len = getattr(self.vllm_config.model_config.hf_config, "param_sink_number", 0)

    def _build_decode(
        self,
        block_table_tensor: torch.Tensor,
        seq_lens_device: torch.Tensor,
        max_seq_len: int,
        query_start_loc_cpu: torch.Tensor,
        query_start_loc_device: torch.Tensor,
        num_decode_tokens: int,
        dcp_tot_seq_lens_device: torch.Tensor | None,
    ) -> NPUDSADecodeMetadata:
        return NPUDSADecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            query_cumlens=query_start_loc_device[1:],
            dcp_tot_seq_lens=dcp_tot_seq_lens_device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> NPUDSAMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if metadata.decode is not None and self.vllm_config.kv_transfer_config is not None:
            # for pd-mixed, TP is used, no need to use mc2_mask
            metadata.decode.mc2_mask = self._generate_activate_mask(metadata.num_actual_tokens)
            metadata.slot_mapping = self._align_slot_mapping(metadata.slot_mapping, metadata.num_reqs)

        if metadata.prefill is not None:
            metadata.prefill.query_cumlens = torch.cumsum(metadata.prefill.query_start_loc[1:] - metadata.prefill.query_start_loc[:-1], dim=0)
            metadata.prefill.seq_lens = common_attn_metadata.seq_lens[-metadata.prefill.query_cumlens.shape[0]:]

            if model_extra_config.parall_config.ena_seq_parallel:
                prefill = metadata.prefill
                prefill.sp_manager = SPManager(
                    get_tp_group(),
                    prefill.block_table,
                    prefill.query_start_loc, # [B + 1]
                    init_zigzag=model_extra_config.parall_config.ena_context_parallel,
                )
                prefill.cache_fn = paged_cache(
                    metadata.slot_mapping,
                    prefill.query_start_loc, # [B + 1]
                )

        if ENABLE_OMNI_CACHE:
            from omni_cache.cache import omni_cache
            from omni_cache.cache.omni_cache_define import PrefillOmniCache

            # NOTE: APC related
            if metadata.prefill is not None and self.vllm_config.kv_transfer_config is not None:
                num_reqs = metadata.num_reqs
                query_start_loc = common_attn_metadata.query_start_loc_cpu
                query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

                query_seq_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                query_lens_list = query_lens.tolist()
                num_computed_tokens_cpu = common_attn_metadata.seq_lens_cpu - query_seq_lens_cpu - self.sink_len
                prefix_meta = omni_cache.get_prefill_prefix_copy_meta(
                    # block_size=self.block_size,
                    self.vllm_config,
                    kv_lens=num_computed_tokens_cpu[:num_reqs],
                    query_lens_list=query_lens_list,
                    block_tables=common_attn_metadata.block_table_tensor.cpu().numpy()[:num_reqs],
                    # attn_state=self.runner.attn_state,
                )
                omni_cache.synchronize_h2d(
                    prefix_meta=prefix_meta,
                    layer_idx=0,
                )
                metadata.prefix_meta = prefix_meta

            if isinstance(omni_cache, PrefillOmniCache) :
                omni_cache.init_batch_token_indices(common_attn_metadata.slot_mapping)
        else:
            metadata.prefix_meta = None
        return metadata

    def _generate_activate_mask(self, actual_seqs_num):
        self.mc2_mask.fill_(False)
        self.mc2_mask[:actual_seqs_num].fill_(True)
        return self.mc2_mask

    def _align_slot_mapping(self, slot_mapping: torch.Tensor, num_reqs) -> torch.Tensor:
        num_tokens_padded = num_reqs * self.uniform_decode_query_len
        slot_mapping_numel = slot_mapping.numel()
        if slot_mapping_numel < num_tokens_padded:
            slot_mapping = torch.nn.functional.pad(slot_mapping, (0, num_tokens_padded - slot_mapping_numel), value=PAD_SLOT_ID)
        return slot_mapping


class NPUDSAImpl(MLAAttentionImpl[NPUDSAMetadata]):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        q_lora_rank: int | None,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj,
        indexer: object | None = None,
        q_pad_num_heads: int | None = None,
    ) -> None:
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("KV sharing is not supported for MLA")

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.kv_b_proj = kv_b_proj
        self.indexer = indexer
        self.q_pad_num_heads = q_pad_num_heads
        self.supports_quant_query_input = True

        self._use_flashinfer_concat_mla_k = False

        self.dcp_world_size: int = -1

        self.cp_kv_cache_interleave_size: int = (
            get_current_vllm_config().parallel_config.cp_kv_cache_interleave_size
        )

        self.chunked_prefill_workspace_size = (
            MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                get_current_vllm_config()
            )
        )

        self.sink_k_pe = None
        self.sink_compressed_kv = None
        self.sink_len = 0
        self.sliding_window = sliding_window

        unsupported_features = [alibi_slopes, sliding_window, logits_soft_cap]
        if any(unsupported_features):
            raise NotImplementedError(
                "NPUDSAImpl does not support one of the following: "
                "alibi_slopes, sliding_window, logits_soft_cap"
            )

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and "
                "encoder/decoder cross-attention "
                "are not implemented for "
                "NPUDSAImpl"
            )

        self.get_w_uk_t_func = None

    @property
    def W_UK_T(self) -> torch.Tensor:
        # MLACommonImpl no longer loads weights directly, so it cannot obtain attribute
        # W_UK_T and requires it to be passed in.
        if self.get_w_uk_t_func is None:
            raise RuntimeError("Cannot get W_UK_T before set!")
        return self.get_w_uk_t_func()

    @W_UK_T.setter
    def W_UK_T(self, value: torch.Tensor):
        self.get_w_uk_t_func = lambda: value

    def update_sink_kv(self, sink_k_pe: torch.Tensor, sink_compressed_kv: torch.Tensor) -> None:
        self.sink_k_pe = sink_k_pe.unsqueeze(1)
        self.sink_compressed_kv = sink_compressed_kv
        self.sink_len = sink_compressed_kv.shape[0]

    def _absorb_prolog(
        self,
        q: torch.Tensor,
    ):
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        # Convert from (B, N, P) to (N, B, P)
        q_nope = q_nope.transpose(0, 1)
        N, B, P = q_nope.shape
        _, _, L = self.W_UK_T.shape
        ql_nope = q_nope.new_empty((N, B, L))

        # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
        torch.bmm(q_nope, self.W_UK_T, out=ql_nope)
        # Convert from (N, B, L) to (B, N, L)
        ql_nope = ql_nope.transpose(0, 1)
        return ql_nope, q_pe

    def _apply_sparse_attention(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        attn_metadata: NPUDSAMetadata,
    ):
        block_table, actual_seq_lens_key, actual_seq_lens_query = \
            self.get_args_from_attn_metadata(attn_metadata)
        bs = q_nope.shape[0]
        sparse_indices = self.indexer.topk_indices_buffer[:bs].view(
            bs, 1, self.indexer.topk_tokens)

        if getattr(self, 'sink_len', 0):
            sink_indices = torch.arange(self.sink_len, device=sparse_indices.device,
                                        dtype=sparse_indices.dtype).expand(bs, 1, self.sink_len)
            mask = (sparse_indices != -1).to(sparse_indices.dtype)
            sparse_indices = torch.concat((sink_indices, sparse_indices + mask * self.sink_len), dim=2)

        return torch.ops.custom.npu_sparse_flash_attention_enhance(
            query=q_nope,
            key=kv_cache[0],
            value=kv_cache[0],
            sparse_indices=sparse_indices,
            scale_value=self.scale,
            sparse_block_size=1,
            block_table=block_table,
            actual_seq_lengths_query=actual_seq_lens_query,
            actual_seq_lengths_kv=actual_seq_lens_key,
            query_rope=q_pe,
            key_rope=kv_cache[1],
            pre_tokens=(1<<63)-1,
            next_tokens=(1<<63)-1,
            attention_mode=2,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
        )[0]

    @staticmethod
    def get_args_from_attn_metadata(attn_metadata: NPUDSAMetadata):
        if attn_metadata.num_decodes > 0:
            decode_block_table = attn_metadata.decode.block_table
            decode_seq_lens = attn_metadata.decode.seq_lens
        else:
            decode_block_table = torch.empty((0, attn_metadata.prefill.block_table.shape[1]),
                device=attn_metadata.prefill.block_table.device, dtype=attn_metadata.prefill.block_table.dtype)
            decode_seq_lens = torch.empty((0,),
                device=attn_metadata.prefill.seq_lens.device, dtype=attn_metadata.prefill.seq_lens.dtype)
        if attn_metadata.num_prefills > 0:
            prefill_block_table = attn_metadata.prefill.block_table
            prefill_seq_lens = attn_metadata.prefill.seq_lens
        else:
            prefill_block_table = torch.empty((0, attn_metadata.decode.block_table.shape[1]),
                device=attn_metadata.decode.block_table.device, dtype=attn_metadata.decode.block_table.dtype)
            prefill_seq_lens = torch.empty((0,),
                device=attn_metadata.decode.seq_lens.device, dtype=attn_metadata.decode.seq_lens.dtype)

        block_table = torch.concat((decode_block_table, prefill_block_table))
        actual_seq_lens_key = torch.concat((decode_seq_lens, prefill_seq_lens)).to(torch.int32)
        actual_seq_lens_query = attn_metadata.query_start_loc.to(torch.int32)[1:]
        return (block_table, actual_seq_lens_key, actual_seq_lens_query)

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if kv_cache[0].numel() == 0 or kv_cache[1].numel() == 0:
            return

        def store_kv(cache: torch.Tensor, kv: torch.Tensor):
            cache_flat = cache.flatten(end_dim=-2)
            slots = slot_mapping.view(-1, 1)
            torch_npu.npu_scatter_nd_update_(cache_flat, slots, kv)

        store_kv(kv_cache[0], kv_c_normed)
        store_kv(kv_cache[1], k_pe.squeeze(1))

    def set_get_w_uk_t(self, call_back):
        self.get_w_uk_t_func = call_back

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        attn_metadata: "NPUDSAMetadata",
        k_scale: torch.Tensor,
    ) -> torch.Tensor:
        """
        Abstract method in base class, which required to be overwritten.
        """
        pass

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: Tuple[torch.Tensor, torch.Tensor],
        attn_metadata: "NPUDSAMetadata",
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Abstract method in base class, which required to be overwritten.
        """
        pass
