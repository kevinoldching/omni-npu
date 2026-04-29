# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from operator import invert
from typing import TYPE_CHECKING, Optional, Union, Any, cast, TypeAlias
import os

import torch
import numpy as np
import torch.nn as nn
from dataclasses import replace

from vllm.tracing import instrument
from vllm.config import (
    CompilationMode,
    CUDAGraphMode,
    VllmConfig,
    get_layers_from_vllm_config,
)
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.parallel_state import (
    get_pp_group,
    prepare_communication_buffer_for_model,
)
from vllm.v1.attention.backend import (
    AttentionMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype, get_dtype_size
from vllm.forward_context import BatchDescriptor, set_forward_context, get_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.utils import extract_layer_index

from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.ubatch_utils import maybe_create_ubatch_slices
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.ubatch_utils import UBatchSlices
from vllm.v1.worker.utils import prepare_kernel_block_sizes
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput, SamplerOutput, LogprobsLists, LogprobsTensors
from vllm.v1.spec_decode.draft_model import DraftModelProposer
from vllm.v1.spec_decode.eagle import EagleProposer
from vllm.v1.spec_decode.extract_hidden_states import ExtractHiddenStatesProposer
from vllm.v1.worker.dp_utils import coordinate_batch_across_dp
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.compilation.cuda_graph import CUDAGraphStat

from omni_npu.sample.sampler import NPUSamplerV1
from omni_npu.sample.rejection_sampler import NPURejectionSampler
from omni_npu.compilation.acl_graph import ACLGraphWrapper, set_graph_params

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


AttnMetadataDict: TypeAlias = dict[str, AttentionMetadata]
# list when ubatching is enabled
PerLayerAttnMetadata: TypeAlias = list[AttnMetadataDict] | AttnMetadataDict


@contextmanager
def switch_torch_device():
    origin_cuda = torch.cuda
    torch.cuda = torch.npu
    try:
        yield
    finally:
        torch.cuda = origin_cuda


class NPUModelRunner(GPUModelRunner):

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        with switch_torch_device():
            super().__init__(vllm_config, device)

        # is_mm_prefix_lm is used in _build_attention_metadata
        self.is_mm_prefix_lm = self.model_config.is_mm_prefix_lm

        # enable mtp acl graph mode
        if self.speculative_config and isinstance(self.drafter, EagleProposer):
            if self.compilation_config.mode == CompilationMode.VLLM_COMPILE:
                self.drafter.use_cuda_graph = self.compilation_config.cudagraph_mode.has_mode(
                    CUDAGraphMode.FULL)
                self.drafter.batch_desc = None
                self.drafter.target_model_cuda_graph_mode = None

        # NOTE:(runze) query_lens and seq_lens arguments need to be int64 in FIA op,
        # otherwise an implicit conversion would happen which might hurt performance.
        self.query_start_loc = self._make_buffer(self.max_num_reqs + 1,
                                                 dtype=torch.int64)
        self.seq_lens = self._make_buffer(self.max_num_reqs, dtype=torch.int64)

        # sampled_token_ids is int32 in npu, sampled_token_ids_pinned_cpu should
        # be same dtype to synchronize.
        self.sampled_token_ids_pinned_cpu = torch.empty(
            (self.max_model_len, 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory)

        # FIXME(runze): reusing VLLM's sampler fails, this sampler class is from omni_infer.
        # need to check why and try to remove it.
        self.sampler = NPUSamplerV1()

        if self.speculative_config and get_pp_group().is_last_rank:
            self.rejection_sampler = NPURejectionSampler(self.sampler)

        if vllm_config.additional_config is not None:
            from omni_npu.compilation.npugraph_ex_config import init_aclgraph_config
            init_aclgraph_config(vllm_config)
            self.use_rejection_sampler = vllm_config.additional_config.get(
                "use_rejection_sampler", False)
            self.use_penalty = vllm_config.additional_config.get(
                "use_penalty", False)
            self.total_step = vllm_config.additional_config.get(
                "multi_step", 1)
            self.combine_block = vllm_config.additional_config.get(
                "combine_block", 1)
            self.use_process_before_sample = vllm_config.additional_config.get(
                "use_process_before_sample", False)
        else:
            self.use_rejection_sampler = False
            self.use_penalty = False
            self.total_step = 1
            self.combine_block = 1
            self.use_process_before_sample = False
        self.use_spec_decode = False
        num_tokens_per_reqs_decode = 1 if not self.use_spec_decode else (
            1 + self.speculative_config.num_speculative_tokens)
        self.block_size = vllm_config.cache_config.block_size
        self.max_num_blocks_per_req = cdiv(
            self.model_config.max_model_len,
            self.block_size * self.combine_block) * self.combine_block
        self.graph_block_tables = np.zeros(
            (self.max_num_reqs * num_tokens_per_reqs_decode,
             self.max_num_blocks_per_req),
            dtype=np.int32)
        val = getattr(self.model_config.hf_text_config,
                      "router_sliding_window", 0)
        if isinstance(val, (int, float)):
            self.router_sliding_window = val
        else:
            self.router_sliding_window = 0
        if self.router_sliding_window > 0:
            self.req_cache_map = {self.max_num_reqs + 1: 0}
            self.cache_slot_id = torch.zeros(self.max_num_reqs,
                                             dtype=torch.long,
                                             device=self.device)
            self.cache_length = self.router_sliding_window - 1
            spec_token_num = 0
            if self.speculative_config:
                spec_token_num = self.speculative_config.num_speculative_tokens
            self.cache_capacity = self.cache_length + spec_token_num
            self.target_indices = torch.arange(self.cache_capacity).repeat(
                self.max_num_reqs, 1).to(self.device)
            self.cache_range = torch.arange(self.cache_capacity,
                                            device=self.device)
        hf_config = vllm_config.model_config.hf_config
        if getattr(hf_config, "use_mhc", False) and hasattr(
                hf_config, "vision_config"):
            self.inputs_embeds.gpu = self.inputs_embeds.gpu.repeat(
                1, hf_config.mhc_num_stream)

        self.batch_execution_and_padding_state: tuple[
            CUDAGraphMode,
            BatchDescriptor,
            torch.Tensor | None,
        ] | None = None

    def _bookkeeping_sync(
        self,
        scheduler_output: "SchedulerOutput",
        sampler_output: SamplerOutput,
        logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> tuple[
            dict[str, int],
            LogprobsLists | None,
            list[list[int]],
            dict[str, LogprobsTensors | None],
            list[str],
            dict[str, int],
            list[int],
    ]:
        ret = super()._bookkeeping_sync(scheduler_output, sampler_output,
                                        logits, hidden_states,
                                        num_scheduled_tokens,
                                        spec_decode_metadata)

        if spec_decode_metadata and self.router_sliding_window > 0:
            num_accepted_tokens = (sampler_output.sampled_token_ids
                                   != -1).sum(dim=-1)
            num_reqs = self.input_batch.num_reqs
            spec_shifts = num_accepted_tokens - 1
            indices_to_copy = (
                (self.cache_range.unsqueeze(0) + spec_shifts.unsqueeze(1)) %
                self.cache_capacity)
            self.target_indices[:num_reqs].copy_(indices_to_copy)
            if self.supports_mm_inputs:
                self.model.language_model.model.layer_cache_lmove(
                    self.cache_slot_id[:num_reqs],
                    self.target_indices[:num_reqs])
            else:
                self.model.model.layer_cache_lmove(
                    self.cache_slot_id[:num_reqs],
                    self.target_indices[:num_reqs])
            self.drafter.model.model.layer_cache_lmove(
                self.cache_slot_id[:num_reqs], self.target_indices[:num_reqs])
        return ret

    def _build_conv_context(self, dummy: bool = False):
        forward_context = get_forward_context()
        if not dummy:
            keys_to_remove = [
                k for k in self.req_cache_map
                if k not in self.input_batch.req_ids
            ]
            for k in keys_to_remove:
                del self.req_cache_map[k]
            for idx, req_id in enumerate(self.input_batch.req_ids):
                if req_id in self.req_cache_map:
                    cache_id = self.req_cache_map[req_id]
                    self.cache_slot_id[idx] = cache_id
                else:
                    self.cache_slot_id[idx] = 0
                self.req_cache_map[req_id] = idx + 1
            self.cache_slot_id[self.input_batch.num_reqs:] = 0
        forward_context.cache_slot_id = self.cache_slot_id

    def _model_forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: dict[str, Any],
    ) -> Any:
        """Helper method to call the model forward pass.

        This method can be overridden by subclasses for model execution.
        Motivation: We can inspect only this method versus
        the whole execute_model, which has additional logic.

        Args:
            input_ids: Input token IDs
            positions: Token positions
            intermediate_tensors: Tensors from previous pipeline stages
            inputs_embeds: Input embeddings (alternative to input_ids)
            **model_kwargs: Additional model arguments

        Returns:
            Model output tensor
        """
        if self.router_sliding_window > 1:
            self._build_conv_context()
        forward_context = get_forward_context()
        forward_context.capturing = False
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **model_kwargs,
        )

    def _reshape_kv_cache_tensors(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
        kernel_block_sizes: list[int],
    ) -> dict[str, torch.Tensor]:
        kv_caches: dict[str, torch.Tensor] = {}
        has_attn, has_mamba = False, False
        for group in self._kv_cache_spec_attn_group_iterator():
            kv_cache_spec = group.kv_cache_spec
            attn_backend = group.backend
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                if isinstance(kv_cache_spec, MambaSpec):
                    # Original page_size is padded, the actual applied size is the real required one,
                    # refer to get_kv_cache_config_from_groups in KVCacheUtilsPatch.
                    kv_cache_spec = replace(kv_cache_spec,
                                            page_size_padded=None)
                raw_tensor = kv_cache_raw_tensors[layer_name]
                assert raw_tensor.numel() % kv_cache_spec.page_size_bytes == 0
                num_blocks = (raw_tensor.numel() //
                              kv_cache_spec.page_size_bytes)
                if isinstance(kv_cache_spec, AttentionSpec):
                    has_attn = True
                    kwargs = {}
                    kv_cache_tensors = attn_backend.reshape_kv_cache(
                        raw_tensor,
                        num_blocks,
                        kv_cache_spec,
                        **kwargs,
                    )
                    kv_caches[layer_name] = kv_cache_tensors
                elif isinstance(kv_cache_spec, MambaSpec):
                    state_tensors = []
                    offset = 0
                    for shape, dtype in zip(kv_cache_spec.shapes,
                                            kv_cache_spec.dtypes):
                        dtype_size = get_dtype_size(dtype)
                        target_shape = (num_blocks, *shape)

                        # Make contiguous tensor
                        size_bytes = np.prod(target_shape) * dtype_size
                        final_tensor = raw_tensor[offset:offset +
                                                  size_bytes].view(dtype).view(
                                                      target_shape)
                        offset += size_bytes
                        assert final_tensor.is_contiguous()
                        state_tensors.append(final_tensor)

                    kv_caches[layer_name] = tuple(state_tensors)
                else:
                    raise NotImplementedError
        # NPU kernels need contiguous layout
        if has_attn and has_mamba:
            self._update_hybrid_attention_mamba_layout(kv_caches)

        return kv_caches

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        if self.vllm_config.model_config.use_mla and hasattr(
                self.vllm_config.model_config.hf_config, "index_topk"):
            indexer_head_size = self.vllm_config.model_config.hf_config.index_head_dim
            kv_cache_spec: dict[str, KVCacheSpec] = {}
            layer_type = cast(type[Any], AttentionLayerBase)
            attn_layers = get_layers_from_vllm_config(self.vllm_config,
                                                      layer_type)
            for layer_name, attn_module in attn_layers.items():
                config = self.vllm_config.model_config.hf_config
                is_dsa = not hasattr(config,
                                     "dsa_layers") or extract_layer_index(
                                         layer_name) in config.dsa_layers
                head_size = (attn_module.head_size if hasattr(attn_module, 'head_size') else attn_module.head_dim) + \
                    (indexer_head_size if is_dsa else 0)
                if not getattr(attn_module, 'sink_len', 0):
                    if int(
                            os.getenv("ENABLE_OMNI_CACHE", "0")
                    ) and self.vllm_config.kv_transfer_config.kv_role == "kv_consumer":
                        head_size = indexer_head_size
                    kv_cache_spec[layer_name] = MLAAttentionSpec(
                        block_size=self.vllm_config.cache_config.block_size,
                        num_kv_heads=1,
                        head_size=head_size,
                        dtype=kv_cache_dtype_str_to_dtype(
                            self.vllm_config.cache_config.cache_dtype,
                            self.vllm_config.model_config),
                        cache_dtype_str=self.vllm_config.cache_config.
                        cache_dtype,
                    )
                else:
                    from vllm.v1.kv_cache_interface import SinkMLAAttentionSpec
                    kv_cache_spec[layer_name] = SinkMLAAttentionSpec(
                        block_size=self.vllm_config.cache_config.block_size,
                        num_kv_heads=1,
                        head_size=head_size,
                        dtype=kv_cache_dtype_str_to_dtype(
                            self.vllm_config.cache_config.cache_dtype,
                            self.vllm_config.model_config),
                        cache_dtype_str=self.vllm_config.cache_config.
                        cache_dtype,
                        sink_len=attn_module.sink_len,
                    )
            return kv_cache_spec
        else:
            return super().get_kv_cache_spec()

    # Note: used for model runner override.
    def _init_device_properties(self) -> None:
        """Initialize attributes from torch.npu.get_device_properties
        """
        self.device_properties = torch.npu.get_device_properties(self.device)
        self.num_sms = self.device_properties.multi_processor_count

    # Note: used for model runner override.
    def _sync_device(self) -> None:
        torch.npu.synchronize()

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = True,
        force_eager: bool = False,
        # For cudagraph capture TODO(lucas): Refactor how we capture cudagraphs (will
        # be improved in model runner v2)
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
    ) -> tuple[
        CUDAGraphMode,
        BatchDescriptor,
        bool,
        torch.Tensor | None,
        CUDAGraphStat | None,
    ]:
        uniform_decode = self._is_uniform_decode(
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            uniform_decode_query_len=self.uniform_decode_query_len,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            force_uniform_decode=force_uniform_decode,
        )
        # Encoder-decoder models only support CG for decoder_step > 0 (no enc_output
        # is present). Also, chunked-prefill is disabled, so batch are uniform.
        has_encoder_output = (
            self.model_config.is_encoder_decoder and num_encoder_reqs > 0
        )

        # Compute LoRA state for cudagraph dispatch
        num_active_loras = (
            force_num_active_loras
            if force_num_active_loras is not None
            else len(self.input_batch.lora_id_to_lora_request)
        )
        has_lora = num_active_loras > 0 if force_has_lora is None else force_has_lora

        num_tokens_padded = self._pad_for_sequence_parallelism(num_tokens)

        def dispatch_cudagraph(num_tokens, disable_full=False, valid_modes=None):
            return self.cudagraph_dispatcher.dispatch(
                num_tokens=num_tokens,
                has_lora=has_lora,
                uniform_decode=uniform_decode,
                num_active_loras=num_active_loras,
                valid_modes={CUDAGraphMode.NONE} if force_eager else valid_modes,
                invalid_modes={CUDAGraphMode.FULL} if disable_full else None,
            )

        cudagraph_mode, batch_descriptor = dispatch_cudagraph(
            num_tokens_padded, disable_full=use_cascade_attn or has_encoder_output
        )
        num_tokens_padded = batch_descriptor.num_tokens
        if self.compilation_config.pass_config.enable_sp:
            assert (
                batch_descriptor.num_tokens
                % self.vllm_config.parallel_config.tensor_parallel_size
                == 0
            ), (
                "Sequence parallelism requires num_tokens to be "
                "a multiple of tensor parallel size"
            )

        # Extra coordination when running data-parallel since we need to coordinate
        # across ranks
        should_ubatch, num_tokens_across_dp = False, None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            should_ubatch, num_tokens_across_dp, synced_cudagraph_mode = (
                coordinate_batch_across_dp(
                    num_tokens_unpadded=num_tokens,
                    parallel_config=self.parallel_config,
                    allow_microbatching=allow_microbatching,
                    num_tokens_padded=num_tokens_padded,
                    uniform_decode=uniform_decode,
                    num_scheduled_tokens_per_request=num_scheduled_tokens_np,
                    cudagraph_mode=cudagraph_mode.value,
                )
            )

            # Extract DP-synced values
            if num_tokens_across_dp is not None:
                dp_rank = self.parallel_config.data_parallel_rank
                num_tokens_padded = int(num_tokens_across_dp[dp_rank].item())
                # Re-dispatch with DP padding so we have the correct batch_descriptor
                cudagraph_mode, batch_descriptor = dispatch_cudagraph(
                    num_tokens_padded,
                    valid_modes={CUDAGraphMode(synced_cudagraph_mode)},
                )
                # Assert to make sure the agreed upon token count is correct otherwise
                # num_tokens_across_dp will no-longer be valid
                assert batch_descriptor.num_tokens == num_tokens_padded

        cudagraph_stats = None
        if self.vllm_config.observability_config.cudagraph_metrics:
            cudagraph_stats = CUDAGraphStat(
                num_unpadded_tokens=num_tokens,
                num_padded_tokens=batch_descriptor.num_tokens,
                num_paddings=batch_descriptor.num_tokens - num_tokens,
                runtime_mode=str(cudagraph_mode),
            )

        # Adapt start: MTP extra property.
        # Add `batch_descriptor` and `cudagraph_mode` for latter use in mtp.
        if self.speculative_config and isinstance(self.drafter, EagleProposer):
            self.batch_execution_and_padding_state = (
                cudagraph_mode,
                batch_descriptor,
                num_tokens_across_dp,
            )

        return (
            cudagraph_mode,
            batch_descriptor,
            should_ubatch,
            num_tokens_across_dp,
            cudagraph_stats,
        )
    
    @instrument(span_name="Loading (NPU)")
    def load_model(self, load_dummy_weights: bool = False) -> None:
        """
        Args:
            eep_scale_up: the model loading is for elastic EP scale up.
        """
        super().load_model(load_dummy_weights)

        if hasattr(self.model, "model"):
            from omni_npu.layers.prefetch import setup_prefetch_for_model
            setup_prefetch_for_model(self.model.model)

        if hasattr(self, "drafter") and isinstance(self.drafter,
                                                   EagleProposer):
            prepare_communication_buffer_for_model(self.drafter.model)

        # wrap the model with full graph wrapper if needed.
        logger.debug(
            f"<<< {self.compilation_config.cudagraph_mode.has_full_cudagraphs()=}"
        )
        if self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            self.update_stream: torch.npu.Stream = torch.npu.Stream()
            self.draft_update_stream: torch.npu.Stream = torch.npu.Stream()
            set_graph_params(self.compilation_config.cudagraph_capture_sizes)
            self.model = ACLGraphWrapper(self.model.runnable,
                                         self.vllm_config,
                                         runtime_mode=CUDAGraphMode.FULL,
                                         update_stream=self.update_stream)
            logger.debug("<<< Wrapped original model with ACLGraphWrapper")
            if hasattr(self, "drafter") and isinstance(self.drafter,
                                                       EagleProposer):
                self.drafter.model = ACLGraphWrapper(
                    self.drafter.model,
                    self.vllm_config,
                    runtime_mode=CUDAGraphMode.FULL,
                    update_stream=self.draft_update_stream)
                logger.debug("<<< Wrapped drafter model with ACLGraphWrapper")

    def _get_eagle3_aux_layers_from_config(self) -> tuple[int, ...] | None:
        if not (self.speculative_config
                and self.speculative_config.draft_model_config):
            return None

        hf_config = self.speculative_config.draft_model_config.hf_config

        layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids",
                            None)
        if layer_ids and isinstance(layer_ids, (list, tuple)):
            return tuple(layer_ids)

        eagle_config = getattr(hf_config, "eagle_config", None)
        if not isinstance(eagle_config, dict):
            return None

        layer_ids = eagle_config.get("eagle_aux_hidden_state_layer_ids")
        if layer_ids and isinstance(layer_ids, (list, tuple)):
            return tuple(layer_ids)

        return None

    @instrument(span_name="Capture model")
    def capture_model(self) -> int:
        logger.debug("<<< Capturing model in npu_model_runner")
        with switch_torch_device():
            from unittest.mock import patch
            with patch("torch.accelerator.empty_cache", torch.npu.empty_cache):
                super().capture_model()

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: Optional[IntermediateTensors] = None,
    ) -> Union[ModelRunnerOutput, AsyncModelRunnerOutput, IntermediateTensors]:
        with (switch_torch_device()
              if self.use_async_scheduling else nullcontext()):
            return super().execute_model(scheduler_output,
                                         intermediate_tensors)

    @torch.inference_mode
    def sample_tokens(self, grammar_output):
        with switch_torch_device():
            return super().sample_tokens(grammar_output)

    def get_model(self) -> nn.Module:
        # get raw model out of the aclgraph wrapper.
        if isinstance(self.model, ACLGraphWrapper):
            return self.model.unwrap()
        return self.model

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run a dummy forward pass to warm up/profile run or capture the
        CUDA graph for the model.

        Args:
            num_tokens: Number of tokens to run the dummy forward pass.
            cudagraph_runtime_mode: used to control the behavior.
                - if not set will determine the cudagraph mode based on using
                    the self.cudagraph_dispatcher.
                - CUDAGraphMode.NONE: No cudagraph, for warm up and profile run
                - CUDAGraphMode.PIECEWISE: Piecewise cudagraph.
                - CUDAGraphMode.FULL: Full cudagraph, attention metadata is
                    needed.
            force_attention: If True, always create attention metadata. Used to
                warm up attention backend when mode is NONE.
            uniform_decode: If True, the batch is a uniform decode batch.
            skip_eplb: If True, skip EPLB state update.
            is_profile: If True, this is a profile run.
            create_mixed_batch: If True, create a mixed batch with both decode
                (1 token) and prefill (multiple tokens) requests.
            remove_lora: If False, dummy LoRAs are not destroyed after the run
            num_active_loras: Number of distinct active LoRAs to capture for.
                LoRA is activated when num_active_loras > 0.
            profile_seq_lens: If provided, use this value for seq_lens instead
                of max_query_len. Used to profile attention workspace that
                scales with context length.
        """
        mm_config = self.vllm_config.model_config.multimodal_config
        if mm_config and mm_config.mm_encoder_only:
            # The current dummy run only covers LM execution, so we can skip it.
            # mm encoder dummy run may need to add in the future.
            return torch.tensor([]), torch.tensor([])

        assert (cudagraph_runtime_mode is None
                or cudagraph_runtime_mode.is_valid_runtime_mode())

        # If cudagraph_mode.decode_mode() == FULL and
        # cudagraph_mode.separate_routine(). This means that we are using
        # different graphs and/or modes for mixed prefill-decode batches vs.
        # uniform decode batches. A uniform decode batch means that all
        # requests have identical query length, except a potential virtual
        # request (shorter) in the batch account for padding.
        # Uniform decode batch could either be common pure decode, where
        # max_query_len == 1, or speculative decode, where
        # max_query_len == 1 + num_spec_decode_tokens.

        # When setting max_query_len = 1, we switch to and capture the optimized
        # routine of FA2 for pure decode, i.e., Flashdecode + an optimization
        # for GQA/MQA.
        max_query_len = self.uniform_decode_query_len if uniform_decode else num_tokens

        # Set num_scheduled_tokens based on num_tokens and max_num_seqs
        # for dummy run with LoRA so that the num_reqs collectively
        # has num_tokens in total.
        assert num_tokens <= self.max_num_tokens
        max_num_reqs = self.scheduler_config.max_num_seqs
        if create_mixed_batch:
            assert not uniform_decode
            # Create mixed batch:
            # first half decode tokens, second half one prefill
            num_decode_tokens = min(max_num_reqs - 1, num_tokens // 2)
            num_prefill_tokens = num_tokens - num_decode_tokens
            num_reqs = num_decode_tokens + 1

            # Create decode requests (1 token each) followed by prefill request
            num_scheduled_tokens_list = [1] * num_decode_tokens + [
                num_prefill_tokens
            ]
            # Note: Overriding max_query_len to be the prefill tokens
            max_query_len = num_prefill_tokens
        elif uniform_decode:
            assert not create_mixed_batch
            num_reqs = min(max_num_reqs, cdiv(num_tokens, max_query_len))
            num_scheduled_tokens_list = [max_query_len] * num_reqs
            if num_tokens % max_query_len != 0:
                num_scheduled_tokens_list[-1] = num_tokens % max_query_len
        else:
            num_reqs = min(num_tokens, max_num_reqs)
            min_tokens_per_req = num_tokens // num_reqs
            num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
            num_scheduled_tokens_list[-1] += num_tokens % num_reqs

        assert sum(num_scheduled_tokens_list) == num_tokens
        assert len(num_scheduled_tokens_list) == num_reqs
        num_scheduled_tokens = np.array(num_scheduled_tokens_list,
                                        dtype=np.int32)
        num_tokens_unpadded = int(num_scheduled_tokens.sum())

        num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)

        _cudagraph_mode, batch_desc, should_ubatch, num_tokens_across_dp, _ = (
            self._determine_batch_execution_and_padding(
                num_tokens=num_tokens_unpadded,
                num_reqs=num_reqs,
                num_scheduled_tokens_np=num_scheduled_tokens,
                max_num_scheduled_tokens=max_query_len,
                use_cascade_attn=False,
                allow_microbatching=allow_microbatching,
                force_eager=is_profile
                or (cudagraph_runtime_mode == CUDAGraphMode.NONE),
                # `force_uniform_decode` is used for cudagraph capture; because for
                # capturing mixed prefill-decode batches, we sometimes use
                # num_tokens == num_reqs which looks like a uniform decode batch to the
                # dispatcher; but we actually want to capture a piecewise cudagraph
                force_uniform_decode=uniform_decode,
                # `force_has_lora` is used for cudagraph capture; because LoRA is
                # activated later in the context manager, but we need to know the
                # LoRA state when determining the batch descriptor for capture
                force_has_lora=num_active_loras > 0,
                # `force_num_active_loras` is used for cudagraph capture; because we
                # need to capture graphs for specific num_active_loras counts
                force_num_active_loras=num_active_loras,
            ))

        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = _cudagraph_mode
        else:
            assert cudagraph_runtime_mode == _cudagraph_mode, (
                f"Cudagraph runtime mode mismatch in dummy_run. "
                f"Expected {_cudagraph_mode}, but got {cudagraph_runtime_mode}."
            )

        num_tokens_padded = batch_desc.num_tokens
        num_reqs_padded = (batch_desc.num_reqs
                           if batch_desc.num_reqs is not None else num_reqs)
        ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
            should_ubatch,
            num_scheduled_tokens,
            num_tokens_padded,
            num_reqs_padded,
            self.vllm_config.parallel_config.num_ubatches,
        )
        logger.debug(
            "ubatch_slices: %s, ubatch_slices_padded: %s",
            ubatch_slices,
            ubatch_slices_padded,
        )

        attn_metadata: PerLayerAttnMetadata | None = None

        slot_mappings_by_group, slot_mappings = self._get_slot_mappings(
            num_tokens_padded=num_tokens,
            num_reqs_padded=num_reqs_padded,
            num_tokens_unpadded=num_tokens_unpadded,
            ubatch_slices=ubatch_slices_padded,
        )

        # _dummy_run shares pinned CPU buffers (seq_lens, query_start_loc,
        # etc.) with execute_model.  It must participate in the same event
        # protocol so that back-to-back dummy/real steps don't overwrite
        # pinned memory while a prior non_blocking H2D DMA is still reading.
        with self.synchronize_input_prep():
            # If force_attention is True, we always capture attention.
            # Otherwise, it only happens for cudagraph_runtime_mode=FULL.
            if force_attention or cudagraph_runtime_mode == CUDAGraphMode.FULL:
                if profile_seq_lens is not None:
                    seq_lens = profile_seq_lens  # type: ignore[assignment]
                elif create_mixed_batch:
                    # In the mixed batch mode (used for FI warmup), we use
                    # shorter sequence lengths to run faster.
                    # TODO(luka) better system for describing dummy batches
                    seq_lens = [1] * num_decode_tokens + [
                        num_prefill_tokens + 1
                    ]  # type: ignore[assignment]
                else:
                    seq_lens = max_query_len  # type: ignore[assignment]
                self.seq_lens.np[:num_reqs] = seq_lens
                self.seq_lens.np[num_reqs:] = 0
                self.seq_lens.copy_to_gpu()

                cum_num_tokens, _ = self._get_cumsum_and_arange(
                    num_scheduled_tokens)
                self.query_start_loc.np[1:num_reqs + 1] = cum_num_tokens
                self.query_start_loc.np[num_reqs + 1:] = cum_num_tokens[-1]
                self.query_start_loc.copy_to_gpu()

                pad_attn = cudagraph_runtime_mode == CUDAGraphMode.FULL
                attn_metadata, _ = self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded if pad_attn else None,
                    num_reqs=num_reqs_padded,
                    max_query_len=max_query_len,
                    ubatch_slices=(ubatch_slices_padded
                                   if pad_attn else ubatch_slices),
                    for_cudagraph_capture=is_graph_capturing,
                    slot_mappings=slot_mappings_by_group,
                    use_spec_decode=self.speculative_config is not None,
                )

        with self.maybe_dummy_run_with_lora(
                self.lora_config,
                num_scheduled_tokens,
                num_sampled_tokens,
                remove_lora,
                num_active_loras,
        ):
            # Make sure padding doesn't exceed max_num_tokens
            assert num_tokens_padded <= self.max_num_tokens
            model_kwargs = self._init_model_kwargs()
            if self.supports_mm_inputs and not self.model_config.is_encoder_decoder:
                input_ids, inputs_embeds = self._prepare_mm_inputs(
                    num_tokens_padded)

                model_kwargs = {
                    **model_kwargs,
                    **self._dummy_mm_kwargs(num_reqs),
                }
            elif self.enable_prompt_embeds:
                input_ids = None
                inputs_embeds = self.inputs_embeds.gpu[:num_tokens_padded]
                model_kwargs = self._init_model_kwargs()
            else:
                input_ids = self.input_ids.gpu[:num_tokens_padded]
                inputs_embeds = None

            if self.uses_mrope:
                positions = self.mrope_positions.gpu[:, :num_tokens_padded]
            elif self.uses_xdrope_dim > 0:
                positions = self.xdrope_positions.gpu[:, :num_tokens_padded]
            else:
                positions = self.positions.gpu[:num_tokens_padded]

            if get_pp_group().is_first_rank:
                intermediate_tensors = None
            else:
                if self.intermediate_tensors is None:
                    self.intermediate_tensors = (
                        self.model.make_empty_intermediate_tensors(
                            batch_size=self.max_num_tokens,
                            dtype=self.model_config.dtype,
                            device=self.device,
                        ))

                intermediate_tensors = self.sync_and_slice_intermediate_tensors(
                    num_tokens_padded, None, False)

            if ubatch_slices_padded is not None:
                # Adjust values to reflect a single ubatch.
                # TODO(sage,lucas): this is cruft that should be addressed in
                #  the padding refactor.
                num_tokens_padded = ubatch_slices_padded[0].num_tokens
                if num_tokens_across_dp is not None:
                    num_tokens_across_dp[:] = num_tokens_padded

            with (
                    self.maybe_randomize_inputs(input_ids, inputs_embeds),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens_padded,
                        num_tokens_across_dp=num_tokens_across_dp,
                        cudagraph_runtime_mode=cudagraph_runtime_mode,
                        batch_descriptor=batch_desc,
                        ubatch_slices=ubatch_slices_padded,
                        slot_mapping=slot_mappings,
                    ),
            ):
                if self.router_sliding_window > 1:
                    self._build_conv_context(dummy=True)
                forward_context = get_forward_context()
                forward_context.capturing = False
                outputs = self.model(
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **model_kwargs,
                )

            if self.use_aux_hidden_state_outputs:
                hidden_states, _ = outputs
            else:
                hidden_states = outputs

            if self.speculative_config and (
                    self.speculative_config.use_eagle()
                    or self.speculative_config.uses_draft_model()
                    or self.speculative_config.uses_extract_hidden_states()):
                assert isinstance(
                    self.drafter,
                    EagleProposer | DraftModelProposer
                    | ExtractHiddenStatesProposer,
                )
                assert self.speculative_config is not None
                # Adapt start: enable mtp acl graph mode
                use_cudagraphs = (
                    (is_graph_capturing
                     and cudagraph_runtime_mode == CUDAGraphMode.FULL) or
                    (not is_graph_capturing
                     and cudagraph_runtime_mode != CUDAGraphMode.NONE)
                ) and not self.speculative_config.enforce_eager
                # Adapt end: enable mtp acl graph mode

                # Note(gnovack) - We need to disable cudagraphs for one of the two
                # lora cases when cudagraph_specialize_lora is enabled. This is a
                # short term mitigation for issue mentioned in
                # https://github.com/vllm-project/vllm/issues/28334
                if (self.compilation_config.cudagraph_specialize_lora
                        and num_active_loras > 0):
                    use_cudagraphs = False

                # Adapt start: to pass attn_metadata
                self.drafter.dummy_run(
                    attn_metadata,
                    num_tokens,
                    use_cudagraphs=use_cudagraphs,
                    is_graph_capturing=is_graph_capturing,
                    slot_mappings=slot_mappings,
                )
                # Adapt end: to pass attn_metadata

        # We register layerwise NVTX hooks here after the first dynamo tracing is
        # done to avoid nvtx operations in hook functions being traced by
        # torch dynamo and causing graph breaks.
        # Note that for DYNAMO_ONCE and VLLM_COMPILE mode,
        # compiled model's dynamo tracing is only done once and the compiled model's
        # __call__ function is replaced by calling the compiled function.
        # So it's safe to register hooks here. Hooks will be registered to
        # both compiled and uncompiled models but they will never
        # be called on the compiled model execution path.
        self._register_layerwise_nvtx_hooks()

        # This is necessary to avoid blocking DP.
        # For dummy runs, we typically skip EPLB since we don't have any real
        # requests to process.
        # However, in DP settings, there may be cases when some DP ranks do
        # not have any requests to process, so they're executing dummy batches.
        # In such cases, we still have to trigger EPLB to make sure
        # ranks execute the rearrangement in synchronization.
        if not skip_eplb:
            self.eplb_step(is_dummy=True, is_profile=is_profile)

        logit_indices = np.cumsum(num_scheduled_tokens) - 1
        logit_indices_device = torch.from_numpy(logit_indices).to(
            self.device, non_blocking=True)
        return hidden_states, hidden_states[logit_indices_device]

    def initialize_omni_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self.may_add_encoder_only_layers_to_kv_cache_config()
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        self.initialize_attn_backend(kv_cache_config)
        # The kernel block size for all KV cache groups. For example, if
        # kv_cache_manager uses block_size 256 for a given group, but the attention
        # backends for that group only supports block_size 64, we will return
        # kernel_block_size 64 and split the 256-token-block to 4 blocks with 64
        # tokens each.
        kernel_block_sizes = prepare_kernel_block_sizes(
            kv_cache_config, self.attn_groups)

        # create metadata builders
        self.initialize_metadata_builders(kv_cache_config, kernel_block_sizes)

        # Reinitialize need to after initialize_attn_backend
        self.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)

        if self.speculative_config and self.speculative_config.use_eagle():
            assert isinstance(self.drafter, EagleProposer)
            # validate all draft model layers belong to the same kv cache
            # group
            self.drafter.validate_same_kv_cache_group(kv_cache_config)

        logger.warning(f"<<< {self.kv_cache_config=}")

        if self.vllm_config.kv_transfer_config.kv_role == "kv_producer":
            # In decode side, the omni cache will be created before load_model
            # for registering larger host tensor.
            from omni_cache.cache.omni_cache_define import create_omni_cache
            create_omni_cache(
                kv_cache_config=self.kv_cache_config,
                vllm_config=self.vllm_config,
                runner=self,
            )

        from omni_cache.cache import omni_cache
        self.omni_cache = omni_cache

        omni_cache.update_kv_cache_spec(kv_cache_config, self.vllm_config)
        omni_cache.update_model_runner(self)
        omni_cache.ensure_device_cache_initialized()  #
        if self.vllm_config.kv_transfer_config.kv_role == "kv_consumer":
            from vllm.v1.worker.utils import bind_kv_cache
            assert omni_cache.device_cache is not None
            # replace kv_a and k_pe in device.kv_caches by host swap caches
            num_layers = len(self.kv_caches)
            if self.omni_cache.enable_dsa:
                for i, layer_name in enumerate(
                        list(omni_cache.device_cache.keys())):
                    rest = omni_cache.device_cache[layer_name]
                    t0, t1 = omni_cache.host_swap_tensor[i][
                        0], omni_cache.host_swap_tensor[i][1]
                    logger.warning(
                        f"<<< before bind_kv_cache: {t0.shape=}, {t1.shape=}, {rest[0].shape=}"
                    )
                    omni_cache.device_cache[layer_name] = (t0, t1, *rest)
            bind_kv_cache(
                omni_cache.device_cache,
                self.vllm_config.compilation_config.static_forward_context,
                self.kv_caches,
            )

        if has_kv_transfer_group:
            get_kv_transfer_group().register_kv_caches(
                omni_cache.MEMMAP_PATH,
                omni_cache.dtype,
                block_len_dtype=omni_cache.block_len_dtype,
                omni_cache=omni_cache)

    def prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        num_tokens_after_padding: int,
    ) -> "InputBatch":
        input_batch = super().prepare_inputs(scheduler_output,
                                             num_tokens_after_padding)

        if (self.omni_cache.enable_dsa and self.omni_cache.enable_omni_cache):
            from omni_cache.cache import omni_cache
            from omni_cache.cache.omni_cache_define import DecodeOmniCache
            # for update selection_kv_block workspace when using gather selection
            DecodeOmniCache.maybe_update_selection_kv_block_status(
                input_batch, omni_cache)

        return input_batch

    def kv_cache_after_wake_up(self) -> None:
        attn_layers = self.compilation_config.static_forward_context
        if self.model_config.enable_sleep_mode:
            from vllm.model_executor.layers.attention.static_sink_attention import StaticSinkAttention
            sink_mla_available = False
            try:
                from vllm.model_executor.layers.attention.static_sink_attention import StaticSinkMLAAttention
                sink_mla_available = True
            except ImportError:
                logger.warning(
                    "StaticSinkMLAAttention has not been defined, skipping...")
            for name, module in attn_layers.items():
                if isinstance(module, StaticSinkAttention) or (
                        sink_mla_available
                        and isinstance(module, StaticSinkMLAAttention)):
                    self._kv_cache_sink_attn_after_wake_up(module)

    def _kv_cache_sink_attn_after_wake_up(self, module) -> None:
        sink_kv_cache = getattr(module, "kv_cache")

        # populate_sink_kv in SinkAttention retrieves the `virtual_engine` value from `ForwardContext`
        # but this value is unavailable here.
        # Since `virtual_engine` is defaulted to 0 and will be deprecated, we directly set it to 0 here.
        self_kv_cache = sink_kv_cache[0]
        if self_kv_cache is not None and len(self_kv_cache) > 0:
            populate_sink_kv_method = getattr(module, "populate_sink_kv")
            populate_sink_kv_method(self_kv_cache[0], self_kv_cache[1])

        for kv_cache_group_id in range(
                len(self.kv_cache_config.kv_cache_groups)):
            for attn_group in self.attn_groups[kv_cache_group_id]:
                for attn_builder in attn_group.metadata_builders:
                    if hasattr(attn_builder, "reinit_block_table_with_sink"):
                        attn_builder.reinit_block_table_with_sink()

    def unregister_kv_caches(self):
        if self.vllm_config.kv_transfer_config is not None and self.vllm_config.kv_transfer_config.kv_connector == "LLMDataDistConnector":
            if has_kv_transfer_group():
                logger.info(f"unregister_kv_caches")
                get_kv_transfer_group().unregister_kv_caches()

    def reregister_kv_caches(self):
        if self.vllm_config.kv_transfer_config is not None and self.vllm_config.kv_transfer_config.kv_connector == "LLMDataDistConnector":
            if has_kv_transfer_group():
                logger.info(f"reregister_kv_caches")
                get_kv_transfer_group().register_kv_caches(self.kv_caches)
