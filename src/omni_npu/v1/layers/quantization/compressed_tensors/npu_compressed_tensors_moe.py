# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import Optional, Callable, Union, Dict
from abc import ABC

import torch
import torch_npu

from vllm.platforms import current_platform
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config, FusedMoEQuantConfig
from omni_npu.layers.fused_moe.layer import NPUFusedMoE
from omni_npu.layers.quantization.compressed_tensors.compressed_tensors_moe import NPUCompressedTensorsW8A8Int8MoEMethod, NPUCompressedTensorsW4A8Int4MoEMethod
from omni_npu.v1.layers.fused_moe.fused_moe_prepare_permute_unpermute_finalize import (
    FusedMoEPreparePermuteAndUnpermuteFinalize,
    PreparePermuteResult
)
from omni_npu.v1.layers.utils import named_stream


class NPUFusedMoEMethodBase(ABC):
    def __init__(self):
        self.prefill_prepare_permute_and_unpermute_finalize = None
        self.decode_prepare_permute_and_unpermute_finalize = None

    def set_prepare_permute_and_unpermute_finalize(
        self,
        prefill_prepare_permute_and_unpermute_finalize: FusedMoEPreparePermuteAndUnpermuteFinalize,
        decode_prepare_permute_and_unpermute_finalize: FusedMoEPreparePermuteAndUnpermuteFinalize,
    ):
        self.prefill_prepare_permute_and_unpermute_finalize = prefill_prepare_permute_and_unpermute_finalize
        self.decode_prepare_permute_and_unpermute_finalize = decode_prepare_permute_and_unpermute_finalize

    def apply_prepare_permute(
        self,
        prepare_permute_and_unpermute_finalize: FusedMoEPreparePermuteAndUnpermuteFinalize,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
    ):
        return prepare_permute_and_unpermute_finalize.prepare_permute(layer, x, topk_ids)

    def apply_experts(
        self,
        layer: torch.nn.Module,
        prepare_permute_result: PreparePermuteResult,
    ):
        raise NotImplementedError

    def apply_unpermute_finalize(
        self,
        prepare_permute_and_unpermute_finalize: FusedMoEPreparePermuteAndUnpermuteFinalize,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        prepare_permute_result: PreparePermuteResult,
    ):
        return prepare_permute_and_unpermute_finalize.unpermute_finalize(hidden_states, topk_ids, topk_weights, prepare_permute_result)


class NPUCompressedTensorsW8A8Int8MoEMethodV1(NPUCompressedTensorsW8A8Int8MoEMethod, NPUFusedMoEMethodBase):
    all2all_threshold: int = 64
    def __init__(self, parent, layer):
        NPUCompressedTensorsW8A8Int8MoEMethod.__init__(self, parent, layer)
        NPUFusedMoEMethodBase.__init__(self)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> Optional[FusedMoEQuantConfig]:
        return int8_w8a8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a1_scale=None,
            a2_scale=None,
            per_act_token_quant=True,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor],
        gate: torch.nn.Module,
        shared_experts: torch.nn.Module,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        global_num_experts: int = -1,
        expert_map: Optional[torch.Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: Optional[torch.Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
        enable_eplb: bool = False,
        expert_load_view: Optional[torch.Tensor] = None,
        logical_to_physical_map: Optional[torch.Tensor] = None,
        logical_replica_count: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if gate is not None:
            router_logits, _ = gate(x)
        else:
            assert router_logits is not None, "Either gate or router_logits must be provided."
        topk_weights, topk_ids = NPUFusedMoE.select_experts(
            router_logits=router_logits,
            top_k=top_k,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
        )

        if enable_eplb:
            _, topk_ids, _ = self.planner.plan(
                layer_idx_moe=self.moe_layer_idx,
                tokens=x,
                token_expert_ids=topk_ids,
                token_expert_scores=topk_weights,
                top_k=top_k,
                expert_mapping=self.expert_mapping,
            )
            layer.planner = self.planner
            layer.moe_layer_idx = self.moe_layer_idx

        use_all2all = x.shape[0] > NPUCompressedTensorsW8A8Int8MoEMethodV1.all2all_threshold

        if use_all2all:
            prepare_permute_and_unpermute_finalize = self.prefill_prepare_permute_and_unpermute_finalize
        else:
            prepare_permute_and_unpermute_finalize = self.decode_prepare_permute_and_unpermute_finalize

        prepare_permute_result = self.apply_prepare_permute(
            prepare_permute_and_unpermute_finalize, layer, x, topk_ids
        )

        if enable_eplb:
            self.planner.record_activation(self.moe_layer_idx, prepare_permute_result.expert_tokens, support_multi_stream=False)

        hidden_states = self.apply_experts(layer, prepare_permute_result)

        if shared_experts is not None:
            cur_stream = torch.npu.current_stream()
            sub_stream = named_stream("moe_sub_stream")

            sub_stream.wait_stream(cur_stream)
            with torch.npu.stream(sub_stream):
                share_expert_output = shared_experts(x)

        route_expert_output = self.apply_unpermute_finalize(
            prepare_permute_and_unpermute_finalize, hidden_states, topk_ids, topk_weights, prepare_permute_result
        )

        if shared_experts is not None:
            cur_stream.wait_stream(sub_stream)
            return route_expert_output + share_expert_output
        return route_expert_output

    def apply_experts(self, layer: torch.nn.Module, prepare_permute_result: PreparePermuteResult) -> torch.Tensor:
        hidden_states = prepare_permute_result.hidden_states_sorted_by_experts
        expert_tokens = prepare_permute_result.expert_tokens
        avg_tokens_per_expert = prepare_permute_result.avg_tokens_per_expert or [0]
        pertoken_scale = prepare_permute_result.dynamic_scale
        if pertoken_scale.dim() > 1:
            pertoken_scale = pertoken_scale.reshape(-1)
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        gate_up_proj = torch_npu.npu_grouped_matmul(
            [hidden_states],
            [layer.w13_weight],
            bias=None,
            scale=None,
            per_token_scale=None,
            group_list=expert_tokens,
            split_item=3,
            output_dtype=torch.int32,
            group_type=0,
            group_list_type=1)[0]

        self.scale_2 = torch.ones(
            (len(layer.w13_weight), layer.intermediate_size_per_partition), 
            dtype=torch.float32,
            device=current_platform.device_type
        )
        use_swigluoai = getattr(layer, "activation", "silu") == "swigluoai"
        use_bias = getattr(getattr(self, "moe", None), "has_bias", False)

        dequant_swiglu_quant_kwargs: Dict[str, object] = {
            "x": gate_up_proj,
            "weight_scale": layer.w13_weight_scale,
            "activation_scale": pertoken_scale,
            "bias": getattr(layer, "w13_bias", None) if use_bias else None,
            "quant_offset": None,
            "quant_scale": self.scale_2,
            "group_index": expert_tokens,
            "activate_left": True,
            "quant_mode": 1,
        }
        if use_swigluoai:
            dequant_swiglu_quant_kwargs.update({
                "swiglu_mode": 1,
                "clamp_limit": getattr(layer, "swiglu_limit", 0.0),
                "glu_alpha": getattr(layer, "glu_alpha", 1.0),
                "glu_bias": getattr(layer, "glu_bias", 0.0),
            })
        intermediate_hidden_states, pertoken_scale = torch_npu.npu_dequant_swiglu_quant(**dequant_swiglu_quant_kwargs)

        hidden_states_experts = torch_npu.npu_grouped_matmul(
            [intermediate_hidden_states],
            [layer.w2_weight],
            scale=[layer.w2_weight_scale.to(torch.bfloat16)],
            per_token_scale=[pertoken_scale],
            bias=[layer.w2_bias] if use_bias and hasattr(layer, "w2_bias") else None,
            group_list=expert_tokens,
            split_item=3,
            output_dtype=torch.bfloat16,
            group_type=0,
            group_list_type=1,
            tuning_config=avg_tokens_per_expert)[0]
        
        return hidden_states_experts


class NPUCompressedTensorsW4A8Int4MoEMethodV1(NPUCompressedTensorsW4A8Int4MoEMethod, NPUFusedMoEMethodBase):
    all2all_threshold: int = 64
    def __init__(self, parent, layer):
        NPUCompressedTensorsW4A8Int4MoEMethod.__init__(self, parent, layer)
        NPUFusedMoEMethodBase.__init__(self)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: Optional[torch.Tensor],
        gate: torch.nn.Module,
        shared_experts: torch.nn.Module,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        global_num_experts: int = -1,
        expert_map: Optional[torch.Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: Optional[torch.Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
        enable_eplb: bool = False,
        expert_load_view: Optional[torch.Tensor] = None,
        logical_to_physical_map: Optional[torch.Tensor] = None,
        logical_replica_count: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Reuse v1 scheduling/prepare/finalize flow while keeping W4 expert kernel.
        return NPUCompressedTensorsW8A8Int8MoEMethodV1.apply(
            self,
            layer=layer,
            x=x,
            router_logits=router_logits,
            gate=gate,
            shared_experts=shared_experts,
            top_k=top_k,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            apply_router_weight_on_input=apply_router_weight_on_input,
            activation=activation,
            enable_eplb=enable_eplb,
            expert_load_view=expert_load_view,
            logical_to_physical_map=logical_to_physical_map,
            logical_replica_count=logical_replica_count,
        )

    def apply_experts(self, layer: torch.nn.Module, prepare_permute_result: PreparePermuteResult) -> torch.Tensor:
        hidden_states = prepare_permute_result.hidden_states_sorted_by_experts
        expert_tokens = prepare_permute_result.expert_tokens
        pertoken_scale = prepare_permute_result.dynamic_scale
        if pertoken_scale.dim() > 1:
            pertoken_scale = pertoken_scale.reshape(-1)
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        assert layer.moe_parallel_config.use_ep, "W4A8 only support ep"

        tuning_config = None

        gate_up_proj = torch_npu.npu_grouped_matmul(
            [hidden_states],
            [layer.w13_weight],
            bias=[layer.w13_weight_bias],
            scale=[layer.w13_weight_int4_scale],
            offset=None,
            antiquant_scale=None,
            antiquant_offset=None,
            per_token_scale=[pertoken_scale],
            group_list=expert_tokens,
            activation_input=None,
            activation_quant_scale=None,
            activation_quant_offset=None,
            split_item=3,
            group_type=0,
            group_list_type=1,
            act_type=0,
            tuning_config=tuning_config,
            output_dtype=torch.bfloat16)[0]

        fake_scale = torch.ones(layer.w13_weight_int4_scale.shape, dtype=torch.float32, device="npu").view(-1, layer.w13_weight_int4_scale.shape[-1])
        pertoken_scale = torch.ones(pertoken_scale.shape, dtype=torch.float32, device="npu")
        gate_up_proj, pertoken_scale = torch_npu.npu_dequant_swiglu_quant(
            gate_up_proj,
            weight_scale=fake_scale,
            activation_scale=pertoken_scale,
            bias=None,
            quant_scale=None,
            quant_offset=None,
            group_index=expert_tokens,
            activate_left=True,
            quant_mode=1)

        hidden_states_experts = torch_npu.npu_grouped_matmul(
            [gate_up_proj],
            [layer.w2_weight],
            scale=[layer.w2_weight_int4_scale],
            per_token_scale=[pertoken_scale],
            bias=[layer.w2_weight_bias],
            group_list=expert_tokens,
            split_item=3,
            output_dtype=torch.bfloat16,
            group_type=0,
            group_list_type=1,
            tuning_config=tuning_config)[0]

        return hidden_states_experts