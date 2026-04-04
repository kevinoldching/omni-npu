import torch
from torch import nn
from transformers import PretrainedConfig

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mome import AggregateConv

import omni_custom_ops


@AggregateConv.register_oot
class NPUAggregateConv(AggregateConv):
    def forward(self, hidden_states: torch.Tensor, only_prefill=False, force_decode=False, short_prefill=False) -> torch.Tensor:
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            # V1 profile run
            return hidden_states
        attn_metadata = attn_metadata[self.attn_prefix]
        batch_descriptor = forward_context.batch_descriptor
        # FIXME: need new solution for short_prefill
        if only_prefill:
            # query_start_loc = attn_metadata.prefill.query_start_loc
            query_start_loc = forward_context.query_start_loc[attn_metadata.num_decodes:attn_metadata.num_reqs]
            cache_slot_id = forward_context.cache_slot_id[attn_metadata.num_decodes:attn_metadata.num_reqs]
            # cache_idx_offset = attn_metadata.num_decodes
        # elif force_decode:
        #     cache_slot_id = forward_context.cache_slot_id[:attn_metadata.num_decodes]
        elif short_prefill or force_decode:
            query_start_loc = forward_context.query_start_loc[:attn_metadata.num_decodes]
            cache_slot_id = forward_context.cache_slot_id[:attn_metadata.num_decodes]
            # cache_idx_offset = 0
        else:
            query_start_loc = attn_metadata.query_start_loc
            cache_slot_id = forward_context.cache_slot_id
            # cache_idx_offset = 0

        if (attn_metadata.num_prefills > 0 or not batch_descriptor.uniform or short_prefill) and not force_decode:
            conv_output = torch.ops.custom.npu_ai_infra_causal_conv1d_fn_add(
                hidden_states, 
                self.conv_weight, 
                conv_states = self.cache_states,
                query_start_loc = query_start_loc, 
                cache_indices = cache_slot_id, 
                initial_state_mode = forward_context.initial_state_mode % self.padding_mode,
                residual_connection = self.residual_connection,
                pad_slot_id = -1
            )
        else:
            conv_output = torch.ops.custom.npu_ai_infra_causal_conv1d_update_add(
                hidden_states, 
                self.conv_weight, 
                conv_states = self.cache_states,
                query_start_loc = query_start_loc, 
                cache_indices = cache_slot_id, 
                num_accepted_tokens = forward_context.num_accepted_tokens,
                residual_connection = self.residual_connection,
                pad_slot_id = -1
            )
        return conv_output
