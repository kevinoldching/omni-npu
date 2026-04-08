# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from omni_npu.compilation.acl_graph import (
    get_graph_params,
    update_graph_params_workspaces,
    weak_ref_tensors,
)
from vllm.forward_context import get_forward_context

import torch
import torch_npu

def adjust_fia_graph_params_ref(const_args):
    adjust_list = (
        "query",
        "key",
        "value",
        "query_rope",
        "key_rope",
        "block_table",
        "atten_mask",
        "key_sink", 
        "value_sink", 
        "key_rope_sink",
    )

    for adjust_item in adjust_list:
        if adjust_item in const_args and const_args[adjust_item] is not None:
            const_args[adjust_item] = weak_ref_tensors(const_args[adjust_item])

def capture_multi_fia_graph_size(
    attn_output,
    softmax_lse,
    num_tokens,
    const_args,
    layer_name,
    workspace_const_args=None,
):
    graph_params = get_graph_params()
    stream = torch_npu.npu.current_stream()
    event = torch.npu.ExternalEvent()
    event.wait(stream)
    event.reset(stream)
    graph_params.events[num_tokens][layer_name] = event

    workspace = graph_params.workspaces.get(num_tokens)
    if workspace is None:
        ws_args = workspace_const_args if workspace_const_args is not None else const_args
        workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            **ws_args
        )
        update_graph_params_workspaces(num_tokens, workspace)
            
    local_const_args = const_args.copy()
    local_const_args.update({
        "op_name": "npu_fused_infer_attention_score",
        "attn_output": weak_ref_tensors(attn_output),
        "softmax_lse": weak_ref_tensors(softmax_lse),
    })
    adjust_fia_graph_params_ref(local_const_args)
    graph_params.attn_params[num_tokens][layer_name] = local_const_args

    torch.npu.graph_task_group_begin(stream)
    torch_npu.npu_fused_infer_attention_score.out(
        **const_args, workspace=workspace, out=[attn_output, softmax_lse]
    )
    handle = torch.npu.graph_task_group_end(stream)
    graph_params.handles[num_tokens][layer_name] = handle

def capture_multi_fia_v2_graph_size(
    attn_output,
    softmax_lse,
    num_tokens,
    const_args,
    layer_name,
    workspace_const_args=None,
):
    graph_params = get_graph_params()
    stream = torch_npu.npu.current_stream()
    event = torch.npu.ExternalEvent()
    event.wait(stream)
    event.reset(stream)
    graph_params.events[num_tokens][layer_name] = event

    workspace = graph_params.workspaces.get(num_tokens)
    if workspace is None:
        ws_args = workspace_const_args if workspace_const_args is not None else const_args
        workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
            **ws_args
        )
        update_graph_params_workspaces(num_tokens, workspace)
            
    local_const_args = const_args.copy()
    local_const_args.update({
        "op_name": "npu_fused_infer_attention_score_v2",
        "attn_output": weak_ref_tensors(attn_output),
        "softmax_lse": weak_ref_tensors(softmax_lse),
    })
    
    adjust_fia_graph_params_ref(local_const_args)
    graph_params.attn_params[num_tokens][layer_name] = local_const_args

    torch.npu.graph_task_group_begin(stream)
    torch_npu.npu_fused_infer_attention_score_v2.out(
        **const_args, workspace=workspace, out=[attn_output, softmax_lse]
    )
    handle = torch.npu.graph_task_group_end(stream)
    graph_params.handles[num_tokens][layer_name] = handle

def capture_multi_fia_sink_graph_size(
    attn_output,
    softmax_lse,
    num_tokens,
    const_args,
    layer_name,
    workspace_const_args=None,
    meta_data_const_args=None,
):
    graph_params = get_graph_params()
    stream = torch_npu.npu.current_stream()

    if meta_data_const_args is not None:
        # Persistent tensor approach: use pre-allocated tensors whose
        # contents are updated via .copy_() before each replay.
        _persistent = getattr(get_forward_context(), 'persistent_seq_lens', None)
        if _persistent is not None:
            # Replace tensor seq_lens with persistent tensors (same memory
            # addresses across replays, contents updated via .copy_())
            meta_data_const_args = dict(meta_data_const_args)
            meta_data_const_args["actual_seq_lengths"] = _persistent["asl_i64"]
            meta_data_const_args["actual_seq_lengths_kv"] = _persistent["aslkv_i64"]
            const_args["actual_seq_qlen"] = _persistent["asl_i64"]
            const_args["actual_seq_kvlen"] = _persistent["aslkv_i64"]
        # Compute metadata once during capture, cache for all SWA layers
        meta_data_const_args["aic_core_num"] = 9
        meta_data_const_args["aiv_core_num"] = 18
        _fctx = get_forward_context()
        _cached = getattr(_fctx, '_cached_sink_metadata_capture', None)
        if _cached is None:
            meta_data = torch.ops.custom._npu_fused_infer_attention_sink_metadata(
                **meta_data_const_args
            )
            _fctx._cached_sink_metadata_capture = meta_data
        else:
            meta_data = _cached
        const_args["meta_data"] = meta_data
        torch.npu.set_stream_limit(stream, 9, 18)
        result = torch.ops.custom.npu_fused_infer_attention_sink(**const_args)
        torch.npu.reset_stream_limit(stream)
        attn_output.copy_(result[0])

    else:
        # Old operator package: event + task group + workspace
        event = torch.npu.ExternalEvent()
        event.wait(stream)
        event.reset(stream)
        graph_params.events[num_tokens][layer_name] = event

        workspace = graph_params.workspaces.get(num_tokens)
        if workspace is None:
            ws_args = workspace_const_args if workspace_const_args is not None else const_args
            workspace = torch.ops.custom._npu_fused_infer_attention_sink_get_max_workspace(
                **ws_args
            )
            update_graph_params_workspaces(num_tokens, workspace)

        local_const_args = const_args.copy()
        local_const_args.update({
            "op_name": "npu_fused_infer_attention_sink",
            "attn_output": weak_ref_tensors(attn_output),
            "softmax_lse": weak_ref_tensors(softmax_lse),
        })
        adjust_fia_graph_params_ref(local_const_args)
        graph_params.attn_params[num_tokens][layer_name] = local_const_args

        out_kwargs = dict(const_args)
        if workspace is not None:
            out_kwargs["workspace"] = workspace

        torch.npu.graph_task_group_begin(stream)
        torch.ops.custom.npu_fused_infer_attention_sink.out(
            **out_kwargs, out=[attn_output, softmax_lse]
        )
        handle = torch.npu.graph_task_group_end(stream)
        graph_params.handles[num_tokens][layer_name] = handle

