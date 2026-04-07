# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from omni_npu.compilation.acl_graph import (
    get_graph_params,
    update_graph_params_workspaces,
    weak_ref_tensors,
)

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
        # New operator package: no .out() overload available.
        # Use persistent tensors instead of task groups so the graph
        # operator always reads from fixed addresses that we update
        # in-place before each replay().

        # Create persistent copies for dynamic inputs
        persistent_seq_qlen = const_args["actual_seq_qlen"].clone()
        persistent_seq_kvlen = const_args["actual_seq_kvlen"].clone()

        # Compute metadata using PERSISTENT tensors so embedded device
        # addresses point to long-lived memory (not temporaries)
        capture_meta_args = dict(meta_data_const_args)
        capture_meta_args["actual_seq_lengths"] = persistent_seq_qlen
        capture_meta_args["actual_seq_lengths_kv"] = persistent_seq_kvlen
        meta_data = torch.ops.custom._npu_fused_infer_attention_sink_metadata(
            **capture_meta_args
        )
        persistent_meta_data = meta_data.clone()

        # Build operator kwargs with persistent tensors
        out_kwargs = dict(const_args)
        out_kwargs["actual_seq_qlen"] = persistent_seq_qlen
        out_kwargs["actual_seq_kvlen"] = persistent_seq_kvlen
        out_kwargs["meta_data"] = persistent_meta_data

        # Store params (adjust first, then add persistent refs to avoid weak-ref)
        local_const_args = const_args.copy()
        local_const_args.update({
            "op_name": "npu_fused_infer_attention_sink",
            "attn_output": weak_ref_tensors(attn_output),
            "softmax_lse": weak_ref_tensors(softmax_lse),
        })
        meta_data_scalar_args = {
            k: v for k, v in meta_data_const_args.items()
            if not isinstance(v, torch.Tensor)
        }
        local_const_args["meta_data_scalar_args"] = meta_data_scalar_args
        adjust_fia_graph_params_ref(local_const_args)
        # Add persistent refs AFTER adjust so they won't be weak-reffed
        local_const_args["_persistent_seq_qlen"] = persistent_seq_qlen
        local_const_args["_persistent_seq_kvlen"] = persistent_seq_kvlen
        local_const_args["_persistent_meta_data"] = persistent_meta_data
        graph_params.attn_params[num_tokens][layer_name] = local_const_args

        # Operator call captured in graph (no task group, no event)
        result = torch.ops.custom.npu_fused_infer_attention_sink(**out_kwargs)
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

