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
    event = torch.npu.ExternalEvent()
    event.wait(stream)
    event.reset(stream)
    graph_params.events[num_tokens][layer_name] = event

    workspace = None
    if meta_data_const_args is None:
        # Legacy path: host-side workspace allocation (old operator package)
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
    # Store non-tensor metadata args for replay reconstruction
    if meta_data_const_args is not None:
        meta_data_scalar_args = {
            k: v for k, v in meta_data_const_args.items()
            if not isinstance(v, torch.Tensor)
        }
        local_const_args["meta_data_scalar_args"] = meta_data_scalar_args
    
    adjust_fia_graph_params_ref(local_const_args)
    graph_params.attn_params[num_tokens][layer_name] = local_const_args

    # metadata outside task group: meta_data as regular tensor input to .out()
    out_kwargs = dict(const_args)
    if meta_data_const_args is not None:
        meta_data = torch.ops.custom._npu_fused_infer_attention_sink_metadata(
            **meta_data_const_args
        )
        out_kwargs["meta_data"] = meta_data
    if workspace is not None:
        out_kwargs["workspace"] = workspace

    torch.npu.graph_task_group_begin(stream)
    result = torch.ops.custom.npu_fused_infer_attention_sink(**out_kwargs)
    handle = torch.npu.graph_task_group_end(stream)
    # copy outside task group: during replay, event sync ensures
    # task update completes before main stream reaches this copy
    attn_output.copy_(result[0])
    # Save captured output tensor reference so replay can route updated
    # results to the same graph-pool address (regular call, no .out())
    local_const_args["_captured_result_0"] = result[0]
    graph_params.handles[num_tokens][layer_name] = handle
