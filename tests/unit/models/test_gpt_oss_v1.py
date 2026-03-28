# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import importlib
import importlib.machinery
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
import types

import pytest
import torch
from vllm.model_executor.models.interfaces import supports_eagle3


def import_gpt_oss_module(monkeypatch):
    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo_root / "src"))
    if not hasattr(torch, "npu"):
        monkeypatch.setattr(
            torch, "npu", SimpleNamespace(config=SimpleNamespace()), raising=False
        )
    if not hasattr(torch.npu, "config"):
        torch.npu.config = SimpleNamespace()
    if not hasattr(torch.npu, "is_available"):
        torch.npu.is_available = lambda: False
    if not hasattr(torch.npu, "NPUGraph"):
        torch.npu.NPUGraph = type("NPUGraph", (), {})
    if not hasattr(torch.npu, "Stream"):
        torch.npu.Stream = type("Stream", (), {})
    if not hasattr(torch.npu, "ExternalEvent"):
        torch.npu.ExternalEvent = type("ExternalEvent", (), {})

    torch_npu_mod = types.ModuleType("torch_npu")
    torch_npu_mod.__spec__ = importlib.machinery.ModuleSpec("torch_npu", loader=None)
    npu_fusion_attention_mod = types.ModuleType("torch_npu.npu_fusion_attention")
    npu_c_mod = types.ModuleType("torch_npu._C")
    npu_task_group_handle_mod = types.ModuleType("torch_npu._C._NPUTaskGroupHandle")
    torch_npu_mod.npu_fusion_attention = npu_fusion_attention_mod
    npu_c_mod._NPUTaskGroupHandle = npu_task_group_handle_mod
    torch_npu_mod._C = npu_c_mod
    monkeypatch.setitem(
        sys.modules,
        "omni_training_custom_ops",
        types.ModuleType("omni_training_custom_ops"),
    )
    monkeypatch.setitem(
        sys.modules,
        "omni_custom_ops",
        types.ModuleType("omni_custom_ops"),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu_mod)
    monkeypatch.setitem(sys.modules, "torch_npu.npu_fusion_attention", npu_fusion_attention_mod)
    monkeypatch.setitem(sys.modules, "torch_npu._C", npu_c_mod)
    monkeypatch.setitem(sys.modules, "torch_npu._C._NPUTaskGroupHandle", npu_task_group_handle_mod)

    omni_pkg = types.ModuleType("omni_npu")
    omni_pkg.__path__ = [str(repo_root / "src" / "omni_npu")]
    monkeypatch.setitem(sys.modules, "omni_npu", omni_pkg)
    omni_v1_pkg = types.ModuleType("omni_npu.v1")
    omni_v1_pkg.__path__ = [str(repo_root / "src" / "omni_npu" / "v1")]
    monkeypatch.setitem(sys.modules, "omni_npu.v1", omni_v1_pkg)
    omni_models_pkg = types.ModuleType("omni_npu.v1.models")
    omni_models_pkg.__path__ = [str(repo_root / "src" / "omni_npu" / "v1" / "models")]
    monkeypatch.setitem(sys.modules, "omni_npu.v1.models", omni_models_pkg)

    return importlib.import_module("omni_npu.v1.models.gpt_oss.gpt_oss")


@pytest.mark.unit
@pytest.mark.parametrize("moe_name_style", ["legacy", "new", "mixed"])
def test_gpt_oss_model_load_weights_remap_and_permute(monkeypatch, moe_name_style):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    GptOssModel = gpt_oss_mod.GptOssModel

    model = GptOssModel.__new__(GptOssModel)
    model.config = SimpleNamespace(
        num_attention_heads=4,
        intermediate_size=3,
        num_local_experts=4,
    )
    model.parallel_config = SimpleNamespace(enable_expert_parallel=True)

    qkv_w = torch.nn.Parameter(torch.zeros(8, 2, dtype=torch.bfloat16), requires_grad=False)
    qkv_b = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16), requires_grad=False)
    sinks = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)
    w13_weight = torch.nn.Parameter(torch.zeros(2, 6, 2, dtype=torch.int8), requires_grad=False)
    w2_weight = torch.nn.Parameter(torch.zeros(2, 2, 3, dtype=torch.int8), requires_grad=False)
    w13_scale = torch.nn.Parameter(torch.zeros(2, 6, 1, dtype=torch.float32), requires_grad=False)
    w2_scale = torch.nn.Parameter(torch.zeros(2, 2, 1, dtype=torch.float32), requires_grad=False)
    w13_bias = torch.nn.Parameter(torch.zeros(2, 6, dtype=torch.bfloat16), requires_grad=False)
    w2_bias = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16), requires_grad=False)

    def qkv_loader(param, loaded_weight, shard_id):
        if shard_id == "q":
            start, size = 0, 4
        elif shard_id == "k":
            start, size = 4, 2
        else:
            start, size = 6, 2
        param.data[start : start + size].copy_(loaded_weight)

    qkv_w.weight_loader = qkv_loader
    qkv_b.weight_loader = qkv_loader

    params = {
        "layers.0.self_attn.qkv_proj.weight": qkv_w,
        "layers.0.self_attn.qkv_proj.bias": qkv_b,
        "layers.0.self_attn.sinks": sinks,
        "layers.0.mlp.experts.w13_weight": w13_weight,
        "layers.0.mlp.experts.w2_weight": w2_weight,
        "layers.0.mlp.experts.w13_weight_scale": w13_scale,
        "layers.0.mlp.experts.w2_weight_scale": w2_scale,
        "layers.0.mlp.experts.w13_bias": w13_bias,
        "layers.0.mlp.experts.w2_bias": w2_bias,
    }
    model.named_parameters = lambda remove_duplicate=False: params.items()

    ep_size = 2
    ep_rank = 1
    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        gpt_oss_mod,
        "get_ep_group",
        lambda: SimpleNamespace(world_size=ep_size, rank_in_group=ep_rank),
    )
    monkeypatch.setattr(gpt_oss_mod, "is_pp_missing_parameter", lambda name, _: False)

    q_weight = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
    k_weight = torch.arange(100, 104, dtype=torch.bfloat16).view(2, 2)
    v_weight = torch.arange(200, 204, dtype=torch.bfloat16).view(2, 2)
    q_bias = torch.arange(4, dtype=torch.bfloat16)
    k_bias = torch.arange(10, 12, dtype=torch.bfloat16)
    v_bias = torch.arange(20, 22, dtype=torch.bfloat16)
    sinks_weight = torch.arange(30, 34, dtype=torch.bfloat16)
    w13_ckpt = torch.arange(4 * 2 * 6, dtype=torch.int32).to(torch.int8).view(4, 2, 6)
    w2_ckpt = torch.arange(4 * 3 * 2, dtype=torch.int32).to(torch.int8).view(4, 3, 2)
    w13_scale_ckpt = torch.arange(24, dtype=torch.float32).view(4, 1, 6)
    w2_scale_ckpt = torch.arange(8, dtype=torch.float32).view(4, 1, 2)
    w13_bias_ckpt = torch.arange(24, dtype=torch.bfloat16).view(4, 6)
    w2_bias_ckpt = torch.arange(8, dtype=torch.bfloat16).view(4, 2)

    if moe_name_style == "legacy":
        w13_weight_name = "model.layers.0.mlp.experts.gate_up_proj.weight"
        w2_weight_name = "model.layers.0.mlp.experts.down_proj.weight"
        w13_bias_name = "model.layers.0.mlp.experts.gate_up_proj.bias"
        w2_bias_name = "model.layers.0.mlp.experts.down_proj.bias"
    elif moe_name_style == "new":
        w13_weight_name = "model.layers.0.mlp.experts.gate_up_proj"
        w2_weight_name = "model.layers.0.mlp.experts.down_proj"
        w13_bias_name = "model.layers.0.mlp.experts.gate_up_proj_bias"
        w2_bias_name = "model.layers.0.mlp.experts.down_proj_bias"
    else:
        w13_weight_name = "model.layers.0.mlp.experts.gate_up_proj"
        w2_weight_name = "model.layers.0.mlp.experts.down_proj.weight"
        w13_bias_name = "model.layers.0.mlp.experts.gate_up_proj_bias"
        w2_bias_name = "model.layers.0.mlp.experts.down_proj.bias"

    loaded = model.load_weights(
        [
            ("model.layers.0.self_attn.q_proj.weight", q_weight),
            ("model.layers.0.self_attn.k_proj.weight", k_weight),
            ("model.layers.0.self_attn.v_proj.weight", v_weight),
            ("model.layers.0.self_attn.q_proj.bias", q_bias),
            ("model.layers.0.self_attn.k_proj.bias", k_bias),
            ("model.layers.0.self_attn.v_proj.bias", v_bias),
            ("model.layers.0.self_attn.sinks", sinks_weight),
            (w13_weight_name, w13_ckpt),
            (w2_weight_name, w2_ckpt),
            ("model.layers.0.mlp.experts.gate_up_proj.scale", w13_scale_ckpt),
            ("model.layers.0.mlp.experts.down_proj.scale", w2_scale_ckpt),
            (w13_bias_name, w13_bias_ckpt),
            (w2_bias_name, w2_bias_ckpt),
        ]
    )

    assert "layers.0.self_attn.qkv_proj.weight" in loaded
    assert "layers.0.self_attn.qkv_proj.bias" in loaded
    assert "layers.0.self_attn.sinks" in loaded
    assert "layers.0.mlp.experts.w13_weight" in loaded
    assert "layers.0.mlp.experts.w2_weight" in loaded
    assert "layers.0.mlp.experts.w13_weight_scale" in loaded
    assert "layers.0.mlp.experts.w2_weight_scale" in loaded
    assert "layers.0.mlp.experts.w13_bias" in loaded
    assert "layers.0.mlp.experts.w2_bias" in loaded

    assert torch.equal(qkv_w, torch.cat([q_weight, k_weight, v_weight], dim=0))
    assert torch.equal(qkv_b, torch.cat([q_bias, k_bias, v_bias], dim=0))
    assert torch.equal(sinks, sinks_weight)

    experts_per_rank = model.config.num_local_experts // ep_size
    ep_rank_start = ep_rank * experts_per_rank
    ep_rank_end = (ep_rank + 1) * experts_per_rank
    assert ep_rank_end <= w13_ckpt.shape[0]

    expected_w13 = w13_ckpt[ep_rank_start:ep_rank_end].permute(0, 2, 1).contiguous()
    expected_w2 = w2_ckpt[ep_rank_start:ep_rank_end].permute(0, 2, 1).contiguous()
    expected_w13_scale = w13_scale_ckpt[ep_rank_start:ep_rank_end].permute(0, 2, 1).contiguous()
    expected_w2_scale = w2_scale_ckpt[ep_rank_start:ep_rank_end].permute(0, 2, 1).contiguous()
    expected_w13_bias = w13_bias_ckpt[ep_rank_start:ep_rank_end]
    expected_w2_bias = w2_bias_ckpt[ep_rank_start:ep_rank_end]

    assert torch.equal(w13_weight, expected_w13)
    assert torch.equal(w2_weight, expected_w2)
    assert torch.equal(w13_scale, expected_w13_scale)
    assert torch.equal(w2_scale, expected_w2_scale)
    assert torch.equal(w13_bias, expected_w13_bias)
    assert torch.equal(w2_bias, expected_w2_bias)


@pytest.mark.unit
def test_gpt_oss_model_load_weights_tensor_parallel_and_skip_paths(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    GptOssModel = gpt_oss_mod.GptOssModel

    model = GptOssModel.__new__(GptOssModel)
    model.config = SimpleNamespace(
        num_attention_heads=4,
        intermediate_size=5,
        num_local_experts=2,
    )
    model.parallel_config = SimpleNamespace(enable_expert_parallel=False)

    sinks = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)
    w13_weight = torch.nn.Parameter(torch.zeros(2, 4, 2, dtype=torch.int8), requires_grad=False)
    w2_weight = torch.nn.Parameter(torch.zeros(2, 3, 2, dtype=torch.int8), requires_grad=False)
    w13_scale = torch.nn.Parameter(torch.zeros(2, 4, 1, dtype=torch.float32), requires_grad=False)
    w2_scale = torch.nn.Parameter(torch.zeros(2, 3, 1, dtype=torch.float32), requires_grad=False)
    w13_bias = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16), requires_grad=False)
    w2_bias = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16), requires_grad=False)
    dense_weight = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float32), requires_grad=False)

    params = {
        "layers.0.self_attn.sinks": sinks,
        "layers.0.mlp.experts.w13_weight": w13_weight,
        "layers.0.mlp.experts.w2_weight": w2_weight,
        "layers.0.mlp.experts.w13_weight_scale": w13_scale,
        "layers.0.mlp.experts.w2_weight_scale": w2_scale,
        "layers.0.mlp.experts.w13_bias": w13_bias,
        "layers.0.mlp.experts.w2_bias": w2_bias,
        "layers.0.dense.weight": dense_weight,
    }
    model.named_parameters = lambda remove_duplicate=False: params.items()

    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        gpt_oss_mod,
        "get_ep_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(
        gpt_oss_mod,
        "is_pp_missing_parameter",
        lambda name, _: name == "layers.0.skip.weight",
    )

    w13_ckpt = torch.arange(2 * 2 * 10, dtype=torch.int32).to(torch.int8).view(2, 2, 10)
    w2_ckpt = torch.arange(2 * 5 * 3, dtype=torch.int32).to(torch.int8).view(2, 5, 3)
    w13_scale_ckpt = torch.arange(20, dtype=torch.float32).view(2, 1, 10)
    w2_scale_ckpt = torch.arange(6, dtype=torch.float32).view(2, 1, 3)
    w13_bias_ckpt = torch.arange(20, dtype=torch.bfloat16).view(2, 10)
    w2_bias_ckpt = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    sinks_ckpt = torch.arange(4, dtype=torch.bfloat16)
    dense_ckpt = torch.arange(9, dtype=torch.float32).view(3, 3)

    loaded = model.load_weights(
        [
            ("model.layers.0.mlp.experts.gate_up_proj", w13_ckpt),
            ("model.layers.0.mlp.experts.down_proj.weight", w2_ckpt),
            ("model.layers.0.mlp.experts.gate_up_proj.scale", w13_scale_ckpt),
            ("model.layers.0.mlp.experts.down_proj.scale", w2_scale_ckpt),
            ("model.layers.0.mlp.experts.gate_up_proj_bias", w13_bias_ckpt),
            ("model.layers.0.mlp.experts.down_proj_bias", w2_bias_ckpt),
            ("model.layers.0.self_attn.sinks", sinks_ckpt),
            ("model.layers.0.dense.weight", dense_ckpt),
            ("model.layers.0.rotary_emb.inv_freq", torch.ones(1, dtype=torch.float32)),
            ("model.layers.0.skip.weight", torch.ones(1, dtype=torch.float32)),
        ]
    )

    assert loaded == {
        "layers.0.mlp.experts.w13_weight",
        "layers.0.mlp.experts.w2_weight",
        "layers.0.mlp.experts.w13_weight_scale",
        "layers.0.mlp.experts.w2_weight_scale",
        "layers.0.mlp.experts.w13_bias",
        "layers.0.mlp.experts.w2_bias",
        "layers.0.self_attn.sinks",
        "layers.0.dense.weight",
    }

    assert torch.equal(sinks, sinks_ckpt[2:4])
    assert torch.equal(w13_weight, w13_ckpt[:, :, 6:10].permute(0, 2, 1).contiguous())
    assert torch.equal(w2_weight, w2_ckpt[:, 3:5, :].permute(0, 2, 1).contiguous())
    assert torch.equal(
        w13_scale,
        w13_scale_ckpt[:, :, 6:10].permute(0, 2, 1).contiguous(),
    )
    assert torch.equal(w2_scale, w2_scale_ckpt.permute(0, 2, 1).contiguous())
    assert torch.equal(w13_bias, w13_bias_ckpt[:, 6:10])
    assert torch.equal(w2_bias, torch.zeros_like(w2_bias_ckpt))
    assert torch.equal(dense_weight, dense_ckpt)


@pytest.mark.unit
def test_gpt_oss_attention_flashcomm_transform_overrides(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)

    class DummyFlashLinear:
        def __init__(self, *args, **kwargs):
            self.x_transform = "INIT_X"
            self.y_transform = "INIT_Y"

    class DummyRope:
        rotary_dim = 64
        is_neox_style = True

    class DummyAttention:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, q, k, v):
            return q

    rope_call_kwargs = {}

    def fake_get_rope(*args, **kwargs):
        rope_call_kwargs.update(kwargs)
        return DummyRope()

    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(gpt_oss_mod, "QKVParallelFlashCommLinear", DummyFlashLinear)
    monkeypatch.setattr(gpt_oss_mod, "RowParallelFlashCommLinear", DummyFlashLinear)
    monkeypatch.setattr(gpt_oss_mod, "get_rope", fake_get_rope)
    monkeypatch.setattr(gpt_oss_mod, "Attention", DummyAttention)

    cfg = SimpleNamespace(
        head_dim=64,
        rope_parameters={
            "rope_theta": 150000.0,
            "factor": 8.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "attn_factor": 1.1,
            "extrapolation_factor": 1.0,
            "apply_yarn_scaling": True,
            "truncate": True,
        },
        max_position_embeddings=131072,
        sliding_window=128,
        layer_types=None,
    )

    attn = gpt_oss_mod.GptOssAttention(
        config=cfg,
        hidden_size=2880,
        num_heads=64,
        num_kv_heads=8,
        model_config=None,
        cache_config=None,
        quant_config=None,
        prefix="layers.0.self_attn",
    )

    assert attn.qkv_proj.x_transform == "NoOp"
    assert attn.qkv_proj.y_transform == "NoOp"
    assert attn.o_proj.x_transform == "NoOp"
    assert attn.o_proj.y_transform == "AllReduce"
    assert rope_call_kwargs["rope_parameters"]["rope_type"] == "yarn"
    assert rope_call_kwargs["rope_parameters"]["attn_factor"] == 1.1
    assert rope_call_kwargs["rope_parameters"]["apply_yarn_scaling"] is True


@pytest.mark.unit
def test_gpt_oss_attention_init_respects_layer_types_and_tp_kv_heads(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    attn_init_kwargs = {}

    class DummyFlashLinear:
        def __init__(self, *args, **kwargs):
            self.x_transform = "INIT_X"
            self.y_transform = "INIT_Y"

    class DummyRope:
        rotary_dim = 64
        is_neox_style = True

    class DummyAttention:
        def __init__(self, *args, **kwargs):
            attn_init_kwargs.update(kwargs)

        def __call__(self, q, k, v):
            return q

    monkeypatch.setattr(gpt_oss_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(gpt_oss_mod, "QKVParallelFlashCommLinear", DummyFlashLinear)
    monkeypatch.setattr(gpt_oss_mod, "RowParallelFlashCommLinear", DummyFlashLinear)
    monkeypatch.setattr(gpt_oss_mod, "get_rope", lambda *args, **kwargs: DummyRope())
    monkeypatch.setattr(gpt_oss_mod, "Attention", DummyAttention)

    cfg = SimpleNamespace(
        head_dim=64,
        rope_parameters={},
        max_position_embeddings=1024,
        sliding_window=128,
        layer_types=["full_attention"],
    )

    attn = gpt_oss_mod.GptOssAttention(
        config=cfg,
        hidden_size=2880,
        num_heads=64,
        num_kv_heads=8,
        model_config=None,
        cache_config=None,
        quant_config=None,
        prefix="layers.0.self_attn",
    )

    assert attn.num_heads == 8
    assert attn.num_kv_heads == 1
    assert attn.next_layer is None
    assert attn_init_kwargs["per_layer_sliding_window"] is None


@pytest.mark.unit
def test_gpt_oss_attention_apply_rotary_emb_uses_torch_npu(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    attn = gpt_oss_mod.GptOssAttention.__new__(gpt_oss_mod.GptOssAttention)
    attn.head_dim = 4
    attn.rotary_emb = SimpleNamespace(rotary_dim=2)

    rotary_calls = []

    def fake_rotary_mul(x, cos, sin, rotary_mode):
        rotary_calls.append((x.clone(), cos, sin, rotary_mode))
        return x + (10 if len(rotary_calls) == 1 else 20)

    monkeypatch.setattr(gpt_oss_mod.torch_npu, "npu_rotary_mul", fake_rotary_mul, raising=False)

    query = torch.arange(16, dtype=torch.float32).view(2, 8)
    key = torch.arange(8, dtype=torch.float32).view(2, 4)
    cos = torch.randn(2, 1, 1, 2)
    sin = torch.randn(2, 1, 1, 2)

    query_out, key_out = attn._apply_rotary_emb(query, key, cos, sin)

    expected_query = query.view(2, 2, 4).clone()
    expected_query[..., :2] += 10
    expected_key = key.view(2, 1, 4).clone()
    expected_key[..., :2] += 20

    assert len(rotary_calls) == 2
    assert rotary_calls[0][0].shape == (2, 2, 1, 2)
    assert rotary_calls[1][0].shape == (2, 1, 1, 2)
    assert rotary_calls[0][1] is cos
    assert rotary_calls[0][2] is sin
    assert rotary_calls[0][3] == "half"
    assert torch.equal(query_out, expected_query.reshape(query.shape))
    assert torch.equal(key_out, expected_key.reshape(key.shape))


@pytest.mark.unit
def test_gpt_oss_attention_forward_passes_next_layer(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    attn = gpt_oss_mod.GptOssAttention.__new__(gpt_oss_mod.GptOssAttention)
    attn.q_size = 4
    attn.kv_size = 2

    qkv = torch.arange(16, dtype=torch.float32).view(2, 8)
    rotary_calls = {}
    o_proj_calls = {}
    next_layer = [object(), object()]
    attn.next_layer = next_layer

    class DummyQKVProj:
        def __call__(self, hidden_states):
            return qkv, None

    def fake_apply_rotary(q, k, cos, sin):
        rotary_calls["q"] = q.clone()
        rotary_calls["k"] = k.clone()
        rotary_calls["cos"] = cos
        rotary_calls["sin"] = sin
        return q + 1, k + 2

    class DummyOutProj:
        def __call__(self, attn_output, next_layer=None):
            o_proj_calls["attn_output"] = attn_output.clone()
            o_proj_calls["next_layer"] = next_layer
            return attn_output + 5, None

    attn.qkv_proj = DummyQKVProj()
    attn._apply_rotary_emb = fake_apply_rotary
    attn.attn = lambda q, k, v: torch.cat([q, k, v], dim=-1)
    attn.o_proj = DummyOutProj()

    cos = object()
    sin = object()
    output = attn.forward(torch.randn(2, 3), cos, sin)

    expected_q = qkv[:, :4]
    expected_k = qkv[:, 4:6]
    expected_v = qkv[:, 6:8]
    expected_attn_output = torch.cat([expected_q + 1, expected_k + 2, expected_v], dim=-1)

    assert torch.equal(rotary_calls["q"], expected_q)
    assert torch.equal(rotary_calls["k"], expected_k)
    assert rotary_calls["cos"] is cos
    assert rotary_calls["sin"] is sin
    assert torch.equal(o_proj_calls["attn_output"], expected_attn_output)
    assert o_proj_calls["next_layer"] is next_layer
    assert torch.equal(output, expected_attn_output + 5)


@pytest.mark.unit
def test_gpt_oss_moe_init_binds_prefetch_hook(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    router_calls = {}
    experts_kwargs = {}

    class DummyExperts:
        def __init__(self, *args, **kwargs):
            experts_kwargs.update(kwargs)

    def fake_router(*args, **kwargs):
        router_calls["args"] = args
        router_calls["kwargs"] = kwargs
        return "ROUTER"

    monkeypatch.setattr(gpt_oss_mod, "ReplicatedLinear", fake_router)
    monkeypatch.setattr(gpt_oss_mod, "NPUFusedMoE", DummyExperts)

    cfg = SimpleNamespace(
        hidden_size=128,
        num_local_experts=4,
        num_experts_per_tok=2,
        intermediate_size=256,
        swiglu_limit=0.75,
    )
    parallel_config = SimpleNamespace(use_sequence_parallel_moe=True)

    moe = gpt_oss_mod.GptOssMoE(
        config=cfg,
        quant_config="QUANT",
        parallel_config=parallel_config,
        prefix="layers.0.mlp",
    )

    assert moe.router == "ROUTER"
    assert moe.is_sequence_parallel is True
    assert router_calls["args"] == (128, 4)
    assert router_calls["kwargs"] == {
        "bias": True,
        "quant_config": None,
        "prefix": "layers.0.mlp.router",
    }
    assert experts_kwargs["gate"] == "ROUTER"
    assert experts_kwargs["num_experts"] == 4
    assert experts_kwargs["top_k"] == 2
    assert experts_kwargs["hidden_size"] == 128
    assert experts_kwargs["intermediate_size"] == 256
    assert experts_kwargs["quant_config"] == "QUANT"
    assert experts_kwargs["prefix"] == "layers.0.mlp.experts"
    assert experts_kwargs["is_sequence_parallel"] is True
    assert moe.experts.swiglu_limit == 0.75
    assert moe.experts.glu_alpha == 1.702
    assert moe.experts.glu_bias == 1.0
    assert moe.experts.prefetch_moe.__self__ is moe.experts
    assert moe.experts.prefetch_moe.__func__ is gpt_oss_mod.GptOssMoE.prefetch_moe


@pytest.mark.unit
def test_gpt_oss_moe_prefetch_moe_uses_prefetch_sizes(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    trigger = torch.randn(2, 3)
    calls = []

    experts = SimpleNamespace(
        min_prefetch_size=11,
        w13_weight="W13",
        w2_weight="W2",
        prefetch_weight=lambda weight, trigger_tensor, size: calls.append(
            (weight, trigger_tensor, size)
        ),
    )

    gpt_oss_mod.GptOssMoE.prefetch_moe(
        experts,
        trigger,
        prefetch_experts=False,
        prefetch_shared_experts=False,
    )
    assert calls == []

    gpt_oss_mod.GptOssMoE.prefetch_moe(experts, trigger)
    assert calls == [("W13", trigger, 11), ("W2", trigger, 11)]

    experts.expert_gate_up_prefetch = 3
    experts.expert_down_prefetch = 5
    gpt_oss_mod.GptOssMoE.prefetch_moe(experts, trigger)
    assert calls[-2:] == [("W13", trigger, 3), ("W2", trigger, 5)]


@pytest.mark.unit
def test_gpt_oss_moe_forward_sequence_parallel(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    moe = gpt_oss_mod.GptOssMoE.__new__(gpt_oss_mod.GptOssMoE)
    moe.is_sequence_parallel = True

    capture = {}

    def fake_chunk(hidden_states):
        capture["chunk_input"] = hidden_states.clone()
        return hidden_states[:2]

    def fake_experts(*, hidden_states, router_logits):
        capture["experts_input"] = hidden_states.clone()
        capture["router_logits"] = router_logits
        return hidden_states + 1

    def fake_all_gather(hidden_states, dim):
        capture["all_gather_input"] = hidden_states.clone()
        capture["all_gather_dim"] = dim
        return torch.cat([hidden_states, hidden_states + 10], dim=0)

    monkeypatch.setattr(gpt_oss_mod, "sequence_parallel_chunk", fake_chunk)
    monkeypatch.setattr(gpt_oss_mod, "tensor_model_parallel_all_gather", fake_all_gather)
    moe.experts = fake_experts

    hidden_states = torch.arange(8, dtype=torch.float32).view(4, 2)
    output = moe.forward(hidden_states)

    assert torch.equal(capture["chunk_input"], hidden_states)
    assert torch.equal(capture["experts_input"], hidden_states[:2])
    assert capture["router_logits"] is None
    assert torch.equal(capture["all_gather_input"], hidden_states[:2] + 1)
    assert capture["all_gather_dim"] == 0
    assert torch.equal(
        output,
        torch.cat([hidden_states[:2] + 1, hidden_states[:2] + 11], dim=0),
    )


@pytest.mark.unit
def test_gpt_oss_decoder_layer_forward_handles_residual_paths(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    layer = gpt_oss_mod.GptOssDecoderLayer.__new__(gpt_oss_mod.GptOssDecoderLayer)

    calls = {"input_norm": [], "attn": [], "post_norm": [], "mlp": []}

    class DummyInputNorm:
        def __call__(self, *args):
            calls["input_norm"].append(args)
            if len(args) == 1:
                return args[0] + 1
            return args[0] + 2, args[1] + 3

    class DummyPostNorm:
        def __call__(self, hidden_states, residual):
            calls["post_norm"].append((hidden_states.clone(), residual.clone()))
            return hidden_states + 4, residual + 5

    layer.input_layernorm = DummyInputNorm()
    layer.self_attn = lambda hidden_states, cos, sin: calls["attn"].append(
        (hidden_states.clone(), cos, sin)
    ) or (hidden_states + 6)
    layer.post_attention_layernorm = DummyPostNorm()
    layer.mlp = lambda hidden_states: calls["mlp"].append(hidden_states.clone()) or (
        hidden_states + 7
    )

    hidden_states = torch.tensor([[1.0]])
    residual = torch.tensor([[2.0]])
    cos = object()
    sin = object()

    output, output_residual = layer.forward(hidden_states, cos, sin, None)
    assert torch.equal(output, torch.tensor([[19.0]]))
    assert torch.equal(output_residual, torch.tensor([[6.0]]))

    output, output_residual = layer.forward(hidden_states, cos, sin, residual)
    assert torch.equal(output, torch.tensor([[20.0]]))
    assert torch.equal(output_residual, torch.tensor([[10.0]]))
    assert len(calls["input_norm"]) == 2
    assert calls["attn"][0][1] is cos
    assert calls["attn"][0][2] is sin


@pytest.mark.unit
def test_gpt_oss_for_causal_lm_supports_eagle3(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)
    assert supports_eagle3(model)


@pytest.mark.unit
def test_gpt_oss_for_causal_lm_aux_layer_helpers(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)
    model.model = SimpleNamespace(aux_hidden_state_layers=(), layers=[object()] * 10)

    model.set_aux_hidden_state_layers((1, 3, 5))

    assert model.model.aux_hidden_state_layers == (1, 3, 5)
    assert model.get_eagle3_aux_hidden_state_layers() == (2, 5, 7)


@pytest.mark.unit
def test_gpt_oss_model_forward_returns_aux_hidden_states(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)

    positions_seen = []

    class DummyRotary:
        def get_cos_sin(self, positions):
            positions_seen.append(positions.clone())
            return "COS", "SIN"

    class DummyLayer:
        def __init__(self):
            self.self_attn = SimpleNamespace(rotary_emb=DummyRotary())
            self.calls = []

        def __call__(self, hidden_states, cos, sin, residual):
            self.calls.append((hidden_states.clone(), cos, sin, residual))
            if residual is None:
                residual = torch.zeros_like(hidden_states)
            return hidden_states + 1, residual

    class DummyNorm:
        def __call__(self, hidden_states, residual):
            return hidden_states, residual

    model.start_layer = 0
    model.end_layer = 3
    model.layers = [DummyLayer(), DummyLayer(), DummyLayer()]
    model.aux_hidden_state_layers = (0, 2)
    model.norm = DummyNorm()

    monkeypatch.setattr(
        gpt_oss_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    outputs = model.forward(
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=torch.zeros(1, dtype=torch.long),
        inputs_embeds=torch.tensor([[1.0]]),
    )

    hidden_states, aux_hidden_states = outputs
    assert torch.equal(hidden_states, torch.tensor([[4.0]]))
    assert len(aux_hidden_states) == 2
    assert torch.equal(aux_hidden_states[0], torch.tensor([[1.0]]))
    assert torch.equal(aux_hidden_states[1], torch.tensor([[3.0]]))
    assert len(positions_seen) == 1
    assert torch.equal(positions_seen[0], torch.zeros(1, dtype=torch.long))
    for idx, layer in enumerate(model.layers):
        assert layer.calls[0][1] == "COS"
        assert layer.calls[0][2] == "SIN"
        if idx == 0:
            assert layer.calls[0][3] is None
        else:
            assert torch.equal(layer.calls[0][3], torch.zeros(1, 1))

    model.aux_hidden_state_layers = tuple()
    outputs = model.forward(
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=torch.zeros(1, dtype=torch.long),
        inputs_embeds=torch.tensor([[1.0]]),
    )
    assert torch.equal(outputs, torch.tensor([[4.0]]))


@pytest.mark.unit
def test_gpt_oss_model_prefetch_post_load_sets_prefetch_targets(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)

    def make_layer(ep_size):
        qkv_proj = SimpleNamespace(weight=torch.tensor([ep_size], dtype=torch.float32))
        o_proj = SimpleNamespace(weight=torch.tensor([ep_size + 1], dtype=torch.float32))
        return SimpleNamespace(
            self_attn=SimpleNamespace(qkv_proj=qkv_proj, o_proj=o_proj, next_layer="stale"),
            mlp=SimpleNamespace(
                experts=SimpleNamespace(
                    ep_size=ep_size,
                    attn_prefetch=99,
                    expert_gate_up_prefetch=98,
                    expert_down_prefetch=97,
                    prefetch_tensors_map={"stale": 1},
                )
            ),
        )

    layer0 = make_layer(65)
    layer1 = make_layer(1)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [layer0, layer1]

    monkeypatch.setattr(
        gpt_oss_mod.model_extra_config,
        "operator_opt_config",
        SimpleNamespace(
            enable_prefetch=True,
            attn_prefetch=3,
            expert_gate_up_prefetch=5,
            expert_down_prefetch=7,
        ),
    )

    model.prefetch_post_load()

    assert layer0.self_attn.next_layer == [layer1.self_attn.qkv_proj, layer1.self_attn.o_proj]
    assert layer0.mlp.experts.attn_prefetch == 3
    assert layer0.mlp.experts.expert_gate_up_prefetch == 5
    assert layer0.mlp.experts.expert_down_prefetch == 7
    assert layer0.mlp.experts.prefetch_tensors_map == {
        "qkv_proj_weight": (layer1.self_attn.qkv_proj.weight, 3),
        "o_proj_weight": (layer1.self_attn.o_proj.weight, 3),
    }
    assert layer1.self_attn.next_layer is None
    assert layer1.mlp.experts.attn_prefetch == 0
    assert layer1.mlp.experts.expert_gate_up_prefetch == 0
    assert layer1.mlp.experts.expert_down_prefetch == 0
    assert layer1.mlp.experts.prefetch_tensors_map == {}


@pytest.mark.unit
def test_gpt_oss_model_prefetch_post_load_skips_missing_layers(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)

    class DummyMissingLayer:
        pass

    def make_layer():
        return SimpleNamespace(
            self_attn=SimpleNamespace(next_layer="stale"),
            mlp=SimpleNamespace(
                experts=SimpleNamespace(
                    ep_size=32,
                    attn_prefetch=9,
                    expert_gate_up_prefetch=8,
                    expert_down_prefetch=7,
                    prefetch_tensors_map={"stale": 1},
                )
            ),
        )

    missing_layer = DummyMissingLayer()
    layer1 = make_layer()
    model.start_layer = 0
    model.end_layer = 3
    model.layers = [missing_layer, layer1, DummyMissingLayer()]

    monkeypatch.setattr(gpt_oss_mod, "PPMissingLayer", DummyMissingLayer)
    monkeypatch.setattr(
        gpt_oss_mod.model_extra_config,
        "operator_opt_config",
        SimpleNamespace(
            enable_prefetch=True,
            attn_prefetch=4,
            expert_gate_up_prefetch=6,
            expert_down_prefetch=8,
        ),
    )

    model.prefetch_post_load()

    assert layer1.self_attn.next_layer is None
    assert layer1.mlp.experts.attn_prefetch == 0
    assert layer1.mlp.experts.expert_gate_up_prefetch == 0
    assert layer1.mlp.experts.expert_down_prefetch == 0
    assert layer1.mlp.experts.prefetch_tensors_map == {}


@pytest.mark.unit
def test_gpt_oss_model_prefetch_post_load_first_definition_is_covered(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)

    source_lines = Path(gpt_oss_mod.__file__).read_text(encoding="utf-8").splitlines()
    first_prefetch_src = textwrap.dedent("\n".join(source_lines[375:410]))
    namespace = dict(gpt_oss_mod.__dict__)

    class DummyMissingLayer:
        pass

    namespace["PPMissingLayer"] = DummyMissingLayer
    exec(
        compile("\n" * 375 + first_prefetch_src, gpt_oss_mod.__file__, "exec"),
        namespace,
    )
    first_prefetch_post_load = namespace["prefetch_post_load"]

    def make_layer(ep_size=32):
        qkv_proj = SimpleNamespace(weight=torch.tensor([ep_size], dtype=torch.float32))
        o_proj = SimpleNamespace(weight=torch.tensor([ep_size + 1], dtype=torch.float32))
        return SimpleNamespace(
            self_attn=SimpleNamespace(qkv_proj=qkv_proj, o_proj=o_proj, next_layer="stale"),
            mlp=SimpleNamespace(
                experts=SimpleNamespace(
                    ep_size=ep_size,
                    attn_prefetch=9,
                    expert_gate_up_prefetch=8,
                    expert_down_prefetch=7,
                    prefetch_tensors_map={"stale": 1},
                )
            ),
        )

    monkeypatch.setattr(
        gpt_oss_mod.model_extra_config,
        "operator_opt_config",
        SimpleNamespace(
            enable_prefetch=True,
            attn_prefetch=4,
            expert_gate_up_prefetch=5,
            expert_down_prefetch=6,
        ),
    )

    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)
    model.start_layer = 0
    model.end_layer = 1
    model.layers = [DummyMissingLayer()]
    first_prefetch_post_load(model)

    layer_disabled = make_layer()
    model.start_layer = 0
    model.end_layer = 1
    model.layers = [layer_disabled]
    monkeypatch.setattr(
        gpt_oss_mod.model_extra_config,
        "operator_opt_config",
        SimpleNamespace(
            enable_prefetch=False,
            attn_prefetch=4,
            expert_gate_up_prefetch=5,
            expert_down_prefetch=6,
        ),
    )
    first_prefetch_post_load(model)
    assert layer_disabled.self_attn.next_layer is None
    assert layer_disabled.mlp.experts.attn_prefetch == 0
    assert layer_disabled.mlp.experts.expert_gate_up_prefetch == 0
    assert layer_disabled.mlp.experts.expert_down_prefetch == 0
    assert layer_disabled.mlp.experts.prefetch_tensors_map == {}

    layer_missing_next = make_layer()
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [layer_missing_next, DummyMissingLayer()]
    monkeypatch.setattr(
        gpt_oss_mod.model_extra_config,
        "operator_opt_config",
        SimpleNamespace(
            enable_prefetch=True,
            attn_prefetch=4,
            expert_gate_up_prefetch=5,
            expert_down_prefetch=6,
        ),
    )
    first_prefetch_post_load(model)
    assert layer_missing_next.self_attn.next_layer is None
    assert layer_missing_next.mlp.experts.prefetch_tensors_map == {}

    layer0 = make_layer(ep_size=65)
    layer1 = make_layer(ep_size=1)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [layer0, layer1]
    first_prefetch_post_load(model)

    assert layer0.mlp.experts.attn_prefetch == 4
    assert layer0.mlp.experts.expert_gate_up_prefetch == 5
    assert layer0.mlp.experts.expert_down_prefetch == 6
    assert layer0.self_attn.next_layer == [layer1.self_attn.qkv_proj, layer1.self_attn.o_proj]
    assert layer0.mlp.experts.prefetch_tensors_map == {
        "qkv_proj_weight": (layer1.self_attn.qkv_proj.weight, 4),
        "o_proj_weight": (layer1.self_attn.o_proj.weight, 4),
    }


@pytest.mark.unit
def test_gpt_oss_model_forward_returns_intermediate_tensors_on_pp_ranks(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)

    class DummyRotary:
        def get_cos_sin(self, positions):
            return "COS", "SIN"

    class DummyLayer:
        def __init__(self):
            self.self_attn = SimpleNamespace(rotary_emb=DummyRotary())

        def __call__(self, hidden_states, cos, sin, residual):
            assert cos == "COS"
            assert sin == "SIN"
            return hidden_states + 1, residual + 2

    model.start_layer = 0
    model.end_layer = 1
    model.layers = [DummyLayer()]
    model.aux_hidden_state_layers = tuple()
    model.norm = lambda *_args: (_ for _ in ()).throw(AssertionError("norm should not run"))

    monkeypatch.setattr(
        gpt_oss_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False),
    )
    monkeypatch.setattr(gpt_oss_mod, "IntermediateTensors", lambda data: data)

    output = model.forward(
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=torch.zeros(1, dtype=torch.long),
        intermediate_tensors={
            "hidden_states": torch.tensor([[2.0]]),
            "residual": torch.tensor([[3.0]]),
        },
    )

    assert torch.equal(output["hidden_states"], torch.tensor([[3.0]]))
    assert torch.equal(output["residual"], torch.tensor([[5.0]]))


@pytest.mark.unit
def test_gpt_oss_model_embedding_helpers_delegate_to_embed_tokens(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssModel.__new__(gpt_oss_mod.GptOssModel)
    model.embed_tokens = lambda input_ids: input_ids + 7

    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    expected = input_ids + 7

    assert torch.equal(model.get_input_embeddings(input_ids), expected)
    assert torch.equal(model.embed_input_ids(input_ids), expected)


@pytest.mark.unit
def test_gpt_oss_for_causal_lm_get_expert_mapping(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)
    model.config = SimpleNamespace(num_local_experts=8)
    expected = [("param", "weight", 0, "shard")]
    captured = {}

    def fake_make_expert_params_mapping(
        module,
        ckpt_gate_proj_name,
        ckpt_down_proj_name,
        ckpt_up_proj_name,
        num_experts,
        num_redundant_experts,
    ):
        captured["module"] = module
        captured["gate"] = ckpt_gate_proj_name
        captured["down"] = ckpt_down_proj_name
        captured["up"] = ckpt_up_proj_name
        captured["num_experts"] = num_experts
        captured["num_redundant_experts"] = num_redundant_experts
        return expected

    monkeypatch.setattr(
        gpt_oss_mod,
        "FusedMoE",
        SimpleNamespace(make_expert_params_mapping=fake_make_expert_params_mapping),
    )

    assert model.get_expert_mapping() == expected
    assert captured == {
        "module": model,
        "gate": "gate_proj",
        "down": "down_proj",
        "up": "up_proj",
        "num_experts": 8,
        "num_redundant_experts": 0,
    }


@pytest.mark.unit
def test_gpt_oss_for_causal_lm_helper_methods_delegate_to_model(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)
    forward_calls = {}

    class DummyInnerModel:
        def embed_input_ids(self, input_ids):
            return input_ids + 1

        def get_input_embeddings(self, input_ids):
            return input_ids + 1

        def __call__(self, **kwargs):
            forward_calls.update(kwargs)
            return "FORWARD_RESULT"

    model.model = DummyInnerModel()
    model.lm_head = "LM_HEAD"
    model.logits_processor = lambda lm_head, hidden_states: (lm_head, hidden_states)

    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    positions = torch.tensor([[0, 1]], dtype=torch.long)

    assert torch.equal(model.embed_input_ids(input_ids), input_ids + 1)
    assert torch.equal(model.get_input_embeddings(input_ids), input_ids + 1)
    assert model.forward(input_ids=input_ids, positions=positions) == "FORWARD_RESULT"
    assert forward_calls["input_ids"] is input_ids
    assert forward_calls["positions"] is positions
    logits = model.compute_logits(torch.tensor([[3.0]]))
    assert logits[0] == "LM_HEAD"
    assert torch.equal(logits[1], torch.tensor([[3.0]]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tie_word_embeddings", "expected_skip_prefixes"),
    [(True, ["lm_head."]), (False, None)],
)
def test_gpt_oss_for_causal_lm_load_weights_uses_auto_loader(
    monkeypatch,
    tie_word_embeddings,
    expected_skip_prefixes,
):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)
    model.config = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
    captured = {}

    class DummyLoader:
        def __init__(self, module, skip_prefixes=None):
            captured["module"] = module
            captured["skip_prefixes"] = skip_prefixes

        def load_weights(self, weights, mapper=None):
            captured["weights"] = list(weights)
            captured["mapper"] = mapper
            return {"loaded"}

    monkeypatch.setattr(gpt_oss_mod, "AutoWeightsLoader", DummyLoader)

    weights = [("param", torch.tensor([1.0]))]
    assert model.load_weights(weights) == {"loaded"}
    assert captured["module"] is model
    assert captured["skip_prefixes"] == expected_skip_prefixes
    assert captured["weights"] == weights
    assert captured["mapper"] is model.hf_to_vllm_mapper


@pytest.mark.unit
def test_gpt_oss_for_causal_lm_process_weights_after_loading_skips_missing(monkeypatch):
    gpt_oss_mod = import_gpt_oss_module(monkeypatch)
    model = gpt_oss_mod.GptOssForCausalLM.__new__(gpt_oss_mod.GptOssForCausalLM)

    class DummyMissingLayer:
        pass

    processed = []

    class DummyExperts:
        def __init__(self, name):
            self.name = name

        def process_weights_after_loading(self):
            processed.append(self.name)

    layer0 = SimpleNamespace(mlp=SimpleNamespace(experts=DummyExperts("layer0")))
    layer1 = DummyMissingLayer()
    layer2 = SimpleNamespace(mlp=SimpleNamespace(experts=DummyExperts("layer2")))
    model.model = SimpleNamespace(layers=[layer0, layer1, layer2])

    monkeypatch.setattr(gpt_oss_mod, "PPMissingLayer", DummyMissingLayer)

    model.process_weights_after_loading()

    assert processed == ["layer0", "layer2"]
