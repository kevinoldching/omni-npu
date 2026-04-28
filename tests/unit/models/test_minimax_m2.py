# SPDX-License-Identifier: MIT
import pytest
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.models.interfaces import supports_eagle3


class _FakeExperts:
    def __init__(self, ret_val=None, ret_tuple=False):
        self._ret_val = ret_val
        self._ret_tuple = ret_tuple
        self.calls = []
        self.moe_parallel_config = SimpleNamespace(use_ep=True)

    def __call__(self, hidden_states, router_logits):
        self.calls.append((hidden_states, router_logits))
        out = self._ret_val if self._ret_val is not None else hidden_states + 1.0
        if self._ret_tuple:
            return (torch.zeros_like(out), out)
        return out

    def maybe_all_reduce_tensor_model_parallel(self, x):
        if self.moe_parallel_config.use_ep:
            return x
        return x


class _FakeGate:
    def __init__(self):
        self.calls = 0

    def __call__(self, hidden_states):
        self.calls += 1
        logits = torch.zeros(hidden_states.shape[0], 4, dtype=hidden_states.dtype)
        return logits, None


class _FakeNorm:
    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, residual=None):
        self.calls.append((hidden_states, residual))
        if residual is None:
            return hidden_states + 1.0
        return hidden_states + 1.0, residual + 1.0


class _FakeAttn:
    def __init__(self):
        self.calls = []

    def __call__(self, positions, hidden_states):
        self.calls.append((positions, hidden_states))
        return hidden_states + 2.0


class _FakeSPManager:
    """Fake SPManager that simulates slice_tokens / ag_tokens / align_tokens."""

    def __init__(self, tok):
        self.tok = tok

    def slice_tokens(self, x):
        return x[: self.tok // 2]

    def ag_tokens(self, x):
        return torch.cat([x, x], dim=0)[: self.tok]

    def align_tokens(self, x):
        return x


@pytest.fixture
def minimax_module():
    import omni_npu.v1.models.minimax.minimax_m2 as mod
    return mod


@pytest.mark.usefixtures("default_vllm_config")
class TestNPUMiniMaxRMSNormTP:
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=0)
    def test_init_default_shard(self, mock_rank, mock_world, minimax_module):
        norm = minimax_module.NPUMiniMaxRMSNormTP(128, eps=1e-6)
        assert norm.weight.shape == (128,)
        assert norm.weight_shard_world == 8
        assert norm.weight_shard_rank == 0
        assert norm.tp_world == 8

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=3)
    def test_init_custom_shard(self, mock_rank, mock_world, minimax_module):
        norm = minimax_module.NPUMiniMaxRMSNormTP(
            128, eps=1e-6,
            weight_shard_world_size=4,
            weight_shard_rank=1,
        )
        assert norm.weight.shape == (128,)
        assert norm.weight_shard_world == 4
        assert norm.weight_shard_rank == 1

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=0)
    def test_init_indivisible_raises(self, mock_rank, mock_world, minimax_module):
        with pytest.raises(ValueError, match="must be divisible"):
            minimax_module.NPUMiniMaxRMSNormTP(100, eps=1e-6)

    def test_weight_loader(self, minimax_module):
        param = nn.Parameter(torch.zeros(8))
        loaded = torch.arange(8, dtype=torch.float32)
        minimax_module.NPUMiniMaxRMSNormTP.weight_loader(param, loaded)
        assert torch.equal(param.data, loaded)


class TestMiniMaxM2MoEInit:
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.FusedMoE", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.ReplicatedLinear", MagicMock())
    def test_init_with_routing_bias(self, mock_tp, minimax_module):
        config = SimpleNamespace(
            num_local_experts=256, num_experts_per_tok=8, scoring_func="sigmoid",
            hidden_size=3072, intermediate_size=1536, use_routing_bias=True,
        )
        moe = minimax_module.MiniMaxM2MoE(config, quant_config=None, prefix="mlp")
        assert moe.tp_size == 8
        assert moe.use_routing_bias is True
        assert moe.e_score_correction_bias is not None
        assert hasattr(moe.e_score_correction_bias, "weight_loader")

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.FusedMoE", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.ReplicatedLinear", MagicMock())
    def test_init_without_routing_bias(self, mock_tp, minimax_module):
        config = SimpleNamespace(
            num_local_experts=256, num_experts_per_tok=8, scoring_func="sigmoid",
            hidden_size=3072, intermediate_size=1536, use_routing_bias=False,
        )
        moe = minimax_module.MiniMaxM2MoE(config, quant_config=None, prefix="mlp")
        assert moe.e_score_correction_bias is None

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=512)
    def test_init_tp_too_large_raises(self, mock_tp, minimax_module):
        config = SimpleNamespace(num_local_experts=256)
        with pytest.raises(ValueError, match="greater than"):
            minimax_module.MiniMaxM2MoE(config, quant_config=None, prefix="mlp")


@pytest.mark.usefixtures("default_vllm_config")
class TestMiniMaxM2AttentionInit:
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=8)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=3)
    @patch("omni_npu.v1.models.minimax.minimax_m2.QKVParallelLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.RowParallelFlashCommLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_rope", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.Attention", MagicMock())
    def test_init_kv_heads_lt_tp(self, mock_rank, mock_world, minimax_module):
        attn = minimax_module.MiniMaxM2Attention(
            hidden_size=3072, num_heads=48, num_kv_heads=4,
            rotary_dim=64, max_position_embeddings=8192,
            rms_norm_eps=1e-6, prefix="self_attn",
        )
        assert attn.num_heads == 6
        assert attn.num_kv_heads == 1
        assert attn.num_kv_head_replicas == 2
        assert isinstance(attn.k_norm, minimax_module.NPUMiniMaxRMSNormTP)
        assert attn.k_norm.weight_shard_world == 4
        assert attn.k_norm.weight_shard_rank == 1
        assert attn.q_norm.head_dim == attn.head_dim
        assert attn.k_norm.head_dim == attn.head_dim

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=4)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=0)
    @patch("omni_npu.v1.models.minimax.minimax_m2.QKVParallelLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.RowParallelFlashCommLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_rope", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.Attention", MagicMock())
    def test_init_kv_heads_ge_tp(self, mock_rank, mock_world, minimax_module):
        attn = minimax_module.MiniMaxM2Attention(
            hidden_size=3072, num_heads=48, num_kv_heads=8,
            rotary_dim=64, max_position_embeddings=8192,
            rms_norm_eps=1e-6, prefix="self_attn",
        )
        assert attn.num_kv_heads == 2
        assert isinstance(attn.k_norm, minimax_module.NPUMiniMaxRMSNormTP)
        assert attn.k_norm.weight_shard_world == 4
        assert attn.q_norm.head_dim == attn.head_dim
        assert attn.k_norm.head_dim == attn.head_dim

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_world_size", return_value=2)
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_tensor_model_parallel_rank", return_value=0)
    @patch("omni_npu.v1.models.minimax.minimax_m2.QKVParallelLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.RowParallelFlashCommLinear", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.get_rope", MagicMock())
    @patch("omni_npu.v1.models.minimax.minimax_m2.Attention", MagicMock())
    def test_init_partial_rotary_factor(self, mock_rank, mock_world, minimax_module):
        rope_params = {}
        attn = minimax_module.MiniMaxM2Attention(
            hidden_size=3072, num_heads=48, num_kv_heads=8,
            rotary_dim=64, rope_parameters=rope_params,
            max_position_embeddings=8192, rms_norm_eps=1e-6, prefix="self_attn",
        )
        assert rope_params["partial_rotary_factor"] == 64 / attn.head_dim


class TestMiniMaxM2MoE:
    def test_forward_calls_experts_with_none_logits(self, minimax_module):
        moe = minimax_module.MiniMaxM2MoE.__new__(minimax_module.MiniMaxM2MoE)
        moe.tp_size = 1
        moe.experts = _FakeExperts()
        moe.gate = _FakeGate()

        x = torch.ones(4, 8)
        out = moe.forward(x)

        assert out.shape == (4, 8)
        assert len(moe.experts.calls) == 1
        assert moe.experts.calls[0][1] is None  # router_logits=None

    def test_forward_handles_tuple_return(self, minimax_module):
        moe = minimax_module.MiniMaxM2MoE.__new__(minimax_module.MiniMaxM2MoE)
        moe.tp_size = 1
        moe.experts = _FakeExperts(ret_tuple=True)
        moe.gate = _FakeGate()

        x = torch.ones(4, 8)
        out = moe.forward(x)

        assert out.shape == (4, 8)

    def test_forward_calls_maybe_all_reduce_when_tp_gt_1(self, minimax_module):
        moe = minimax_module.MiniMaxM2MoE.__new__(minimax_module.MiniMaxM2MoE)
        moe.tp_size = 8
        moe.experts = _FakeExperts()
        moe.experts.maybe_all_reduce_tensor_model_parallel = MagicMock(
            side_effect=lambda x: x
        )
        moe.gate = _FakeGate()

        x = torch.ones(4, 8)
        moe.forward(x)

        moe.experts.maybe_all_reduce_tensor_model_parallel.assert_called_once()

    def test_forward_skips_all_reduce_when_tp_eq_1(self, minimax_module):
        moe = minimax_module.MiniMaxM2MoE.__new__(minimax_module.MiniMaxM2MoE)
        moe.tp_size = 1
        moe.experts = _FakeExperts()
        moe.experts.maybe_all_reduce_tensor_model_parallel = MagicMock()
        moe.gate = _FakeGate()

        x = torch.ones(4, 8)
        moe.forward(x)

        moe.experts.maybe_all_reduce_tensor_model_parallel.assert_not_called()

    def test_ebias_weight_loader(self, minimax_module):
        param = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        loaded = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float16)
        minimax_module.MiniMaxM2MoE._ebias_weight_loader(param, loaded)
        assert param.dtype == torch.float32
        assert torch.equal(param.data, loaded.to(torch.float32))


class TestMiniMaxM2DecoderLayer:
    def test_forward_residual_none(self, minimax_module):
        layer = minimax_module.MiniMaxM2DecoderLayer.__new__(
            minimax_module.MiniMaxM2DecoderLayer
        )
        layer.input_layernorm = _FakeNorm()
        layer.post_attention_layernorm = _FakeNorm()
        layer.self_attn = _FakeAttn()
        layer.block_sparse_moe = lambda x: x + 3.0

        positions = torch.zeros(2)
        h = torch.ones(2, 8)

        out, res = layer.forward(positions, h, residual=None)
        assert out.shape == (2, 8)
        assert res.shape == (2, 8)

    def test_forward_with_residual(self, minimax_module):
        layer = minimax_module.MiniMaxM2DecoderLayer.__new__(
            minimax_module.MiniMaxM2DecoderLayer
        )
        layer.input_layernorm = _FakeNorm()
        layer.post_attention_layernorm = _FakeNorm()
        layer.self_attn = _FakeAttn()
        layer.block_sparse_moe = lambda x: x + 3.0

        positions = torch.zeros(2)
        h = torch.ones(2, 8)
        res_in = torch.zeros(2, 8)

        out, res = layer.forward(positions, h, residual=res_in)
        assert out.shape == (2, 8)
        assert res.shape == (2, 8)


class TestMiniMaxM2Attention:
    def _make_attn(self, minimax_module, T=4):
        attn = minimax_module.MiniMaxM2Attention.__new__(minimax_module.MiniMaxM2Attention)
        attn.q_size = 6
        attn.kv_size = 2
        attn.qkv_proj = MagicMock(return_value=(torch.ones(T, 10), None))
        attn.q_norm = MagicMock()
        attn.k_norm = MagicMock()
        attn.rotary_emb = MagicMock(return_value=(torch.ones(T, 6), torch.ones(T, 2)))
        attn.attn = MagicMock(return_value=torch.ones(T, 6))
        attn.o_proj = MagicMock(return_value=(torch.ones(T, 8), None))
        return attn

    def test_forward_no_sp(self, minimax_module):
        attn = self._make_attn(minimax_module)

        with patch.object(
            minimax_module.NPUMiniMaxText01RMSNormTP, "forward_qk",
            return_value=(torch.ones(4, 6), torch.ones(4, 2))
        ), patch.object(
            minimax_module.model_extra_config.parall_config,
            "ena_seq_parallel", False,
        ):
            out = attn.forward(positions=torch.zeros(4), hidden_states=torch.ones(4, 8))

        assert out.shape == (4, 8)
        attn.qkv_proj.assert_called_once()
        attn.rotary_emb.assert_called_once()
        attn.attn.assert_called_once()
        attn.o_proj.assert_called_once()

    def test_forward_with_sp(self, minimax_module):
        """SP on: ag_tokens before QKV, align_tokens before o_proj."""
        attn = self._make_attn(minimax_module)
        fake_sp = _FakeSPManager(tok=4)

        with patch.object(
            minimax_module.NPUMiniMaxText01RMSNormTP, "forward_qk",
            return_value=(torch.ones(4, 6), torch.ones(4, 2))
        ), patch.object(
            minimax_module.model_extra_config.parall_config,
            "ena_seq_parallel", True,
        ), patch.object(
            minimax_module.SPManager, "init_sp", return_value=fake_sp,
        ), patch.object(
            minimax_module, "get_tp_group", return_value=MagicMock(),
        ):
            out = attn.forward(positions=torch.zeros(4), hidden_states=torch.ones(2, 8))

        assert out.shape == (4, 8)
        attn.qkv_proj.assert_called_once()
        # Verify QKV received AllGathered input (size 4, not 2)
        actual_hidden = attn.qkv_proj.call_args[0][0]
        assert actual_hidden.size(0) == 4


class TestMiniMaxM2ModelForward:
    def test_forward_first_rank(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 1
        m.aux_hidden_state_layers = ()

        fake_embed = MagicMock(return_value=torch.ones(2, 8))
        m.embed_tokens = fake_embed

        fake_layer = MagicMock(return_value=(torch.ones(2, 8) + 1.0, torch.ones(2, 8)))
        m.layers = [fake_layer]
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", False):
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
            )

        assert out.shape == (2, 8)
        fake_embed.assert_called_once()

    def test_forward_returns_aux_hidden_states_for_eagle3_layers(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 2
        m.aux_hidden_state_layers = (0, 2)

        initial_hidden = torch.full((2, 8), 1.0)
        hidden_after_first = torch.full((2, 8), 11.0)
        residual_after_first = torch.full((2, 8), 101.0)
        hidden_after_second = torch.full((2, 8), 31.0)
        residual_after_second = torch.full((2, 8), 301.0)

        m.embed_tokens = MagicMock(return_value=initial_hidden)
        m.layers = [
            MagicMock(return_value=(hidden_after_first, residual_after_first)),
            MagicMock(return_value=(hidden_after_second, residual_after_second)),
        ]
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1000.0, r))

        with patch.object(minimax_module, "get_pp_group") as mock_pp:
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
            )

        assert isinstance(out, tuple)
        final_hidden, aux_hidden_states = out
        assert torch.equal(final_hidden, hidden_after_second + 1000.0)
        assert len(aux_hidden_states) == 2
        assert torch.equal(aux_hidden_states[0], initial_hidden)
        assert torch.equal(
            aux_hidden_states[1],
            hidden_after_second + residual_after_second,
        )

    def test_forward_collects_aux_hidden_states_from_inputs_embeds(
        self, minimax_module
    ):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = (0,)
        m.layers = []
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        embeds = torch.full((2, 8), 5.0)
        with patch.object(minimax_module, "get_pp_group") as mock_pp:
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
                inputs_embeds=embeds,
            )

        final_hidden, aux_hidden_states = out
        assert torch.equal(final_hidden, embeds + 1.0)
        assert len(aux_hidden_states) == 1
        assert torch.equal(aux_hidden_states[0], embeds)

    def test_forward_collects_aux_hidden_states_from_intermediate_tensors(
        self, minimax_module
    ):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = (0,)
        m.layers = []
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        hidden_states = torch.full((2, 8), 7.0)
        residual = torch.full((2, 8), 11.0)
        intermediate = minimax_module.IntermediateTensors({
            "hidden_states": hidden_states,
            "residual": residual,
        })

        with patch.object(minimax_module, "get_pp_group") as mock_pp:
            mock_pp.return_value = SimpleNamespace(is_first_rank=False, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=intermediate,
            )

        final_hidden, aux_hidden_states = out
        assert torch.equal(final_hidden, hidden_states + 1.0)
        assert len(aux_hidden_states) == 1
        assert torch.equal(aux_hidden_states[0], hidden_states + residual)

    def test_forward_without_eagle3_layers_returns_plain_hidden_states(
        self, minimax_module
    ):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 1
        m.aux_hidden_state_layers = ()
        m.embed_tokens = MagicMock(return_value=torch.ones(2, 8))
        m.layers = [
            MagicMock(return_value=(torch.full((2, 8), 3.0), torch.ones(2, 8))),
        ]
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        with patch.object(minimax_module, "get_pp_group") as mock_pp:
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
            )

        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 8)

    def test_forward_middle_pp_rank_keeps_intermediate_tensor_contract(
        self, minimax_module
    ):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 1
        m.aux_hidden_state_layers = (0, 1)
        m.embed_tokens = MagicMock(return_value=torch.ones(2, 8))
        m.layers = [
            MagicMock(return_value=(torch.full((2, 8), 3.0), torch.ones(2, 8))),
        ]

        with patch.object(minimax_module, "get_pp_group") as mock_pp:
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=False)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
            )

        assert isinstance(out, minimax_module.IntermediateTensors)

    def test_forward_with_inputs_embeds(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = ()
        m.layers = []
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        embeds = torch.randn(2, 8)
        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", False):
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
                inputs_embeds=embeds,
            )

        assert out.shape == (2, 8)

    def test_forward_with_inputs_embeds_sp(self, minimax_module):
        """SP on + inputs_embeds: should slice_tokens the embeds."""
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = ()
        m.layers = []
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))
        fake_sp = _FakeSPManager(tok=4)

        embeds = torch.randn(4, 8)
        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", True), \
             patch.object(minimax_module.SPManager, "init_sp",
                          return_value=fake_sp), \
             patch.object(minimax_module, "get_tp_group",
                          return_value=MagicMock()):
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(4, dtype=torch.long),
                positions=torch.zeros(4),
                intermediate_tensors=None,
                inputs_embeds=embeds,
            )

        assert out.shape == (4, 8)

    def test_forward_sp_with_layers_and_final_norm_allgather(self, minimax_module):
        """SP on with layers: final norm should AllGather hidden_states + residual."""
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 1
        m.aux_hidden_state_layers = ()

        # Layer returns [T/8] hidden_states and residual (SP format)
        fake_layer = MagicMock(return_value=(
            torch.full((2, 8), 3.0),  # hidden_states [T/8=2]
            torch.full((2, 8), 1.0),  # residual [T/8=2]
        ))
        m.layers = [fake_layer]
        m.embed_tokens = MagicMock(return_value=torch.ones(2, 8))
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        fake_sp = _FakeSPManager(tok=4)

        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", True), \
             patch.object(minimax_module.SPManager, "init_sp",
                          return_value=fake_sp), \
             patch.object(minimax_module, "get_tp_group",
                          return_value=MagicMock()):
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(4),  # full T=4
                intermediate_tensors=None,
            )

        assert isinstance(out, torch.Tensor)
        # norm receives AllGathered hidden_states [T=4]
        norm_call_h = m.norm.call_args[0][0]
        assert norm_call_h.size(0) == 4
        # norm receives AllGathered residual [T=4]
        norm_call_r = m.norm.call_args[0][1]
        assert norm_call_r.size(0) == 4

    def test_forward_not_last_rank_returns_intermediate(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = ()
        m.layers = []
        m.embed_tokens = MagicMock(return_value=torch.ones(2, 8))

        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", False):
            mock_pp.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=False)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=None,
            )

        assert isinstance(out, minimax_module.IntermediateTensors)

    def test_forward_not_first_rank_uses_intermediate(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.start_layer = 0
        m.end_layer = 0
        m.aux_hidden_state_layers = ()
        m.layers = []
        m.norm = MagicMock(side_effect=lambda h, r: (h + 1.0, r))

        intermediate = minimax_module.IntermediateTensors({
            "hidden_states": torch.ones(2, 8),
            "residual": torch.zeros(2, 8),
        })

        with patch.object(minimax_module, "get_pp_group") as mock_pp, \
             patch.object(minimax_module.model_extra_config.parall_config,
                          "ena_seq_parallel", False):
            mock_pp.return_value = SimpleNamespace(is_first_rank=False, is_last_rank=True)
            out = m.forward(
                input_ids=torch.zeros(2, dtype=torch.long),
                positions=torch.zeros(2),
                intermediate_tensors=intermediate,
            )

        assert out.shape == (2, 8)

    def test_embed_input_ids_no_sp(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.embed_tokens = MagicMock(return_value=torch.randn(3, 8))
        with patch.object(
            minimax_module.model_extra_config.parall_config,
            "ena_seq_parallel", False,
        ):
            out = m.embed_input_ids(torch.zeros(3, dtype=torch.long))
        assert out.shape == (3, 8)
        m.embed_tokens.assert_called_once_with(
            unittest.mock.ANY, enable_scatter=False,
        )

    def test_embed_input_ids_with_sp(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.embed_tokens = MagicMock(return_value=torch.randn(3, 8))
        with patch.object(
            minimax_module.model_extra_config.parall_config,
            "ena_seq_parallel", True,
        ):
            out = m.embed_input_ids(torch.zeros(3, dtype=torch.long))
        assert out.shape == (3, 8)
        m.embed_tokens.assert_called_once_with(
            unittest.mock.ANY, enable_scatter=True,
        )


class TestMiniMaxM2ForCausalLM:
    def test_supports_eagle3_protocol(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(
            minimax_module.MiniMaxM2ForCausalLM
        )
        assert supports_eagle3(causal)

    def test_aux_hidden_state_layer_helpers(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(
            minimax_module.MiniMaxM2ForCausalLM
        )
        causal.model = SimpleNamespace(aux_hidden_state_layers=(), layers=[object()] * 10)

        causal.set_aux_hidden_state_layers((1, 4, 7))

        assert causal.model.aux_hidden_state_layers == (1, 4, 7)
        assert causal.get_eagle3_aux_hidden_state_layers() == (2, 5, 7)

    def test_forward_delegates_to_model(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(minimax_module.MiniMaxM2ForCausalLM)
        model_out = torch.randn(2, 8)
        causal.model = MagicMock(return_value=model_out)

        out = causal.forward(
            input_ids=torch.zeros(2, dtype=torch.long),
            positions=torch.zeros(2),
        )
        assert torch.equal(out, model_out)

    def test_compute_logits(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(minimax_module.MiniMaxM2ForCausalLM)
        causal.lm_head = MagicMock()
        causal.logits_processor = MagicMock(return_value=torch.randn(2, 16))

        logits = causal.compute_logits(torch.randn(2, 8))
        assert logits.shape == (2, 16)
        causal.logits_processor.assert_called_once()

    def test_embed_input_ids_delegates(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(minimax_module.MiniMaxM2ForCausalLM)
        causal.model = MagicMock()
        causal.model.embed_input_ids.return_value = torch.randn(3, 8)

        out = causal.embed_input_ids(torch.zeros(3, dtype=torch.long))
        assert out.shape == (3, 8)
        causal.model.embed_input_ids.assert_called_once()

    def test_get_expert_mapping_delegates(self, minimax_module):
        causal = minimax_module.MiniMaxM2ForCausalLM.__new__(minimax_module.MiniMaxM2ForCausalLM)
        causal.model = MagicMock()
        causal.model.get_expert_mapping.return_value = [("a", "b", 0, "0")]

        mapping = causal.get_expert_mapping()
        assert mapping == [("a", "b", 0, "0")]


def test_register_models_includes_eagle3_minimax_drafter():
    import omni_npu.v1.models as models_mod

    with patch.dict(
        "os.environ",
        {
            "RANDOM_MODE": "0",
            "CAPTURE_MODE": "0",
            "REPLAY_MODE": "0",
        },
        clear=False,
    ), patch.object(models_mod.ModelRegistry, "register_model") as register_model:
        models_mod.register_models()

    register_model.assert_any_call(
        "Eagle3MiniMaxM2ForCausalLM",
        "vllm.model_executor.models.llama_eagle3:Eagle3LlamaForCausalLM",
    )


class _FakeParam:
    def __init__(self, name):
        self.name = name
        self.load_calls = []

        def _loader(param, weight, *args, **kwargs):
            self.load_calls.append({"param": param, "weight": weight, "args": args, "kwargs": kwargs})
            return None

        self.weight_loader = _loader


class TestMiniMaxM2ModelLoadWeights:
    def _make_model(self, minimax_module):
        m = minimax_module.MiniMaxM2Model.__new__(minimax_module.MiniMaxM2Model)
        m.config = SimpleNamespace(
            num_local_experts=2,
            num_hidden_layers=4,
            num_mtp_modules=0,
        )
        return m

    def _install_params(self, m, names):
        params = {}
        for n in names:
            p = _FakeParam(n)
            params[n] = p
        m.named_parameters = lambda: params.items()
        return params

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_skips_rotary(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        p = _FakeParam("some.weight")
        m.named_parameters = lambda: [("some.weight", p)]

        weights = [
            ("model.layers.0.rotary_emb.inv_freq", torch.ones(1)),
            ("some.weight", torch.ones(1)),
        ]
        loaded = m.load_weights(weights)
        assert "some.weight" in loaded
        assert len(p.load_calls) == 1

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name")
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_skips_spec_layers(self, _m0, _m1, _m2, mock_spec, minimax_module):
        m = self._make_model(minimax_module)
        p = _FakeParam("other.weight")
        m.named_parameters = lambda: [("other.weight", p)]

        mock_spec.side_effect = lambda cfg, name: 5 if "layers.5" in name else None
        weights = [
            ("model.layers.5.self_attn.weight", torch.ones(1)),
            ("other.weight", torch.ones(1)),
        ]
        loaded = m.load_weights(weights)
        assert "other.weight" in loaded
        assert len(p.load_calls) == 1

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_stacked_qkv(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        p = _FakeParam("qkv_proj")
        m.named_parameters = lambda: [("qkv_proj", p)]

        weights = [("q_proj", torch.ones(1))]
        loaded = m.load_weights(weights)
        assert "qkv_proj" in loaded
        assert len(p.load_calls) == 1
        assert p.load_calls[0]["args"] == ("q",)

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[
        ("w13_weight", "mlp.experts.0.w1", 0, "0"),
    ])
    def test_load_weights_expert_mapping(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        p = _FakeParam("w13_weight")
        m.named_parameters = lambda: [("w13_weight", p)]

        weights = [("mlp.experts.0.w1", torch.ones(1))]
        loaded = m.load_weights(weights)
        assert "w13_weight" in loaded
        assert len(p.load_calls) == 1

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", return_value=None)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_remap_returns_none_skips(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        m.named_parameters = lambda: []

        weights = [("unknown.weight", torch.ones(1))]
        loaded = m.load_weights(weights)
        # remap returned None → continue before loaded_params.add(name)
        assert len(loaded) == 0

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_bias_skip(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        m.named_parameters = lambda: []

        weights = [("some.bias", torch.ones(1))]
        loaded = m.load_weights(weights)
        # bias not in params_dict → continue before loaded_params.add(name)
        assert len(loaded) == 0

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter")
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_pp_missing_skips(self, _m0, _m1, mock_pp_missing, _m3, minimax_module):
        mock_pp_missing.return_value = True
        m = self._make_model(minimax_module)
        p = _FakeParam("some.weight")
        m.named_parameters = lambda: [("some.weight", p)]

        weights = [("some.weight", torch.ones(1))]
        loaded = m.load_weights(weights)
        assert len(p.load_calls) == 0

    @patch("omni_npu.v1.models.minimax.minimax_m2.get_spec_layer_idx_from_weight_name", return_value=None)
    @patch("omni_npu.v1.models.minimax.minimax_m2.is_pp_missing_parameter", return_value=False)
    @patch("omni_npu.v1.models.minimax.minimax_m2.maybe_remap_kv_scale_name", side_effect=lambda n, d: n)
    @patch.object(FusedMoE, "make_expert_params_mapping", return_value=[])
    def test_load_weights_default_loader(self, _m0, _m1, _m2, _m3, minimax_module):
        m = self._make_model(minimax_module)
        p = nn.Parameter(torch.zeros(4))
        m.named_parameters = lambda: [("plain.weight", p)]

        weights = [("plain.weight", torch.ones(4))]
        loaded = m.load_weights(weights)
        assert "plain.weight" in loaded
        assert torch.equal(p.data, torch.ones(4))

    def test_get_expert_mapping(self, minimax_module):
        m = self._make_model(minimax_module)
        with patch.object(FusedMoE, "make_expert_params_mapping", return_value=[("a", "b", 0, "0")]):
            mapping = m.get_expert_mapping()
        assert mapping == [("a", "b", 0, "0")]


