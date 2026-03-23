"""Unit tests for omni_npu.vllm_patches.patches.models.kimi.kimi_k25_vit module."""

import types

import pytest
import torch
import torch.nn as nn
import numpy as np

from omni_npu.vllm_patches.patches.models.kimi.kimi_k25_vit import (
    KimiK25VisionConfig,
    KimiK25MultiModalProjector,
    Learnable2DInterpPosEmbDivided_fixed,
    MMEncoderAttention,
    MLP2,
    MoonVision3dPatchEmbed,
    MoonViT3dEncoder,
    MoonViT3dPretrainedModel,
    MoonViTEncoderLayer,
    Rope2DPosEmbRepeated,
    apply_rope,
    is_vit_use_data_parallel,
    mm_projector_forward,
    tpool_patch_merger,
    vision_tower_forward,
)
import omni_npu.vllm_patches.patches.models.kimi.kimi_k25_vit as vit_mod


# ── Fake parallel layers for testing ────────────────────────────────────────


class _FakeParallelLinear(nn.Module):
    """Drop-in replacement for Column/Row/ReplicatedLinear: forward -> (out, None)."""
    def __init__(self, in_f, out_f, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=bias)

    def forward(self, x):
        return self.linear(x), None


class _FakeQKVParallelLinear(nn.Module):
    """Drop-in for QKVParallelLinear: output size = (num_heads + 2*kv_heads)*head_size."""
    def __init__(self, hidden_size, head_size, total_num_heads,
                 total_num_kv_heads=None, bias=True, **kwargs):
        super().__init__()
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        out = (total_num_heads + 2 * total_num_kv_heads) * head_size
        self.linear = nn.Linear(hidden_size, out, bias=bias)

    def forward(self, x):
        return self.linear(x), None


def _fake_vit_torch_sdpa_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """CPU-friendly stand-in for vit_torch_sdpa_wrapper.

    Returns tensor shaped as [seq, batch, hidden], matching vLLM wrapper API.
    """
    bsz, seq_len, num_heads, head_dim = q.shape
    out = torch.empty((bsz, seq_len, num_heads, head_dim), dtype=q.dtype, device=q.device)

    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        q_seg = q[:, start:end].transpose(1, 2)
        k_seg = k[:, start:end].transpose(1, 2)
        v_seg = v[:, start:end].transpose(1, 2)
        seg_out = torch.nn.functional.scaled_dot_product_attention(
            q_seg,
            k_seg,
            v_seg,
            dropout_p=0.0,
            is_causal=False,
        )
        out[:, start:end] = seg_out.transpose(1, 2)

    return out.permute(1, 0, 2, 3).reshape(seq_len, bsz, num_heads * head_dim)


@pytest.fixture
def mock_parallel_layers(monkeypatch):
    """Mock all parallel linear layers and distributed helpers for ViT tests."""
    monkeypatch.setattr(vit_mod, "ColumnParallelLinear",
                        lambda in_f, out_f, **kw: _FakeParallelLinear(in_f, out_f, **kw))
    monkeypatch.setattr(vit_mod, "RowParallelLinear",
                        lambda in_f, out_f, **kw: _FakeParallelLinear(in_f, out_f, **kw))
    monkeypatch.setattr(vit_mod, "QKVParallelLinear", _FakeQKVParallelLinear)
    monkeypatch.setattr(vit_mod, "ReplicatedLinear",
                        lambda in_f, out_f, **kw: _FakeParallelLinear(in_f, out_f, **kw))
    monkeypatch.setattr(vit_mod, "is_vit_use_data_parallel", lambda: False)
    monkeypatch.setattr(vit_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vit_mod, "vit_torch_sdpa_wrapper", _fake_vit_torch_sdpa_wrapper)


# ── is_vit_use_data_parallel tests ────────────────────────────────────────


class TestIsVitUseDataParallel:

    def test_returns_false_when_no_vllm_config(self, monkeypatch):
        """When get_current_vllm_config raises, should return False."""
        import omni_npu.vllm_patches.patches.models.kimi.kimi_k25_vit as vit_mod
        import vllm.config as config_mod

        monkeypatch.setattr(
            config_mod,
            "get_current_vllm_config",
            lambda: (_ for _ in ()).throw(AssertionError("no config")),
        )
        assert is_vit_use_data_parallel() is False

    def test_returns_true_when_mode_is_data(self, monkeypatch):
        import vllm.config as config_mod

        fake_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                multimodal_config=types.SimpleNamespace(mm_encoder_tp_mode="data")
            )
        )
        monkeypatch.setattr(config_mod, "get_current_vllm_config", lambda: fake_config)
        assert is_vit_use_data_parallel() is True

    def test_returns_false_when_mode_is_not_data(self, monkeypatch):
        import vllm.config as config_mod

        fake_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                multimodal_config=types.SimpleNamespace(mm_encoder_tp_mode="replicate")
            )
        )
        monkeypatch.setattr(config_mod, "get_current_vllm_config", lambda: fake_config)
        assert is_vit_use_data_parallel() is False

    def test_returns_false_when_multimodal_config_is_none(self, monkeypatch):
        import vllm.config as config_mod

        fake_config = types.SimpleNamespace(
            model_config=types.SimpleNamespace(multimodal_config=None)
        )
        monkeypatch.setattr(config_mod, "get_current_vllm_config", lambda: fake_config)
        assert is_vit_use_data_parallel() is False


# ── MMEncoderAttention tests ─────────────────────────────────────────────


@pytest.mark.usefixtures("default_vllm_config")
class TestMMEncoderAttention:

    def test_init_basic(self):
        attn = MMEncoderAttention(num_heads=4, head_size=64)
        assert attn.num_heads == 4
        assert attn.head_size == 64
        assert attn.num_kv_heads == 4
        assert attn.num_queries_per_kv == 1
        assert attn.scale is None

    def test_init_with_gqa(self):
        attn = MMEncoderAttention(num_heads=8, head_size=64, num_kv_heads=2)
        assert attn.num_kv_heads == 2
        assert attn.num_queries_per_kv == 4

    def test_init_invalid_gqa_raises(self):
        with pytest.raises(AssertionError):
            MMEncoderAttention(num_heads=7, head_size=64, num_kv_heads=3)

    def test_apply_scale_none(self):
        attn = MMEncoderAttention(num_heads=1, head_size=4, scale=None)
        q = torch.randn(1, 2, 4)
        out = attn._apply_scale(q)
        assert torch.equal(out, q)

    def test_apply_scale_value(self):
        attn = MMEncoderAttention(num_heads=1, head_size=4, scale=0.5)
        q = torch.ones(1, 2, 4)
        out = attn._apply_scale(q)
        assert torch.allclose(out, torch.full_like(q, 0.5))

    def test_maybe_expand_gqa_no_expand(self):
        attn = MMEncoderAttention(num_heads=4, head_size=8)
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        qo, ko, vo = attn._maybe_expand_gqa(q, k, v)
        assert torch.equal(qo, q)
        assert torch.equal(ko, k)
        assert torch.equal(vo, v)

    def test_maybe_expand_gqa_expand(self):
        attn = MMEncoderAttention(num_heads=4, head_size=8, num_kv_heads=2)
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 2, 8)
        v = torch.randn(1, 2, 2, 8)
        qo, ko, vo = attn._maybe_expand_gqa(q, k, v)
        assert ko.shape == (1, 2, 4, 8)
        assert vo.shape == (1, 2, 4, 8)

    def test_forward_native_sdpa_no_cu_seqlens(self):
        attn = MMEncoderAttention(num_heads=2, head_size=4, scale=0.5)
        bsz, seq_len, hidden = 1, 3, 8
        q = torch.randn(bsz, seq_len, hidden)
        k = torch.randn(bsz, seq_len, hidden)
        v = torch.randn(bsz, seq_len, hidden)
        out = attn.forward_native(q, k, v)
        assert out.shape == (bsz, seq_len, hidden)


# ── apply_rope tests ─────────────────────────────────────────────────────


class TestApplyRope:

    def test_output_shape_matches_input(self):
        dim = 8
        seq_len = 4
        xq = torch.randn(seq_len, dim)
        xk = torch.randn(seq_len, dim)
        freqs_cis = torch.polar(
            torch.ones(seq_len, dim // 2),
            torch.randn(seq_len, dim // 2),
        )
        xq_out, xk_out = apply_rope(xq, xk, freqs_cis)
        assert xq_out.shape == xq.shape
        assert xk_out.shape == xk.shape

    def test_output_dtype_matches_input(self):
        dim = 8
        seq_len = 2
        xq = torch.randn(seq_len, dim, dtype=torch.float32)
        xk = torch.randn(seq_len, dim, dtype=torch.float32)
        freqs_cis = torch.polar(
            torch.ones(seq_len, dim // 2),
            torch.zeros(seq_len, dim // 2),
        )
        xq_out, xk_out = apply_rope(xq, xk, freqs_cis)
        assert xq_out.dtype == xq.dtype
        assert xk_out.dtype == xk.dtype

    def test_output_shape_matches_input_with_head_dim(self):
        dim = 8
        seq_len = 3
        num_heads = 2
        xq = torch.randn(seq_len, num_heads, dim, dtype=torch.float32)
        xk = torch.randn(seq_len, num_heads, dim, dtype=torch.float32)
        freqs_cis = torch.polar(
            torch.ones(seq_len, dim // 2),
            torch.randn(seq_len, dim // 2),
        )
        xq_out, xk_out = apply_rope(xq, xk, freqs_cis)
        assert xq_out.shape == xq.shape
        assert xk_out.shape == xk.shape
        assert xq_out.dtype == xq.dtype
        assert xk_out.dtype == xk.dtype

    def test_invalid_freqs_dtype_raises(self):
        dim = 8
        seq_len = 2
        xq = torch.randn(seq_len, dim)
        xk = torch.randn(seq_len, dim)
        invalid_freqs = torch.randn(seq_len, dim // 2, dtype=torch.float32)
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, invalid_freqs)

    def test_invalid_ndim_raises(self):
        xq = torch.randn(2, 3, 4, 8)
        xk = torch.randn(2, 3, 4, 8)
        freqs_cis = torch.polar(torch.ones(2, 4), torch.zeros(2, 4))
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, freqs_cis)

    def test_invalid_prefix_shape_2d_raises(self):
        xq = torch.randn(3, 8)
        xk = torch.randn(3, 8)
        freqs_cis = torch.polar(torch.ones(2, 4), torch.zeros(2, 4))
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, freqs_cis)

    def test_invalid_prefix_shape_3d_raises(self):
        xq = torch.randn(3, 2, 8)
        xk = torch.randn(3, 2, 8)
        freqs_cis = torch.polar(torch.ones(2, 4), torch.zeros(2, 4))
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, freqs_cis)

    def test_invalid_last_dim_raises(self):
        xq = torch.randn(2, 7)
        xk = torch.randn(2, 7)
        freqs_cis = torch.polar(torch.ones(2, 4), torch.zeros(2, 4))
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, freqs_cis)

    def test_invalid_xk_shape_raises(self):
        xq = torch.randn(2, 8)
        xk = torch.randn(3, 8)
        freqs_cis = torch.polar(torch.ones(2, 4), torch.zeros(2, 4))
        with pytest.raises(AssertionError):
            apply_rope(xq, xk, freqs_cis)


# ── tpool_patch_merger tests ─────────────────────────────────────────────


class TestTpoolPatchMerger:

    def test_single_frame_merge_2x2(self):
        t, h, w = 1, 4, 4
        hidden = 32
        x = torch.randn(t * h * w, hidden)
        grid_thws = torch.tensor([[t, h, w]])
        outputs = tpool_patch_merger(x, grid_thws, merge_kernel_size=(2, 2))
        assert len(outputs) == 1
        nh, nw = h // 2, w // 2
        assert outputs[0].shape == (nh * nw, 2 * 2, hidden)

    def test_multi_frame_temporal_pooling(self):
        t, h, w = 3, 4, 4
        hidden = 16
        x = torch.randn(t * h * w, hidden)
        grid_thws = torch.tensor([[t, h, w]])
        outputs = tpool_patch_merger(x, grid_thws, merge_kernel_size=(2, 2))
        assert len(outputs) == 1
        nh, nw = h // 2, w // 2
        # After temporal pooling (mean over t), output is spatial only
        assert outputs[0].shape == (nh * nw, 4, hidden)

    def test_multiple_sequences(self):
        grid_thws = torch.tensor([[1, 4, 4], [2, 2, 2]])
        total_tokens = 1 * 4 * 4 + 2 * 2 * 2
        hidden = 8
        x = torch.randn(total_tokens, hidden)
        outputs = tpool_patch_merger(x, grid_thws, merge_kernel_size=(2, 2))
        assert len(outputs) == 2
        assert outputs[0].shape == (4, 4, hidden)  # (4/2)*(4/2) = 4 patches, 2*2 merge
        assert outputs[1].shape == (1, 4, hidden)  # (2/2)*(2/2) = 1 patch, 2*2 merge


# ── Rope2DPosEmbRepeated tests ───────────────────────────────────────────


class TestRope2DPosEmbRepeated:

    def test_get_freqs_cis_shape(self):
        dim = 16
        rope = Rope2DPosEmbRepeated(dim=dim, max_height=8, max_width=8)
        grid_thws = torch.tensor([[1, 4, 4]])
        freqs = rope.get_freqs_cis(grid_thws, device=torch.device("cpu"))
        expected_tokens = 1 * 4 * 4
        assert freqs.shape == (expected_tokens, dim // 2)

    def test_get_freqs_cis_multi_batch(self):
        dim = 16
        rope = Rope2DPosEmbRepeated(dim=dim, max_height=8, max_width=8)
        grid_thws = torch.tensor([[1, 2, 2], [2, 4, 4]])
        freqs = rope.get_freqs_cis(grid_thws, device=torch.device("cpu"))
        expected_tokens = 1 * 2 * 2 + 2 * 4 * 4
        assert freqs.shape == (expected_tokens, dim // 2)

    def test_invalid_dim_raises(self):
        with pytest.raises(AssertionError, match="divisible by 4"):
            Rope2DPosEmbRepeated(dim=10, max_height=8, max_width=8)

    def test_get_freqs_cis_out_of_range_raises(self):
        rope = Rope2DPosEmbRepeated(dim=16, max_height=4, max_width=4)
        with pytest.raises(AssertionError):
            rope.get_freqs_cis(torch.tensor([[1, 5, 4]]), device=torch.device("cpu"))


class TestVitHelperFunctions:

    def test_get_rope_shape_output_shape(self):
        org = torch.randn(2, 2, 4)
        out = vit_mod._get_rope_shape(org, interpolation_mode="nearest", shape=(3, 4))
        assert out.shape == (12, 4)

    def test_get_1d_sincos_pos_embed_from_grid_even_dim(self):
        # Keep this test independent from global default device (CPU/NPU).
        pos = np.arange(3, dtype=np.float32)
        emb = vit_mod.get_1d_sincos_pos_embed_from_grid(8, pos)
        assert emb.shape == (3, 8)

    def test_get_1d_sincos_pos_embed_from_grid_odd_dim_raises(self):
        with pytest.raises(AssertionError):
            vit_mod.get_1d_sincos_pos_embed_from_grid(
                7, np.arange(3, dtype=np.float32)
            )

    def test_get_1d_sincos_pos_embed_with_cls_token(self):
        emb = vit_mod.get_1d_sincos_pos_embed(8, t_size=3, cls_token=True)
        assert emb.shape == (4, 8)


class TestLearnable2DInterpPosEmbDividedFixed:

    def test_forward_without_interpolate_and_single_frame(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=2, width=2, num_frames=2, dim=4
        )
        x = torch.zeros(4, 4)
        out = pos(x, torch.tensor([[1, 2, 2]]))
        assert out.shape == (4, 4)

    def test_forward_with_interpolate_and_temporal_repeat(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=2, width=2, num_frames=3, dim=4
        )
        # Ensure parameter and buffers are colocated even if default device is NPU.
        pos = pos.to(pos.weight.device)
        x = torch.zeros(2, 4, device=pos.weight.device)
        out = pos(x, torch.tensor([[2, 1, 1]], device=pos.weight.device))
        assert out.shape == (2, 4)
        assert not torch.equal(out[0], out[1])

    def test_forward_t_exceeds_num_frames_raises(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=2, width=2, num_frames=1, dim=4
        )
        with pytest.raises(AssertionError):
            pos(torch.zeros(2, 4), torch.tensor([[2, 1, 1]]))


class TestMoonVision3dPatchEmbed:

    def test_invalid_patch_size_type_raises(self):
        with pytest.raises(AssertionError):
            MoonVision3dPatchEmbed(out_dim=8, patch_size=object())

    def test_unsupported_pos_emb_type_raises(self):
        with pytest.raises(NotImplementedError):
            MoonVision3dPatchEmbed(out_dim=8, patch_size=2, pos_emb_type="invalid")

    def test_forward_shape(self):
        embed = MoonVision3dPatchEmbed(
            out_dim=8,
            patch_size=2,
            pos_emb_height=2,
            pos_emb_width=2,
            pos_emb_time=2,
        )
        x = torch.randn(4, 3, 2, 2)
        out = embed(x, torch.tensor([[1, 2, 2]]))
        assert out.shape == (4, 8)


class TestMMProjectorAndVisionTowerHelpers:

    def test_mm_projector_forward_splits_back_by_sequence(self):
        vt_output = [torch.randn(2, 4), torch.randn(1, 4)]
        outputs = mm_projector_forward(torch.nn.Identity(), vt_output)
        assert len(outputs) == 2
        assert outputs[0].shape == (2, 4)
        assert outputs[1].shape == (1, 4)

    def test_vision_tower_forward_non_data_parallel(self):
        class DummyTower:
            def __call__(self, pixel_values, grid_thw):
                _ = pixel_values, grid_thw
                return [torch.randn(2, 4)]

        outputs = vision_tower_forward(
            vision_tower=DummyTower(),
            pixel_values=torch.randn(2, 3, 2, 2),
            grid_thw=torch.tensor([[1, 1, 2]]),
            mm_projector=torch.nn.Identity(),
            use_data_parallel=False,
        )
        assert len(outputs) == 1
        assert outputs[0].shape == (2, 4)

    def test_vision_tower_forward_data_parallel(self, monkeypatch):
        dummy_out = [torch.randn(3, 4)]

        monkeypatch.setattr(
            vit_mod,
            "run_dp_sharded_mrope_vision_model",
            lambda **kwargs: (_ for _ in ()).throw(AssertionError("bad rope"))
            if kwargs["rope_type"] != "rope_2d"
            else dummy_out,
        )

        outputs = vision_tower_forward(
            vision_tower=object(),
            pixel_values=torch.randn(3, 3, 2, 2),
            grid_thw=torch.tensor([[1, 1, 3]]),
            mm_projector=torch.nn.Identity(),
            use_data_parallel=True,
        )
        assert len(outputs) == 1
        assert outputs[0].shape == (3, 4)


# ── MLP2 tests ──────────────────────────────────────────────────────────


class TestMLP2:

    def test_forward_shape(self, mock_parallel_layers):
        mlp = MLP2([16, 32, 16], activation=torch.nn.GELU(), prefix="test")
        x = torch.randn(4, 16)
        out = mlp(x)
        assert out.shape == (4, 16)

    def test_forward_with_data_parallel(self, mock_parallel_layers):
        mlp = MLP2([8, 16, 8], activation=torch.nn.GELU(), use_data_parallel=True)
        assert mlp.use_data_parallel is True
        x = torch.randn(2, 8)
        out = mlp(x)
        assert out.shape == (2, 8)

    def test_dims_validation(self, mock_parallel_layers):
        with pytest.raises(AssertionError):
            MLP2([8, 16], activation=torch.nn.GELU())


# ── MoonViTEncoderLayer tests ────────────────────────────────────────────


@pytest.mark.usefixtures("default_vllm_config")
class TestMoonViTEncoderLayer:

    def test_construction(self, mock_parallel_layers):
        layer = MoonViTEncoderLayer(
            num_heads=2, hidden_dim=8, mlp_dim=16, attn_bias=True,
        )
        assert layer.num_heads == 2
        assert layer.hidden_dim == 8
        assert hasattr(layer, "norm0")
        assert hasattr(layer, "norm1")
        assert hasattr(layer, "mlp")
        assert hasattr(layer, "wqkv")
        assert hasattr(layer, "wo")
        assert hasattr(layer, "attn")

    def test_forward_shape(self, mock_parallel_layers):
        hidden_dim = 8
        num_heads = 2
        layer = MoonViTEncoderLayer(
            num_heads=num_heads, hidden_dim=hidden_dim, mlp_dim=16, attn_bias=True,
        )

        seq_len = 6
        hidden_states = torch.randn(seq_len, hidden_dim)
        cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)

        head_dim = hidden_dim // num_heads
        freqs_cis = torch.polar(
            torch.ones(seq_len, head_dim // 2),
            torch.zeros(seq_len, head_dim // 2),
        )

        out = layer(hidden_states, cu_seqlens, rope_freqs_cis=freqs_cis)
        assert out.shape == (seq_len, hidden_dim)


# ── MoonViT3dEncoder tests ──────────────────────────────────────────────


@pytest.mark.usefixtures("default_vllm_config")
class TestMoonViT3dEncoder:

    def test_construction(self, mock_parallel_layers):
        hidden_dim = 8
        encoder = MoonViT3dEncoder(
            hidden_dim=hidden_dim,
            num_layers=2,
            block_cfg={"num_heads": 2, "hidden_dim": hidden_dim,
                        "mlp_dim": 16, "activation": torch.nn.GELU(), "attn_bias": True},
            video_attn_type="spatial_temporal",
        )
        assert len(encoder.blocks) == 2
        assert hasattr(encoder, "final_layernorm")
        assert hasattr(encoder, "rope_2d")

    def test_invalid_attn_type_raises(self, mock_parallel_layers):
        with pytest.raises(AssertionError, match="spatial_temporal"):
            MoonViT3dEncoder(
                hidden_dim=8, num_layers=1,
                block_cfg={"num_heads": 2, "hidden_dim": 8,
                            "mlp_dim": 16, "activation": torch.nn.GELU(), "attn_bias": True},
                video_attn_type="invalid",
            )

    def test_forward_shape(self, mock_parallel_layers):
        hidden_dim = 8
        encoder = MoonViT3dEncoder(
            hidden_dim=hidden_dim,
            num_layers=1,
            block_cfg={"num_heads": 2, "hidden_dim": hidden_dim,
                        "mlp_dim": 16, "activation": torch.nn.GELU(), "attn_bias": True},
        )
        grid_thws = torch.tensor([[1, 2, 2]])
        total_tokens = 1 * 2 * 2
        hidden_states = torch.randn(total_tokens, hidden_dim)

        out = encoder(hidden_states, grid_thws)
        assert out.shape == (total_tokens, hidden_dim)


# ── MoonViT3dPretrainedModel tests ──────────────────────────────────────


@pytest.mark.usefixtures("default_vllm_config")
class TestMoonViT3dPretrainedModel:

    def test_construction(self, mock_parallel_layers):
        cfg = KimiK25VisionConfig(
            patch_size=2, hidden_size=8, num_attention_heads=2,
            num_hidden_layers=1, intermediate_size=16,
            init_pos_emb_height=2, init_pos_emb_width=2, init_pos_emb_time=2,
        )
        model = MoonViT3dPretrainedModel(cfg)
        assert hasattr(model, "patch_embed")
        assert hasattr(model, "encoder")
        assert model.merge_type == "sd2_tpool"

    def test_forward_shape(self, mock_parallel_layers):
        cfg = KimiK25VisionConfig(
            patch_size=2, hidden_size=8, num_attention_heads=2,
            num_hidden_layers=1, intermediate_size=16,
            init_pos_emb_height=2, init_pos_emb_width=2, init_pos_emb_time=2,
        )
        model = MoonViT3dPretrainedModel(cfg)
        # 4 patches: 1 frame, 2x2 grid, patch_size=2 => input (4, 3, 2, 2)
        pixel_values = torch.randn(4, 3, 2, 2)
        grid_thws = torch.tensor([[1, 2, 2]])
        outputs = model(pixel_values, grid_thws)
        # After tpool_patch_merger with merge_kernel_size=(2,2): 1 patch, 4 merge pixels
        assert isinstance(outputs, list)
        assert len(outputs) == 1
        assert outputs[0].shape[1] == 4  # kh * kw
        assert outputs[0].shape[2] == 8  # hidden_dim

    def test_unsupported_merge_type_raises(self, mock_parallel_layers):
        cfg = KimiK25VisionConfig(
            patch_size=2, hidden_size=8, num_attention_heads=2,
            num_hidden_layers=1, intermediate_size=16,
            init_pos_emb_height=2, init_pos_emb_width=2, init_pos_emb_time=2,
        )
        model = MoonViT3dPretrainedModel(cfg)
        model.merge_type = "unknown"
        with pytest.raises(NotImplementedError, match="unknown"):
            model(torch.randn(4, 3, 2, 2), torch.tensor([[1, 2, 2]]))


# ── KimiK25MultiModalProjector tests ────────────────────────────────────


class TestKimiK25MultiModalProjector:

    def test_construction(self, mock_parallel_layers):
        cfg = KimiK25VisionConfig(hidden_size=8, mm_hidden_size=16, merge_kernel_size=(2, 2))
        proj = KimiK25MultiModalProjector(cfg)
        assert proj.hidden_size == 8 * 2 * 2  # hidden * kh * kw
        assert hasattr(proj, "pre_norm")
        assert hasattr(proj, "linear_1")
        assert hasattr(proj, "linear_2")

    def test_forward_shape(self, mock_parallel_layers):
        cfg = KimiK25VisionConfig(hidden_size=8, mm_hidden_size=16, merge_kernel_size=(2, 2))
        proj = KimiK25MultiModalProjector(cfg)
        # Input: (num_patches, kh*kw, hidden_size)
        x = torch.randn(3, 4, 8)
        out = proj(x)
        # Projector merges each (kh*kw) patch group into one embedding.
        assert out.shape == (3, 16)


# ── MMEncoderAttention extended tests ────────────────────────────────────


@pytest.mark.usefixtures("default_vllm_config")
class TestMMEncoderAttentionExtended:

    def test_forward_sdpa_with_cu_seqlens(self, monkeypatch):
        monkeypatch.setattr(vit_mod, "vit_torch_sdpa_wrapper", _fake_vit_torch_sdpa_wrapper)
        attn = MMEncoderAttention(num_heads=2, head_size=4, scale=0.5)
        bsz, seq_len, hidden = 1, 6, 8
        q = torch.randn(bsz, seq_len, hidden)
        k = torch.randn(bsz, seq_len, hidden)
        v = torch.randn(bsz, seq_len, hidden)
        cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
        out = attn._forward_sdpa(q, k, v, cu_seqlens=cu_seqlens)
        assert out.shape == (bsz, seq_len, hidden)

    def test_enabled(self):
        assert MMEncoderAttention.enabled() is True

    def test_view_qkv_to_4d(self):
        attn = MMEncoderAttention(num_heads=2, head_size=4)
        bsz, q_len, kv_len = 1, 3, 3
        q = torch.randn(bsz, q_len, 8)
        k = torch.randn(bsz, kv_len, 8)
        v = torch.randn(bsz, kv_len, 8)
        qo, ko, vo = attn.view_qkv_to_4d(q, k, v, bsz, q_len, kv_len)
        assert qo.shape == (bsz, q_len, 2, 4)
        assert ko.shape == (bsz, kv_len, 2, 4)


# ── Learnable2DInterpPosEmbDivided_fixed extended tests ──────────────────


class TestLearnable2DInterpPosEmbInit:

    def test_init_attributes(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=4, width=4, num_frames=3, dim=8,
        )
        assert pos.height == 4
        assert pos.width == 4
        assert pos.num_frames == 3
        assert pos.dim == 8
        assert pos.interpolation_mode == "bicubic"
        assert pos.weight.shape == (4, 4, 8)
        assert pos.time_weight.shape == (3, 1, 8)

    def test_reset_parameters_reinitializes(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=2, width=2, num_frames=1, dim=4,
        )
        w_before = pos.weight.clone()
        pos.reset_parameters()
        # After re-init the weight should change (with overwhelming probability)
        assert not torch.equal(pos.weight, w_before)

    def test_custom_interpolation_mode(self):
        pos = Learnable2DInterpPosEmbDivided_fixed(
            height=2, width=2, num_frames=1, dim=4,
            interpolation_mode="nearest",
        )
        assert pos.interpolation_mode == "nearest"


# ── Rope2DPosEmbRepeated extended tests ──────────────────────────────────


class TestRope2DPosEmbRepeatedExtended:

    def test_init_attributes(self):
        rope = Rope2DPosEmbRepeated(dim=16, max_height=8, max_width=8, theta_base=5000)
        assert rope.dim == 16
        assert rope.max_height == 8
        assert rope.max_width == 8
        assert rope.theta_base == 5000

    def test_precompute_freqs_cis_shape(self):
        rope = Rope2DPosEmbRepeated(dim=16, max_height=4, max_width=4)
        freqs = rope._precompute_freqs_cis(torch.device("cpu"))
        assert freqs.shape == (4, 4, 16 // 2)
        assert freqs.dtype == torch.complex64

    def test_get_freqs_cis_caches_buffer(self):
        rope = Rope2DPosEmbRepeated(dim=16, max_height=8, max_width=8)
        assert not hasattr(rope, "freqs_cis")
        rope.get_freqs_cis(torch.tensor([[1, 2, 2]]), device=torch.device("cpu"))
        assert hasattr(rope, "freqs_cis")
        # Second call should use cached buffer
        freqs1 = rope.freqs_cis
        rope.get_freqs_cis(torch.tensor([[1, 3, 3]]), device=torch.device("cpu"))
        assert rope.freqs_cis is freqs1
