import pytest
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import omni_npu.v1.layers.attention.npu_mla as npu_mla_mod


class _FakeLinear:
    """Mimic linear modules: call(x) -> (y, None)."""

    def __init__(self, out_features: int, *, return_dtype=torch.float32):
        self.out_features = int(out_features)
        self.return_dtype = return_dtype

    def __call__(self, x):
        if isinstance(x, dict):
            x = x["x_int8"]
        y = torch.zeros((x.shape[0], self.out_features), dtype=self.return_dtype, device=x.device)
        return y, None

    def forward(self, x):
        return self.__call__(x)


class _FakeLayerNorm:
    def __init__(self, dim: int, eps: float = 1e-6):
        self.weight = torch.ones((dim,), dtype=torch.float32)
        self.variance_epsilon = eps

    def __call__(self, x):
        return x


class _FakeAggregateConv:
    def __call__(self, x, only_prefill=False, force_decode=False, short_prefill=False):
        return x


class _Fake_insert_tensor_by_start_loc():
    def __call__(self, x, insert_segment=None, start_loc=None):
        return x


class _FakeStream:
    def wait_stream(self, _other):
        return None


def _make_decode_meta(bs: int):
    return SimpleNamespace(
        query_cumlens=torch.arange(1, bs + 1, dtype=torch.int32),
        seq_lens=torch.full((bs,), 8, dtype=torch.int32),
        block_table=torch.zeros((bs, 4), dtype=torch.int32),
        slot_mapping=torch.arange(bs, dtype=torch.int64)
    )


def _make_prefill_meta(bs: int, *, max_query_len=2):
    return SimpleNamespace(
        seq_lens=torch.arange(1, bs + 1, dtype=torch.int32),
        query_cumlens=torch.arange(1, bs + 1, dtype=torch.int32),
        max_query_len=max_query_len,
        query_start_loc=[0] + torch.arange(1, bs + 1, dtype=torch.int32).tolist(),
        slot_mapping=torch.arange(bs, dtype=torch.int64),
        block_table=torch.zeros((bs, 4), dtype=torch.int32),
    )


class TestNPUMLAForwardRouting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up the mock for npu_mla_forward to work on CPU backend."""
        # Mock torch.ops.vllm.npu_mla_forward to call the actual npu_mla_forward function
        torch.ops.vllm.npu_mla_forward = npu_mla_mod.npu_mla_forward
    
    def _make_stub(self):
        m = SimpleNamespace()
        m.prefix = "layers.0"
        m.quant_symbol = False
        m._forward_prefill = MagicMock(
            side_effect=lambda hidden_states, *_args, **_kwargs: (
                hidden_states["x_int8"] if isinstance(hidden_states, dict) else hidden_states
            ) + 1
        )
        m._forward_decode = MagicMock(
            side_effect=lambda hidden_states, *_args, **_kwargs: (
                hidden_states["x_int8"] if isinstance(hidden_states, dict) else hidden_states
            ) + 2
        )
        m.param_sink_number = 128
        m.param_sink_with_value = True
        m.kv_lora_rank = 512
        m.qk_rope_head_dim = 64

        sink_k_pe = torch.zeros((128, m.qk_rope_head_dim), dtype=torch.bfloat16)
        sink_compressed_kv = torch.zeros((128, m.kv_lora_rank), dtype=torch.bfloat16)
        m.attn = SimpleNamespace(sink_k_pe=sink_k_pe,
            sink_compressed_kv=sink_compressed_kv,
            sink_populated=True,
        )
        return m

    def test_forward_routes_prefill_and_decode(self):
        m = self._make_stub()
        hs = torch.randn((3, 16), dtype=torch.float32)
        cos = torch.zeros((3, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((3, 1, 1, 4), dtype=torch.float32)

        fc = SimpleNamespace(attn_metadata=None, virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)
        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)
        self.assertTrue(torch.equal(out, hs + 1))

        m._forward_prefill.reset_mock()
        prefill_meta = _make_prefill_meta(3, max_query_len=2)
        fc = SimpleNamespace(attn_metadata=SimpleNamespace(prefill=prefill_meta, decode=None,
            num_actual_tokens=3, num_decodes=0, num_prefills=1, num_decode_tokens=0,
            slot_mapping=torch.arange(3, dtype=torch.int64)),
            virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)
        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)
        self.assertTrue(torch.equal(out, hs + 1))

        m._forward_decode.reset_mock()
        decode_meta = _make_decode_meta(2)
        fc = SimpleNamespace(attn_metadata=SimpleNamespace(prefill=None, decode=decode_meta,
            num_actual_tokens=2, num_decodes=2, num_prefills=0, num_decode_tokens=2,
            slot_mapping=torch.arange(2, dtype=torch.int64)),
            virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)
        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)
        expected = hs.clone()
        expected[:2] = hs[:2] + 2
        self.assertTrue(torch.equal(out, expected))

    def test_forward_attn_metadata_dict_extracts_prefix(self):
        m = self._make_stub()
        m.prefix = "layers.7"
        hs = torch.randn((2, 16), dtype=torch.float32)
        cos = torch.zeros((2, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((2, 1, 1, 4), dtype=torch.float32)

        decode_meta = _make_decode_meta(2)
        meta = SimpleNamespace(prefill=None, decode=decode_meta, num_actual_tokens=2, 
            num_decodes=2, num_prefills=0, num_decode_tokens=2, 
            slot_mapping=torch.arange(2, dtype=torch.int64))
        fc = SimpleNamespace(attn_metadata={f"{m.prefix}.attn": meta}, virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)
        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        self.assertTrue(torch.equal(out, hs + 2))
        self.assertEqual(m._forward_decode.call_count, 1)

    def test_forward_quant_symbol_wraps_hidden_states(self):
        m = self._make_stub()
        m.quant_symbol = True
        hs = torch.randn((2, 16), dtype=torch.float32)
        cos = torch.zeros((2, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((2, 1, 1, 4), dtype=torch.float32)
        fc = SimpleNamespace(attn_metadata=None, virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod.torch_npu,
            "npu_dynamic_quant",
            side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0],), dtype=torch.float32)),
            create=True,
        ):
            npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        passed_hs = m._forward_prefill.call_args[0][0]
        self.assertIsInstance(passed_hs, dict)
        self.assertIn("x_int8", passed_hs)
        self.assertIn("pertoken_scale", passed_hs)

    def test_insert_tensor_by_start_loc(self):
        raw = torch.tensor([[1], [2], [3], [4], [5]], dtype=torch.int32)
        insert = torch.tensor([[9], [8]], dtype=torch.int32)
        start_loc = [0, 2, 5]
        fc = SimpleNamespace(attn_metadata=None, virtual_engine=0)
        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention._insert_tensor_by_start_loc(raw, insert, start_loc)
        expected = torch.tensor([[9], [8], [1], [2], [9], [8], [3], [4], [5]], dtype=torch.int32)
        self.assertTrue(torch.equal(out, expected))


class TestNPUMLAPrefillDecode(unittest.TestCase):
    def _make_stub(self):
        m = SimpleNamespace()
        m.prefix = "layers.0"
        m.hidden_size = 16
        m.q_lora_rank = 12
        # Align with implementation's fixed latent_cache last dim (576).
        m.kv_lora_rank = 544
        m.num_local_heads = 2
        m.qk_nope_head_dim = 4
        m.qk_rope_head_dim = 32
        m.qk_head_dim = m.qk_nope_head_dim + m.qk_rope_head_dim
        m.v_head_dim = 8
        m.scaling = 0.5
        m.quant_symbol = False
        m.param_sink_number = 128
        m.param_sink_with_value = True
        m.sliding_window = 512
        m.rope_interleaved = False
        m.merge_q_kv_conv = False

        m.q_a_proj = _FakeLinear(m.q_lora_rank)
        m.kv_a_proj_with_mqa = _FakeLinear(m.kv_lora_rank + m.qk_rope_head_dim)
        m.q_a_layernorm = _FakeLayerNorm(m.q_lora_rank)
        m.kv_a_layernorm = _FakeLayerNorm(m.kv_lora_rank)
        m.q_b_proj = _FakeLinear(m.num_local_heads * m.qk_head_dim)
        m.kv_b_proj = _FakeLinear(m.num_local_heads * (m.qk_nope_head_dim + m.v_head_dim))
        m.o_proj = _FakeLinear(16)
        m.qa_conv = _FakeAggregateConv()
        m.compresskv_conv = _FakeAggregateConv()
        m.merge_conv = None
        m.o_conv = _FakeAggregateConv()
        m._insert_tensor_by_start_loc = _Fake_insert_tensor_by_start_loc()

        impl = SimpleNamespace(
            W_UK_T=torch.zeros((m.num_local_heads, m.qk_nope_head_dim, m.kv_lora_rank), dtype=torch.float32),
            W_UV=torch.zeros((m.num_local_heads, m.kv_lora_rank, m.v_head_dim), dtype=torch.float32),
            SHARE_MASK_TRIL_SPARSE=torch.ones((1,), dtype=torch.bool),
        )
        kv0 = torch.zeros((2, 128, m.kv_lora_rank), dtype=torch.float32)
        kv1 = torch.zeros((2, 128, m.qk_rope_head_dim), dtype=torch.float32)
        sink_k_pe = torch.zeros((128, m.qk_rope_head_dim), dtype=torch.bfloat16)
        sink_compressed_kv = torch.zeros((128, m.kv_lora_rank), dtype=torch.bfloat16)
        m.attn = SimpleNamespace(impl=impl, kv_cache=[(kv0, kv1)], sink_k_pe=sink_k_pe,
                                sink_compressed_kv=sink_compressed_kv,
                                sink_populated=True)
        m.config = self._fake_cfg()
        # npu_mla_forward and _forward_prefill call these methods on `self`.
        m._apply_attention = lambda **kwargs: torch.zeros(
            (kwargs["num_tokens"], m.num_local_heads, m.kv_lora_rank),
            dtype=torch.float32,
            device=kwargs["q_nope"].device,
        )
        m._forward_prefill_no_absorb = lambda hidden_states, *_args, **_kwargs: torch.zeros(
            (
                hidden_states["x_int8"].shape[0]
                if isinstance(hidden_states, dict)
                else hidden_states.shape[0],
                m.hidden_size,
            ),
            dtype=torch.float32,
        )
        return m

    def _fake_cfg(self, model_type="openpangu_v2"):
        return SimpleNamespace(
            model_type=model_type,
        )

    def test_forward_prefill_metadata_none_returns_zeroed_path(self):
        m = self._make_stub()
        bs = 4
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)

        with patch.object(
            npu_mla_mod.torch_npu, "npu_interleave_rope", side_effect=lambda x, c, s: x, create=True
        ):
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(m, hs, cos, sin, attn_metadata=None)

        self.assertEqual(tuple(out.shape), (bs, 16))

    def test_forward_prefill_merge_conv(self):
        m = self._make_stub()
        m.merge_q_kv_conv = True
        m.merge_conv = _FakeAggregateConv()
        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        meta = SimpleNamespace(
            prefill=_make_prefill_meta(bs, max_query_len=2),
            decode=None,
            slot_mapping=torch.arange(bs, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, capturing=False)
        fake_stream = _FakeStream()

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_pe = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
            kv_a = torch.zeros((bs, 1, 1, m.kv_lora_rank), dtype=torch.float32)
            return None, None, k_pe, kv_a

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        def _fake_fused_attention_score(*args, **kwargs):
            q_arg = args[0] if len(args) > 0 else kwargs["query"]
            return torch.zeros((q_arg.shape[0], q_arg.shape[1], m.v_head_dim), dtype=torch.float32), None

        def _fake_fused_attention_sink(*args, **kwargs):
            q_arg = kwargs["query"] if "query" in kwargs else args[0]
            query_heads = kwargs.get("num_query_heads", q_arg.shape[1])
            qlens = kwargs.get("actual_seq_qlen", None)
            if qlens is None:
                q_tokens = q_arg.shape[0]
            else:
                q_tokens = int(qlens[-1])
            return torch.zeros((q_tokens, query_heads, m.kv_lora_rank), dtype=torch.float32), None

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod, "named_stream", return_value=fake_stream
        ), patch.object(
            npu_mla_mod.torch, "npu", create=True
        ) as torch_npu_ns, patch.object(
            npu_mla_mod.torch_npu,
            "npu_dynamic_quant",
            side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0],), dtype=torch.float32)),
            create=True,
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache", side_effect=_fake_kv_rmsnorm_rope_cache, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_interleave_rope", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_rotary_mul", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_transpose_batchmatmul", side_effect=_fake_tbm, create=True
        ), patch.object(
            npu_mla_mod.torch.ops.npu, "npu_fused_infer_attention_score", side_effect=_fake_fused_attention_score, create=True
        ), patch.object(
            npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink", side_effect=_fake_fused_attention_sink, create=True
        ):
            torch_npu_ns.current_stream = lambda: fake_stream
            torch_npu_ns.stream = lambda _s: nullcontext()
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(m, hs, cos, sin, attn_metadata=meta.prefill)

        self.assertEqual(tuple(out.shape), (bs, 16))

    def test_forward_decode_merge_conv(self):
        m = self._make_stub()
        m.merge_q_kv_conv = True
        m.merge_conv = _FakeAggregateConv()
        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        meta = SimpleNamespace(
            prefill=None,
            decode=_make_decode_meta(bs),
            slot_mapping=torch.arange(bs, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, capturing=False)

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_rope = torch.zeros((2, 1, 128, m.qk_rope_head_dim), dtype=torch.float32)
            k_nope = torch.zeros((2, 1, 128, m.kv_lora_rank), dtype=torch.float32)
            return k_rope, k_nope, None, None

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache", side_effect=_fake_kv_rmsnorm_rope_cache, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_interleave_rope", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_rotary_mul", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_transpose_batchmatmul", side_effect=_fake_tbm, create=True
        ), patch.object(
            npu_mla_mod.NPUMLAImpl, "ensure_decode_attn_mask", return_value=None
        ), patch.object(
            npu_mla_mod.NPUMLAImpl, "DECORE_ATTN_MASK", torch.ones((1,), dtype=torch.bool), create=True
        ), patch.object(
            npu_mla_mod.torch.ops.npu,
            "npu_fused_infer_attention_score",
            return_value=(torch.zeros((m.num_local_heads, bs, m.kv_lora_rank), dtype=torch.float32),),
            create=True,
        ), patch.object(
            npu_mla_mod.torch.ops.custom,
            "npu_fused_infer_attention_sink",
            return_value=(torch.zeros((bs, m.num_local_heads, m.kv_lora_rank), dtype=torch.float32),),
            create=True,
         ):
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_decode(m, hs, cos, sin, attn_metadata=meta.decode)

        self.assertEqual(tuple(out.shape), (bs, 16))

    def test_forward_prefill_with_metadata_runs_attention_and_epilog(self):
        m = self._make_stub()
        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        meta = SimpleNamespace(
            prefill=_make_prefill_meta(bs, max_query_len=2),
            decode=None,
            slot_mapping=torch.arange(bs, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, capturing=False)
        fake_stream = _FakeStream()

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_pe = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
            kv_a = torch.zeros((bs, 1, 1, m.kv_lora_rank), dtype=torch.float32)
            return None, None, k_pe, kv_a

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        def _fake_fused_attention_score(*args, **kwargs):
            q_arg = args[0] if len(args) > 0 else kwargs["query"]
            return torch.zeros((q_arg.shape[0], q_arg.shape[1], m.v_head_dim), dtype=torch.float32), None

        def _fake_fused_attention_sink(*args, **kwargs):
            q_arg = kwargs["query"] if "query" in kwargs else args[0]
            query_heads = kwargs.get("num_query_heads", q_arg.shape[1])
            qlens = kwargs.get("actual_seq_qlen", None)
            if qlens is None:
                q_tokens = q_arg.shape[0]
            else:
                q_tokens = int(qlens[-1])
            return torch.zeros((q_tokens, query_heads, m.kv_lora_rank), dtype=torch.float32), None

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod, "named_stream", return_value=fake_stream
        ), patch.object(
            npu_mla_mod.torch, "npu", create=True
        ) as torch_npu_ns, patch.object(
            npu_mla_mod.torch_npu,
            "npu_dynamic_quant",
            side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0],), dtype=torch.float32)),
            create=True,
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache", side_effect=_fake_kv_rmsnorm_rope_cache, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_interleave_rope", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_rotary_mul", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_transpose_batchmatmul", side_effect=_fake_tbm, create=True
        ), patch.object(
            npu_mla_mod.torch.ops.npu, "npu_fused_infer_attention_score", side_effect=_fake_fused_attention_score, create=True
        ), patch.object(
            npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink", side_effect=_fake_fused_attention_sink, create=True
        ):
            torch_npu_ns.current_stream = lambda: fake_stream
            torch_npu_ns.stream = lambda _s: nullcontext()
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(m, hs, cos, sin, attn_metadata=meta.prefill)

        self.assertEqual(tuple(out.shape), (bs, 16))

    def test_forward_prefill_sink_path_pads_heads_and_runs_uv_epilog(self):
        m = self._make_stub()
        m.num_local_heads = 3  # force power-of-2 padding path (3 -> 4)
        m.q_b_proj = _FakeLinear(m.num_local_heads * m.qk_head_dim)
        m.kv_b_proj = _FakeLinear(m.num_local_heads * (m.qk_nope_head_dim + m.v_head_dim))
        m.o_conv = MagicMock(side_effect=lambda x, **kwargs: x)
        m.attn.impl.W_UK_T = torch.zeros((m.num_local_heads, m.qk_nope_head_dim, m.kv_lora_rank), dtype=torch.float32)
        m.attn.impl.W_UV = torch.zeros((m.num_local_heads, m.kv_lora_rank, m.v_head_dim), dtype=torch.float32)

        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        prefill_meta = _make_prefill_meta(bs, max_query_len=2)
        prefill_meta.seq_lens = [2 + m.param_sink_number, 3 + m.param_sink_number, 1 + m.param_sink_number]
        prefill_meta.block_table = torch.zeros((bs, 4), dtype=torch.int32)
        fc = SimpleNamespace(attn_metadata=SimpleNamespace(prefill=prefill_meta), virtual_engine=0, capturing=False)
        fake_stream = _FakeStream()

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_pe = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
            kv_a = torch.zeros((bs, 1, 1, m.kv_lora_rank), dtype=torch.float32)
            return None, None, k_pe, kv_a

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        sink_calls = {}

        def _fake_fused_attention_sink(*args, **kwargs):
            sink_calls["kwargs"] = kwargs
            q = kwargs["query"]
            q_tokens = int(kwargs["actual_seq_qlen"][-1])
            return torch.zeros((q_tokens, kwargs["num_query_heads"], m.kv_lora_rank), dtype=torch.float32), None

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod, "named_stream", return_value=fake_stream
        ), patch.object(
            npu_mla_mod.torch, "npu", create=True
        ) as torch_npu_ns, patch.object(
            npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache", side_effect=_fake_kv_rmsnorm_rope_cache, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_rotary_mul", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_transpose_batchmatmul", side_effect=_fake_tbm, create=True
        ), patch.object(
            npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink", side_effect=_fake_fused_attention_sink, create=True
        ):
            torch_npu_ns.current_stream = lambda: fake_stream
            torch_npu_ns.stream = lambda _s: nullcontext()
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(m, hs, cos, sin, attn_metadata=prefill_meta)

        self.assertEqual(tuple(out.shape), (bs, 16))
        if "kwargs" in sink_calls:
            self.assertEqual(sink_calls["kwargs"]["num_query_heads"], 4)
            self.assertEqual(sink_calls["kwargs"]["actual_seq_kvlen"], prefill_meta.seq_lens)

    def test_forward_decode_runs_decode_attention_path(self):
        m = self._make_stub()
        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        meta = SimpleNamespace(
            prefill=None,
            decode=_make_decode_meta(bs),
            slot_mapping=torch.arange(bs, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, capturing=False)

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_rope = torch.zeros((2, 1, 128, m.qk_rope_head_dim), dtype=torch.float32)
            k_nope = torch.zeros((2, 1, 128, m.kv_lora_rank), dtype=torch.float32)
            return k_rope, k_nope, None, None

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), patch.object(
            npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache", side_effect=_fake_kv_rmsnorm_rope_cache, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_interleave_rope", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_rotary_mul", side_effect=lambda x, c, s: x, create=True
        ), patch.object(
            npu_mla_mod.torch_npu, "npu_transpose_batchmatmul", side_effect=_fake_tbm, create=True
        ), patch.object(
            npu_mla_mod.NPUMLAImpl, "ensure_decode_attn_mask", return_value=None
        ), patch.object(
            npu_mla_mod.torch.ops.npu,
            "npu_fused_infer_attention_score",
            return_value=(torch.zeros((m.num_local_heads, bs, m.kv_lora_rank), dtype=torch.float32),),
            create=True,
        ), patch.object(
            npu_mla_mod.torch.ops.custom,
            "npu_fused_infer_attention_sink",
            return_value=(torch.zeros((bs, m.num_local_heads, m.kv_lora_rank), dtype=torch.float32),),
            create=True,
         ):
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_decode(m, hs, cos, sin, attn_metadata=meta.decode)

        self.assertEqual(tuple(out.shape), (bs, 16))

    def test_forward_prefill_decode_mixed_both_paths(self):
        """Test the case when both prefill and decode metadata are present."""
        m = self._make_stub()
        m._forward_prefill = MagicMock(return_value=torch.randn((3, 16), dtype=torch.float32))
        m._forward_decode = MagicMock(return_value=torch.randn((2, 16), dtype=torch.float32))

        num_decode_tokens = 2
        num_prefill_tokens = 3
        num_actual_tokens = num_decode_tokens + num_prefill_tokens

        hs = torch.randn((num_actual_tokens, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((num_actual_tokens, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((num_actual_tokens, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)

        # Create metadata with both decode and prefill
        prefill_meta = _make_prefill_meta(3, max_query_len=2)
        decode_meta = _make_decode_meta(2)

        meta = SimpleNamespace(
            prefill=prefill_meta,
            decode=decode_meta,
            num_actual_tokens=num_actual_tokens,
            num_decodes=2,
            num_prefills=3,
            num_decode_tokens=num_decode_tokens,
            slot_mapping=torch.arange(num_actual_tokens, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        # Verify that both forward_prefill and forward_decode were called with pd_mixed_flag=True
        self.assertEqual(m._forward_prefill.call_count, 1)
        self.assertEqual(m._forward_decode.call_count, 1)

        # Check that prefill was called with the correct hidden_states and flags
        prefill_call_args = m._forward_prefill.call_args
        prefill_hs = prefill_call_args[0][0]
        self.assertEqual(prefill_hs.shape[0], num_prefill_tokens)
        pd_mixed_flag_prefill = prefill_call_args[1].get("pd_mixed_flag", False)
        self.assertTrue(pd_mixed_flag_prefill)

        # Check that decode was called with the correct hidden_states and flags
        decode_call_args = m._forward_decode.call_args
        decode_hs = decode_call_args[0][0]
        self.assertEqual(decode_hs.shape[0], num_decode_tokens)
        pd_mixed_flag_decode = decode_call_args[1].get("pd_mixed_flag", False)
        self.assertTrue(pd_mixed_flag_decode)

        # Verify output shape combines both outputs
        self.assertEqual(out.shape, (num_actual_tokens, m.hidden_size))

    def test_forward_decode_only_slices_to_num_actual_tokens_and_pads_back(self):
        m = self._make_stub()
        bs = 5
        num_actual_tokens = 2
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)

        decode_meta = _make_decode_meta(num_actual_tokens)
        m._forward_decode = MagicMock(return_value=torch.full((num_actual_tokens, m.hidden_size), 3.0))
        meta = SimpleNamespace(
            prefill=None,
            decode=decode_meta,
            num_actual_tokens=num_actual_tokens,
            num_decodes=num_actual_tokens,
            num_prefills=0,
            num_decode_tokens=num_actual_tokens,
            slot_mapping=torch.arange(num_actual_tokens, dtype=torch.int64),
        )
        fc = SimpleNamespace(attn_metadata=meta, virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        call_hs = m._forward_decode.call_args[0][0]
        self.assertEqual(call_hs.shape[0], num_actual_tokens)
        self.assertEqual(meta.decode.slot_mapping.shape[0], num_actual_tokens)
        self.assertEqual(tuple(out.shape), tuple(hs.shape))
        self.assertTrue(torch.equal(out[:num_actual_tokens], torch.full((num_actual_tokens, m.hidden_size), 3.0)))
        self.assertTrue(torch.equal(out[num_actual_tokens:], hs[num_actual_tokens:]))


class TestNPUMLAMergeConvInit(unittest.TestCase):
    """Test merge_conv initialization logic in __init__ method."""

    def _fake_cfg(self, rope_type="default", apply_yarn=True, torch_dtype=torch.bfloat16, use_mome=True):
        return SimpleNamespace(
            rms_norm_eps=1e-6,
            rope_parameters={
                "rope_type": rope_type,
                "apply_yarn_scaling": apply_yarn,
                "factor": 2.0,
                "mscale_all_dim": False,
            },
            torch_dtype=torch_dtype,
            use_mome=use_mome,
        )

    @staticmethod
    def _fake_vllm_config():
        return SimpleNamespace(
            kv_transfer_config=None,
            speculative_config=None,
            cache_config=SimpleNamespace(block_size=16),
        )

    @pytest.mark.usefixtures("default_vllm_config")
    @patch("omni_npu.model_config.config_loader.loader.model_extra_config")
    @patch("omni_npu.v1.layers.attention.npu_mla.RMSNorm")
    @patch("omni_npu.v1.layers.attention.npu_mla.ReplicatedLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ColumnParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.RowParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.get_rope")
    @patch("omni_npu.v1.layers.attention.npu_mla.MLAAttention")
    @patch.object(npu_mla_mod, "get_tensor_model_parallel_world_size", return_value=1)
    def test_init_merge_conv_created_when_merge_q_kv_conv_true(
        self,
        mock_tp,
        mock_attn,
        mock_rope,
        mock_row,
        mock_col,
        mock_rep,
        mock_rms,
        mock_model_extra_config,
    ):
        """Test that merge_conv is created when merge_q_kv_conv is True."""
        # Setup mock for AggregateConv since it's imported via try/except
        mock_aggregate_conv = MagicMock()
        npu_mla_mod.AggregateConv = mock_aggregate_conv

        mock_model_extra_config.operator_opt_config = SimpleNamespace(
            merge_q_kv_conv=True,
            use_noncontiguous_kv=False,
        )
        mock_aggregate_conv.return_value = MagicMock()
        mock_rms.return_value = MagicMock()
        mock_rep.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_row.return_value = MagicMock()
        mock_rope.return_value = MagicMock()
        mock_attn.return_value = MagicMock()

        m = npu_mla_mod.NPUDeepseekMLAAttention(
            vllm_config=self._fake_vllm_config(),
            config=self._fake_cfg(),
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            q_lora_rank=12,
            kv_lora_rank=8,
            cache_config=None,
            quant_config=None,
            prefix="layers.0",
        )

        # Verify merge_conv was created with correct arguments
        self.assertTrue(hasattr(m, "merge_conv"))
        self.assertTrue(mock_aggregate_conv.called)

    @pytest.mark.usefixtures("default_vllm_config")
    @patch("omni_npu.model_config.config_loader.loader.model_extra_config")
    @patch("omni_npu.v1.layers.attention.npu_mla.RMSNorm")
    @patch("omni_npu.v1.layers.attention.npu_mla.ReplicatedLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ColumnParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.RowParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.get_rope")
    @patch("omni_npu.v1.layers.attention.npu_mla.MLAAttention")
    @patch.object(npu_mla_mod, "get_tensor_model_parallel_world_size", return_value=1)
    def test_init_merge_conv_is_none_when_merge_q_kv_conv_false(
        self,
        mock_tp,
        mock_attn,
        mock_rope,
        mock_row,
        mock_col,
        mock_rep,
        mock_rms,
        mock_model_extra_config,
    ):
        """Test that merge_conv is None when merge_q_kv_conv is False."""
        # Setup mock for AggregateConv since it's imported via try/except
        mock_aggregate_conv = MagicMock()
        npu_mla_mod.AggregateConv = mock_aggregate_conv

        mock_model_extra_config.operator_opt_config = SimpleNamespace(
            merge_q_kv_conv=False,
            use_noncontiguous_kv=False,
        )
        mock_aggregate_conv.return_value = MagicMock()
        mock_rms.return_value = MagicMock()
        mock_rep.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_row.return_value = MagicMock()
        mock_rope.return_value = MagicMock()
        mock_attn.return_value = MagicMock()

        m = npu_mla_mod.NPUDeepseekMLAAttention(
            vllm_config=self._fake_vllm_config(),
            config=self._fake_cfg(),
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            q_lora_rank=12,
            kv_lora_rank=8,
            cache_config=None,
            quant_config=None,
            prefix="layers.0",
        )

        # Verify merge_conv is None
        self.assertTrue(hasattr(m, "merge_conv"))
        self.assertIsNone(m.merge_conv)
        self.assertEqual(m.merge_q_kv_conv, False)

        # Cleanup
        delattr(npu_mla_mod, "AggregateConv")

    @pytest.mark.usefixtures("default_vllm_config")
    @patch("omni_npu.model_config.config_loader.loader.model_extra_config")
    @patch("omni_npu.v1.layers.attention.npu_mla.RMSNorm")
    @patch("omni_npu.v1.layers.attention.npu_mla.ReplicatedLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ColumnParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.RowParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.get_rope")
    @patch("omni_npu.v1.layers.attention.npu_mla.MLAAttention")
    @patch.object(npu_mla_mod, "get_tensor_model_parallel_world_size", return_value=1)
    def test_init_merge_conv_is_none_when_use_mome_false(
        self,
        mock_tp,
        mock_attn,
        mock_rope,
        mock_row,
        mock_col,
        mock_rep,
        mock_rms,
        mock_model_extra_config,
    ):
        """Test that merge_conv is None when use_mome is False, regardless of merge_q_kv_conv."""
        # Setup mock for AggregateConv since it's imported via try/except
        mock_aggregate_conv = MagicMock()
        npu_mla_mod.AggregateConv = mock_aggregate_conv

        mock_model_extra_config.operator_opt_config = SimpleNamespace(
            merge_q_kv_conv=True,
            use_noncontiguous_kv=False,
        )
        mock_rms.return_value = MagicMock()
        mock_rep.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_row.return_value = MagicMock()
        mock_rope.return_value = MagicMock()
        mock_attn.return_value = MagicMock()

        cfg = self._fake_cfg(use_mome=False)

        m = npu_mla_mod.NPUDeepseekMLAAttention(
            vllm_config=self._fake_vllm_config(),
            config=cfg,
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            q_lora_rank=12,
            kv_lora_rank=8,
            cache_config=None,
            quant_config=None,
            prefix="layers.0",
        )

        # Verify merge_conv is None and merge_q_kv_conv is False when use_mome is False
        self.assertIsNone(m.merge_conv)
        self.assertEqual(m.merge_q_kv_conv, False)

        # Cleanup
        delattr(npu_mla_mod, "AggregateConv")


class TestNPUMLAInit(unittest.TestCase):
    def _fake_cfg(self, rope_type="default", apply_yarn=True, torch_dtype=torch.bfloat16):
        return SimpleNamespace(
            rms_norm_eps=1e-6,
            rope_parameters={
                "rope_type": rope_type,
                "apply_yarn_scaling": apply_yarn,
                "factor": 2.0,
                "mscale_all_dim": False,
            },
            torch_dtype=torch_dtype,
        )

    @staticmethod
    def _fake_vllm_config():
        return SimpleNamespace(
            kv_transfer_config=None,
            speculative_config=None,
            cache_config=SimpleNamespace(block_size=16),
        )

    @patch.object(npu_mla_mod, "get_tensor_model_parallel_world_size", return_value=1)
    @patch("omni_npu.v1.layers.attention.npu_mla.MLAAttention")
    @patch("omni_npu.v1.layers.attention.npu_mla.get_rope")
    @patch("omni_npu.v1.layers.attention.npu_mla.RowParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ColumnParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ReplicatedLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.RMSNorm")
    @pytest.mark.usefixtures("default_vllm_config")
    def test_init_basic_default_rope(
        self, mock_rms, mock_rep, mock_col, mock_row, mock_rope, mock_attn, mock_tp
    ):
        mock_rms.return_value = MagicMock()
        mock_rep.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_row.return_value = MagicMock()
        mock_rope.return_value = MagicMock()
        mock_attn.return_value = MagicMock()

        m = npu_mla_mod.NPUDeepseekMLAAttention(
            vllm_config=self._fake_vllm_config(),
            config=self._fake_cfg(),
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            q_lora_rank=12,
            kv_lora_rank=8,
            cache_config=None,
            quant_config=None,
            prefix="layers.0",
        )
        self.assertEqual(m.num_local_heads, 4)
        self.assertTrue(hasattr(m, "attn"))
        self.assertTrue(hasattr(m, "rotary_emb"))

    @patch.object(npu_mla_mod, "get_tensor_model_parallel_world_size", return_value=1)
    @patch("omni_npu.v1.layers.attention.npu_mla.yarn_get_mscale", return_value=2.0)
    @patch("omni_npu.v1.layers.attention.npu_mla.MLAAttention")
    @patch("omni_npu.v1.layers.attention.npu_mla.get_rope")
    @patch("omni_npu.v1.layers.attention.npu_mla.RowParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ColumnParallelFlashCommLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.ReplicatedLinear")
    @patch("omni_npu.v1.layers.attention.npu_mla.RMSNorm")
    @pytest.mark.usefixtures("default_vllm_config")
    def test_init_non_default_rope_rewrites_type_and_applies_yarn_scaling(
        self, mock_rms, mock_rep, mock_col, mock_row, mock_rope, mock_attn, mock_mscale, mock_tp
    ):
        mock_rms.return_value = MagicMock()
        mock_rep.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_row.return_value = MagicMock()
        mock_rope.return_value = MagicMock()
        mock_attn.return_value = MagicMock()

        cfg = self._fake_cfg(rope_type="not_default", apply_yarn=True)
        m = npu_mla_mod.NPUDeepseekMLAAttention(
            vllm_config=self._fake_vllm_config(),
            config=cfg,
            hidden_size=16,
            num_heads=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            q_lora_rank=12,
            kv_lora_rank=8,
            cache_config=None,
            quant_config=None,
            prefix="layers.1",
        )
        self.assertEqual(cfg.rope_parameters["rope_type"], "deepseek_yarn")
        self.assertGreater(m.scaling, 0)
        self.assertTrue(mock_mscale.called)


class TestNPUMLASequenceParallel(unittest.TestCase):
    """Cover SP paths: lines 312-313, 468, 511, 528-592, 628-629, 739, 805-808, 842-849, 889-890."""

    @classmethod
    def setUpClass(cls):
        torch.ops.vllm.npu_mla_forward = npu_mla_mod.npu_mla_forward

    def _make_stub(self):
        m = SimpleNamespace()
        m.prefix = "layers.0"
        m.hidden_size = 16
        m.q_lora_rank = 12
        m.kv_lora_rank = 544
        m.num_local_heads = 2
        m.qk_nope_head_dim = 4
        m.qk_rope_head_dim = 32
        m.qk_head_dim = m.qk_nope_head_dim + m.qk_rope_head_dim
        m.v_head_dim = 8
        m.scaling = 0.5
        m.quant_symbol = False
        m.param_sink_number = 128
        m.param_sink_with_value = True
        m.sliding_window = 512
        m.rope_interleaved = False
        m.merge_q_kv_conv = False

        m.q_a_proj = _FakeLinear(m.q_lora_rank)
        m.kv_a_proj_with_mqa = _FakeLinear(m.kv_lora_rank + m.qk_rope_head_dim)
        m.q_a_layernorm = _FakeLayerNorm(m.q_lora_rank)
        m.kv_a_layernorm = _FakeLayerNorm(m.kv_lora_rank)
        m.q_b_proj = _FakeLinear(m.num_local_heads * m.qk_head_dim)
        m.kv_b_proj = _FakeLinear(m.num_local_heads * (m.qk_nope_head_dim + m.v_head_dim))
        m.o_proj = _FakeLinear(16)
        m.o_proj.y_transform = "ReduceScatter"
        m.qa_conv = _FakeAggregateConv()
        m.compresskv_conv = _FakeAggregateConv()
        m.merge_conv = None
        m.o_conv = _FakeAggregateConv()
        m._insert_tensor_by_start_loc = _Fake_insert_tensor_by_start_loc()

        impl = SimpleNamespace(
            W_UK_T=torch.zeros((m.num_local_heads, m.qk_nope_head_dim, m.kv_lora_rank), dtype=torch.float32),
            W_UV=torch.zeros((m.num_local_heads, m.kv_lora_rank, m.v_head_dim), dtype=torch.float32),
            SHARE_MASK_TRIL_SPARSE=torch.ones((1,), dtype=torch.bool),
        )
        kv0 = torch.zeros((2, 128, m.kv_lora_rank), dtype=torch.float32)
        kv1 = torch.zeros((2, 128, m.qk_rope_head_dim), dtype=torch.float32)
        sink_k_pe = torch.zeros((128, m.qk_rope_head_dim), dtype=torch.bfloat16)
        sink_compressed_kv = torch.zeros((128, m.kv_lora_rank), dtype=torch.bfloat16)
        m.attn = SimpleNamespace(impl=impl, kv_cache=[(kv0, kv1)], sink_k_pe=sink_k_pe,
                                sink_compressed_kv=sink_compressed_kv,
                                sink_populated=True)
        m.config = SimpleNamespace(model_type="openpangu_v2")
        m._apply_attention = lambda **kwargs: torch.zeros(
            (kwargs["num_tokens"], m.num_local_heads, m.kv_lora_rank),
            dtype=torch.float32,
            device=kwargs["q_nope"].device,
        )
        m._forward_prefill_no_absorb = lambda hidden_states, *_args, **_kwargs: torch.zeros(
            (
                hidden_states["x_int8"].shape[0]
                if isinstance(hidden_states, dict)
                else hidden_states.shape[0],
                m.hidden_size,
            ),
            dtype=torch.float32,
        )
        return m

    def _mock_tp_group(self):
        return SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            device_group=None,
            all_gather=lambda x, dim=0: torch.cat([x, x], dim=dim),
        )

    def _sp_config(self, ena_sp=True, kv_nz=False):
        return SimpleNamespace(
            parall_config=SimpleNamespace(ena_seq_parallel=ena_sp),
            operator_opt_config=SimpleNamespace(
                kv_nz=kv_nz,
                use_noncontiguous_kv=False,
                enable_prefill_mla_absorb_pa=False,
                merge_q_kv_conv=False,
            ),
        )

    # ===== _forward_decode SP (lines 312-313, 468) =====
    def test_forward_decode_with_seq_parallel(self):
        """Lines 312-313: ag_tokens for q/kv; line 468: align_tokens before o_proj."""
        m = self._make_stub()
        tok = 5  # odd to exercise align_tokens padding
        sp_len = 3  # ceil(5/2)
        hs = torch.randn((sp_len, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        meta = _make_decode_meta(tok)
        fc = SimpleNamespace(attn_metadata=None, virtual_engine=0, capturing=False)

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            k_rope = torch.zeros((2, 1, 128, m.qk_rope_head_dim), dtype=torch.float32)
            k_nope = torch.zeros((2, 1, 128, m.kv_lora_rank), dtype=torch.float32)
            return k_rope, k_nope, None, None

        def _fake_tbm(x, w, perm_y=None):
            return torch.zeros((x.shape[0], x.shape[1], w.shape[2]), dtype=torch.float32)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(True)), \
             patch.object(npu_mla_mod, "get_tp_group", return_value=self._mock_tp_group()), \
             patch.object(npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache",
                         side_effect=_fake_kv_rmsnorm_rope_cache, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_interleave_rope",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_rotary_mul",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_transpose_batchmatmul",
                         side_effect=_fake_tbm, create=True), \
             patch.object(npu_mla_mod.NPUMLAImpl, "ensure_decode_attn_mask", return_value=None), \
             patch.object(npu_mla_mod.NPUMLAImpl, "DECORE_ATTN_MASK",
                         torch.ones((1,), dtype=torch.bool), create=True), \
             patch.object(npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink",
                         return_value=(torch.zeros((tok, 2, m.kv_lora_rank), dtype=torch.float32),),
                         create=True):
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_decode(
                m, hs, cos, sin, attn_metadata=meta)

        # align_tokens pads tok=5 to 6 (sp_size=2), o_proj gives (6, 16)
        self.assertEqual(out.shape[1], 16)
        self.assertEqual(out.shape[0], 6)  # padded from 5

    # ===== _forward_prefill SP no metadata (line 511) =====
    def test_forward_prefill_sp_no_metadata(self):
        """Line 511: seq_parallel.align_tokens in dummy_run path."""
        m = self._make_stub()
        tok = 5  # odd to exercise align_tokens padding
        sp_len = 3

        hs = torch.randn((sp_len, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)

        with patch.object(npu_mla_mod, "model_extra_config", self._sp_config(True)), \
             patch.object(npu_mla_mod, "get_tp_group", return_value=self._mock_tp_group()), \
             patch.object(npu_mla_mod.torch_npu, "npu_interleave_rope",
                         side_effect=lambda x, c, s: x, create=True):
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(
                m, hs, cos, sin, attn_metadata=None)

        # Current path keeps local SP slice length in dummy prefill path.
        self.assertEqual(out.shape, (sp_len, 16))

    # ===== _forward_prefill SP with metadata (lines 528-592, 739) =====
    def test_forward_prefill_with_seq_parallel_and_metadata(self):
        """Lines 528-592: SP prefill stream overlap; line 739: align_tokens."""
        m = self._make_stub()
        tok = 6
        sp_len = 3

        hs = torch.randn((sp_len, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((tok, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        prefill_meta = _make_prefill_meta(tok, max_query_len=2)
        fc = SimpleNamespace(
            attn_metadata=SimpleNamespace(prefill=prefill_meta, decode=None,
                slot_mapping=torch.arange(tok, dtype=torch.int64)),
            virtual_engine=0, capturing=False)
        fake_stream = _FakeStream()

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            n = args[0].shape[0]
            k_pe = torch.zeros((n, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
            kv_a = torch.zeros((n, 1, 1, m.kv_lora_rank), dtype=torch.float32)
            return None, None, k_pe, kv_a

        def _fake_fused_attention(*args, **kwargs):
            q_arg = args[0]
            return torch.zeros((q_arg.shape[0], q_arg.shape[1], m.v_head_dim), dtype=torch.float32), None

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(True)), \
             patch.object(npu_mla_mod, "get_tp_group", return_value=self._mock_tp_group()), \
             patch.object(npu_mla_mod, "named_stream", return_value=fake_stream), \
             patch.object(npu_mla_mod.torch, "npu", create=True) as torch_npu_ns, \
             patch.object(npu_mla_mod.torch_npu, "npu_dynamic_quant",
                         side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0],))),
                         create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache",
                         side_effect=_fake_kv_rmsnorm_rope_cache, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_interleave_rope",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_rotary_mul",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch.ops.npu, "npu_fused_infer_attention_score",
                         side_effect=_fake_fused_attention, create=True), \
             patch.object(npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink",
                         side_effect=_fake_fused_attention, create=True):
            torch_npu_ns.current_stream = lambda: fake_stream
            torch_npu_ns.stream = lambda _s: nullcontext()
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(
                m, hs, cos, sin, attn_metadata=prefill_meta)

        self.assertEqual(out.shape[1], 16)

    # ===== _forward_prefill non-SP quant (lines 628-629) =====
    def test_forward_prefill_nonsp_quant_symbol(self):
        """Lines 628-629: quant_symbol=True in non-SP path with real metadata."""
        m = self._make_stub()
        m.quant_symbol = True
        m.param_sink_number = 0
        bs = 3
        hs = torch.randn((bs, m.hidden_size), dtype=torch.float32)
        cos = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        sin = torch.zeros((bs, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
        prefill_meta = _make_prefill_meta(bs, max_query_len=2)
        fc = SimpleNamespace(
            attn_metadata=SimpleNamespace(prefill=prefill_meta, decode=None,
                slot_mapping=torch.arange(bs, dtype=torch.int64)),
            virtual_engine=0, capturing=False)
        fake_stream = _FakeStream()

        def _fake_kv_rmsnorm_rope_cache(*args, **kwargs):
            n = args[0].shape[0]
            k_pe = torch.zeros((n, 1, 1, m.qk_rope_head_dim), dtype=torch.float32)
            kv_a = torch.zeros((n, 1, 1, m.kv_lora_rank), dtype=torch.float32)
            return None, None, k_pe, kv_a

        def _fake_fused_attention(*args, **kwargs):
            q_arg = args[0]
            return torch.zeros((q_arg.shape[0], q_arg.shape[1], m.v_head_dim), dtype=torch.float32), None

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(False)), \
             patch.object(npu_mla_mod, "named_stream", return_value=fake_stream), \
             patch.object(npu_mla_mod.torch, "npu", create=True) as torch_npu_ns, \
             patch.object(npu_mla_mod.torch_npu, "npu_dynamic_quant",
                         side_effect=lambda x: (x.to(torch.int8), torch.ones((x.shape[0],))),
                         create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_kv_rmsnorm_rope_cache",
                         side_effect=_fake_kv_rmsnorm_rope_cache, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_interleave_rope",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch_npu, "npu_rotary_mul",
                         side_effect=lambda x, c, s: x, create=True), \
             patch.object(npu_mla_mod.torch.ops.npu, "npu_fused_infer_attention_score",
                         side_effect=_fake_fused_attention, create=True), \
             patch.object(npu_mla_mod.torch.ops.custom, "npu_fused_infer_attention_sink",
                         side_effect=_fake_fused_attention, create=True):
            torch_npu_ns.current_stream = lambda: fake_stream
            torch_npu_ns.stream = lambda _s: nullcontext()
            out = npu_mla_mod.NPUDeepseekMLAAttention._forward_prefill(
                m, hs, cos, sin, attn_metadata=prefill_meta)

        self.assertEqual(out.shape, (bs, 16))

    # ===== npu_mla_forward: _pad_to_in_tok (lines 805-808) =====
    def test_npu_mla_forward_pad_to_in_tok(self):
        """Lines 805-808: output padded to hidden_states.shape[0]."""
        m = self._make_stub()
        in_tok = 5
        returned_tok = 3
        m._forward_prefill = MagicMock(
            return_value=torch.randn((returned_tok, 16), dtype=torch.float32))

        hs = torch.randn((in_tok, 16), dtype=torch.float32)
        cos = torch.zeros((in_tok, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((in_tok, 1, 1, 4), dtype=torch.float32)

        prefill_meta = _make_prefill_meta(returned_tok, max_query_len=2)
        fc = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                prefill=prefill_meta, decode=None,
                num_actual_tokens=in_tok, num_decodes=0, num_prefills=1,
                num_decode_tokens=0,
                slot_mapping=torch.arange(in_tok, dtype=torch.int64)),
            virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(False)):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        self.assertEqual(out.shape[0], in_tok)

    # ===== npu_mla_forward: sp_disabled SP (lines 842-849) =====
    def test_npu_mla_forward_sp_disabled_decode_only(self):
        """Lines 842-849: sp_disabled context manager with SP enabled, decode-only."""
        m = self._make_stub()
        m.o_proj.y_transform = "ReduceScatter"
        tok = 4
        sp_len = 2  # ceil(4/2)

        m._forward_decode = MagicMock(
            return_value=torch.randn((tok, 16), dtype=torch.float32))

        hs = torch.randn((sp_len, 16), dtype=torch.float32)
        cos = torch.zeros((tok, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((tok, 1, 1, 4), dtype=torch.float32)

        decode_meta = _make_decode_meta(tok)
        fc = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                prefill=None, decode=decode_meta,
                num_actual_tokens=tok, num_decodes=tok, num_prefills=0,
                num_decode_tokens=tok,
                slot_mapping=torch.arange(tok, dtype=torch.int64)),
            virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(True)), \
             patch.object(npu_mla_mod, "get_tp_group", return_value=self._mock_tp_group()):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        self.assertEqual(out.shape[0], sp_len)
        self.assertEqual(m.o_proj.y_transform, "ReduceScatter")
        self.assertEqual(m._forward_decode.call_count, 1)
        # Verify decode received AG'd hidden_states (tok tokens, not sp_len)
        call_hs = m._forward_decode.call_args[0][0]
        self.assertEqual(call_hs.shape[0], tok)

    # ===== npu_mla_forward: SP prefill-only (lines 889-890) =====
    def test_npu_mla_forward_sp_prefill_only(self):
        """Lines 889-890: SP prefill uses full hidden_states and cos/sin."""
        m = self._make_stub()
        sp_len = 3
        tok = 6

        m._forward_prefill = MagicMock(
            return_value=torch.randn((sp_len, 16), dtype=torch.float32))

        hs = torch.randn((sp_len, 16), dtype=torch.float32)
        cos = torch.zeros((tok, 1, 1, 4), dtype=torch.float32)
        sin = torch.zeros((tok, 1, 1, 4), dtype=torch.float32)

        prefill_meta = _make_prefill_meta(sp_len, max_query_len=2)
        fc = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                prefill=prefill_meta, decode=None,
                num_actual_tokens=sp_len, num_decodes=0, num_prefills=1,
                num_decode_tokens=0,
                slot_mapping=torch.arange(sp_len, dtype=torch.int64)),
            virtual_engine=0, no_compile_layers={m.prefix: m}, capturing=False)

        with patch.object(npu_mla_mod, "get_forward_context", return_value=fc), \
             patch.object(npu_mla_mod, "model_extra_config", self._sp_config(True)):
            out = npu_mla_mod.NPUDeepseekMLAAttention.forward(m, hs, cos, sin)

        self.assertEqual(out.shape[0], sp_len)
        call_args = m._forward_prefill.call_args[0]
        # In SP mode, prefill_hs = hidden_states (not sliced)
        self.assertTrue(torch.equal(call_args[0], hs))
        self.assertTrue(torch.equal(call_args[1], cos))
        self.assertTrue(torch.equal(call_args[2], sin))


if __name__ == "__main__":
    unittest.main()
