# npu_dsa UT 成品。由 ut.py 与 mock0/1/2 合并，mock 内嵌，可直接 pytest 运行。
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import pytest

DSA_MODULE = "omni_npu.v1.layers.attention.npu_dsa"

cfg_i32 = {"device": "cpu", "dtype": torch.int32}
cfg_i64 = {"device": "cpu", "dtype": torch.int64}
cfg_bf16 = {"device": "cpu", "dtype": torch.bfloat16}

# =========================
# 1. 无效果或简单mock
# =========================

@contextmanager
def _mock_torch_npu_stream():
    mock_npu = MagicMock()
    mock_npu.current_stream.return_value = MagicMock()
    mock_npu.Stream.return_value = MagicMock()
    mock_npu.stream.side_effect = lambda x: nullcontext()
    with patch("torch.npu", mock_npu):
        yield

@contextmanager
def _mock_misc(yarn_get_mscale_ret: float = 1.0):
    with (
        patch("vllm.logger.init_logger", return_value=MagicMock()),
        patch(f"{DSA_MODULE}.current_platform", MagicMock(device_type="cpu")),
        patch(f"{DSA_MODULE}.current_stream", MagicMock(), create=True),
        patch(f"{DSA_MODULE}.extract_layer_index", return_value=0),
        patch(f"{DSA_MODULE}.get_rope", return_value=None),
        patch(f"{DSA_MODULE}.yarn_get_mscale", return_value=yarn_get_mscale_ret),
    ):
        yield


# =========================
# 2. 功能模块 mock
# =========================

@contextmanager
def _mock_torch_npu():
    def lightning_indexer(query, key, weights, sparse_count=2048, **kw):
        assert query.dim() == 3
        assert key.shape[-1] == query.shape[-1]
        assert weights.dim() >= 2
        T, N, D = query.shape
        assert sparse_count > 0
        K = sparse_count
        indices = torch.zeros(T, 1, K, **cfg_i32)
        attn_out = torch.zeros(T, N, K, **cfg_bf16)
        return (indices, attn_out)

    def mla_prolog_v3(token_x, weight_uk, kv_cache, rope_sin, rope_cos, rmsnorm_gamma_cq, **kw):
        assert token_x.dim() == 3
        assert kv_cache.dim() == 4
        assert rope_sin.shape[-1] == rope_cos.shape[-1]
        assert token_x.shape[0] == rope_sin.shape[0]
        bs, _, _ = token_x.shape
        kv_lora_rank = kv_cache.shape[-1]
        rope_dim = rope_sin.shape[-1]
        q_lora_rank = rmsnorm_gamma_cq.shape[0]
        n_head = weight_uk.shape[0]  # W_UK_T: (num_heads, qk_nope_head_dim, kv_lora_rank)
        assert n_head > 0
        q_nope = torch.zeros(bs, n_head, kv_lora_rank, **cfg_bf16)
        q_pe = torch.zeros(bs, n_head, rope_dim, **cfg_bf16)
        q_norm = torch.zeros(bs, q_lora_rank, **cfg_bf16)
        return (q_nope, q_pe, None, q_norm, None)

    def scatter_nd_update_(x, indices, updates):
        return x

    def rotary_mul(x, cos, sin):
        return x

    def interleave_rope(x, cos, sin):
        return x

    def transpose_batchmatmul(x, weight=None, perm_x1=None, perm_x2=None, perm_y=None):
        if weight is not None:
            assert x.dim() == 3
            assert weight.dim() == 3
            x_perm = x.permute(*perm_x1) if perm_x1 else x
            weight_perm = weight.permute(*perm_x2) if perm_x2 else weight
            out = torch.bmm(x_perm, weight_perm)
            if perm_y is not None:
                out = out.permute(*perm_y)
            return out
        else:
            return x

    def sparse_flash_attention(query, key, value, query_rope, key_rope, sparse_indices, **kw):
        # only for absorbed PA
        assert query.dim() == 3
        assert key.dim() == 4
        assert value.shape == key.shape
        assert query_rope.shape[0] == query.shape[0]
        assert query_rope.shape[1] == query.shape[1]
        assert sparse_indices.dim() == 3
        assert sparse_indices.shape[0] == query.shape[0]
        T, N, D = query.shape
        attn_out = query.new_zeros(T, N, D)
        return attn_out, None

    def kv_rmsnorm_rope_cache(
        latent_kv, weight, cos, sin, slot_mapping, rope_cache, nope_cache, is_output_kv, **kw
    ):
        assert latent_kv.dim() == 4
        assert weight.dim() == 1
        assert cos.shape == sin.shape
        assert rope_cache.dim() == 4
        assert nope_cache.dim() == 4
        assert latent_kv.shape[-1] == rope_cache.shape[-1] + nope_cache.shape[-1]
        assert slot_mapping.dim() == 1
        k_pe, k_nope = None, None
        if is_output_kv:
            T = latent_kv.size(0)
            D, R = latent_kv.size(-1), cos.size(-1)
            k_pe = latent_kv.new_zeros(T, 1, 1, R)
            k_nope = latent_kv.new_zeros(T, 1, 1, D - R)
        return rope_cache, nope_cache, k_pe, k_nope

    with (
        patch.multiple(
            "torch_npu",
            npu_lightning_indexer=MagicMock(side_effect=lightning_indexer),
            npu_mla_prolog_v3=MagicMock(side_effect=mla_prolog_v3),
            npu_scatter_nd_update_=MagicMock(side_effect=scatter_nd_update_),
            npu_rotary_mul=MagicMock(side_effect=rotary_mul),
            npu_interleave_rope=MagicMock(side_effect=interleave_rope),
            npu_transpose_batchmatmul=MagicMock(side_effect=transpose_batchmatmul),
            npu_kv_rmsnorm_rope_cache=MagicMock(side_effect=kv_rmsnorm_rope_cache),
            npu_sparse_flash_attention=MagicMock(side_effect=sparse_flash_attention),
        ),
        patch(
            "torch.ops.custom",
            npu_sparse_flash_attention_enhance=MagicMock(side_effect=sparse_flash_attention),
            npu_lightning_indexer_enhance=MagicMock(side_effect=lightning_indexer),
        ),
    ):
        yield


@contextmanager
def _mock_vllm_distributed(cards: int = 4, rank: int = 0):
    class MockGroupCoordinator:
        def __init__(self, world_size: int, rank_in_group: int):
            self.world_size = world_size
            self.rank_in_group = rank_in_group
            self.device_group = None

        def all_reduce(self, x):
            return x

        def all_gather(self, x, dim=-1):
            return torch.cat([x] * self.world_size, dim=dim)

        def reduce_scatter(self, x, dim=-1):
            return torch.chunk(x, self.world_size, dim=dim)[self.rank_in_group]

    def a2a_v(output, input, output_split_sizes, input_split_sizes, **kw):
        assert output.size(0) == sum(output_split_sizes)
        assert input.size(0) == sum(input_split_sizes)

    coord = MockGroupCoordinator(world_size=cards, rank_in_group=rank)
    with (
        patch.multiple(
            "vllm.distributed.parallel_state",
            _WORLD=coord,
            _DP=MockGroupCoordinator(world_size=1, rank_in_group=0),
            _TP=coord,
        ),
        patch("torch.distributed.all_to_all_single", side_effect=a2a_v),
    ):
        yield


class _FakeAggregateConv:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, x, only_prefill=False, force_decode=False, short_prefill=False):
        return x


class _FakeSPManager:
    def __init__(self, metadata, sp_size: int = 1):
        self.metadata = metadata
        self.sp_size = max(sp_size, 1)
        self.tok = int(metadata.query_start_loc[-1].item())
        self.sp_len = -(-self.tok // self.sp_size)
        self.cp_mome_query_start_loc = metadata.query_start_loc

    def slice_tokens(self, x: torch.Tensor, cached=None):
        return x[:self.sp_len].clone()

    def ag_tokens(self, x: torch.Tensor):
        return torch.cat([x] * self.sp_size, dim=0)[:self.tok]

    def align_tokens(self, x: torch.Tensor):
        return x

    def sp_to_cp(self, x: torch.Tensor, cached=None):
        return x

    def cp_to_sp(self, x: torch.Tensor, cached=None):
        return x

    def cp_slice(self, x: torch.Tensor, cached=None):
        return self.slice_tokens(x, cached=cached)

    def cp_attn_meta(self) -> tuple:
        return (
            self.metadata.query_cumlens.to(torch.int32),
            self.metadata.seq_lens.to(torch.int32),
            None,
            self.metadata.block_table,
        )

    def page_align(self, x: torch.Tensor):
        if x.dim() == 4:
            return x
        pg = self.metadata.block_table.size(1)
        tok = x.size(0)
        aligned_tok = -(-tok // pg) * pg
        y = x.new_zeros(aligned_tok, *x.shape[1:])
        y[:tok] = x
        return y.view(-1, pg, *x.shape[1:])

    def mome_suffix_exchange(self, x: torch.Tensor):
        return x

    def broadcast_mome_req_tails_from_rank0(self, x: torch.Tensor):
        return x

    def mome_split_and_cat(self, x: torch.Tensor):
        return x


@contextmanager
def _mock_omni_cache(
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    index_head_dim: int = 128,
    num_slots: int = 16,
    pg: int = 128,
):
    fake_omni = MagicMock()
    kv0 = torch.zeros(num_slots, pg, 1, kv_lora_rank, **cfg_bf16)
    kv1 = torch.zeros(num_slots, pg, 1, qk_rope_head_dim, **cfg_bf16)
    kv2 = torch.zeros(num_slots, pg, 1, index_head_dim, **cfg_bf16)
    fake_omni.device_cache = (kv0, kv1, kv2)
    fake_omni.synchronize_d2h = MagicMock()
    fake_omni.synchronize_h2d = MagicMock()

    cache_mod = MagicMock()
    cache_mod.omni_cache = fake_omni
    omni_parent = MagicMock()
    omni_parent.cache = cache_mod

    with patch.dict(
        sys.modules,
        {"omni_cache": omni_parent, "omni_cache.cache": cache_mod},
        clear=False,
    ):
        yield


@contextmanager
def _mock_mla_attention(
    num_slots: int = 64,
    pg: int = 128,
    use_omni_cache: bool = False,
):
    class MockMLAAttention(torch.nn.Module):
        def __init__(
            self,
            num_heads: int,
            scale: float,
            qk_nope_head_dim: int,
            qk_rope_head_dim: int,
            v_head_dim: int,
            q_lora_rank: int | None,
            kv_lora_rank: int,
            kv_b_proj: torch.nn.Module,
            cache_config=None,
            quant_config=None,
            prefix: str = "",
            use_sparse: bool = True,
            indexer=None,
            **kwargs,
        ):
            super().__init__()
            impl = SimpleNamespace()
            impl.W_UK_T = torch.zeros(
                num_heads,
                qk_nope_head_dim,
                kv_lora_rank,
                **cfg_bf16,
            )
            impl.W_UV = torch.zeros(
                num_heads,
                kv_lora_rank,
                v_head_dim,
                **cfg_bf16,
            )
            self.impl = impl
            self.sink_k_pe = torch.zeros((128, qk_rope_head_dim), dtype=torch.bfloat16)
            self.sink_compressed_kv = torch.zeros((128, kv_lora_rank), dtype=torch.bfloat16)
            self.sink_populated = False

            if use_omni_cache:
                self.kv_cache = [None]
            else:
                idx_dim = getattr(indexer, "head_dim", 128) if indexer else 128
                kv0 = torch.zeros(num_slots, pg, 1, kv_lora_rank, **cfg_bf16)
                kv1 = torch.zeros(num_slots, pg, 1, qk_rope_head_dim, **cfg_bf16)
                kv2 = torch.zeros(num_slots, pg, 1, idx_dim, **cfg_bf16)
                self.kv_cache = [(kv0, kv1, kv2)]

        def populate_sink_kv(self, k_nope_cache: torch.Tensor, k_pe_cache: torch.Tensor):
            self.sink_populated = True

        def update_sink_kv(self, k_pe: torch.Tensor, compressed_kv: torch.Tensor):
            self.sink_k_pe = k_pe
            self.sink_compressed_kv = compressed_kv
            self.sink_populated = True

    with (
        patch(f"{DSA_MODULE}.MLAAttention", MockMLAAttention, create=True),
        patch(f"{DSA_MODULE}.StaticSinkMLAAttention", MockMLAAttention, create=True),
    ):
        yield


@contextmanager
def _mock_flash_comm_linear(init_comm=None): # callback

    def init_comm_0(linear):
        from vllm.distributed import get_tp_group
        linear.x_transform = lambda x: x
        linear.y_transform = lambda x: x
        linear.tp_size = get_tp_group().world_size
        if init_comm is not None:
            init_comm(linear)

    class MockReplicatedFlashCommLinear(torch.nn.Module):

        def __init__(self,
            in_features: int,
            out_features: int,
            bias: bool = False,
            quant_config=None,
            prefix: str = "",
            **kwargs,
        ):
            super().__init__()
            self.prefix = prefix
            self.in_features = in_features
            self.out_features = out_features
            init_comm_0(self)
            self.weight = torch.zeros(out_features, in_features, **cfg_bf16)

        def forward(self, x: torch.Tensor):
            assert x.dim() >= 2
            x = self.x_transform(x)
            assert x.size(-1) == self.in_features
            y = x.new_zeros(*x.shape[:-1], self.out_features)
            return self.y_transform(y), None

    class MockColumnParallelFlashCommLinear(torch.nn.Module):

        def __init__(self,
            in_features: int,
            out_features: int,
            bias: bool = False,
            quant_config=None,
            prefix: str = "",
            **kwargs,
        ):
            super().__init__()
            self.prefix = prefix
            self.in_features = in_features
            self.out_features = out_features
            init_comm_0(self)
            self.out_per_part = max(1, out_features // self.tp_size)
            self.weight = torch.zeros(self.out_per_part, in_features, **cfg_bf16)

        def forward(self, x: torch.Tensor):
            assert x.dim() >= 2
            x = self.x_transform(x)
            assert x.size(-1) == self.in_features
            y = x.new_zeros(*x.shape[:-1], self.out_per_part)
            return self.y_transform(y), None

    class MockRowParallelFlashCommLinear(torch.nn.Module):

        def __init__(self,
            in_features: int,
            out_features: int,
            bias: bool = False,
            quant_config=None,
            prefix: str = "",
        ):
            super().__init__()
            self.prefix = prefix
            self.in_features = in_features
            self.out_features = out_features
            init_comm_0(self)
            self.in_per_part = max(1, in_features // self.tp_size)
            self.weight = torch.zeros(out_features, self.in_per_part, **cfg_bf16)

        def forward(self, x: torch.Tensor):
            assert x.dim() >= 2
            x = self.x_transform(x)
            assert x.size(-1) == self.in_per_part
            y = x.new_zeros(*x.shape[:-1], self.out_features)
            return self.y_transform(y), None

    with (
        patch(f"{DSA_MODULE}.ReplicatedFlashCommLinear", MockReplicatedFlashCommLinear),
        patch(f"{DSA_MODULE}.ColumnParallelFlashCommLinear", MockColumnParallelFlashCommLinear),
        patch(f"{DSA_MODULE}.RowParallelFlashCommLinear", MockRowParallelFlashCommLinear),
    ):
        yield


@contextmanager
def _mock_layernorm_rmsnorm():
    class MockLayerNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.ones(dim, **cfg_bf16),
            )
            self.eps = eps

        def forward(self, x: torch.Tensor):
            assert x.size(-1) == self.weight.size(0)
            return x

    class MockRMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.ones(dim, **cfg_bf16),
            )
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor):
            assert x.size(-1) == self.weight.size(0)
            return x

    with (
        patch(f"{DSA_MODULE}.LayerNorm", MockLayerNorm),
        patch(f"{DSA_MODULE}.RMSNorm", MockRMSNorm),
    ):
        yield


# =========================
# 3. 配置相关 mock
# =========================

def _make_dsa_config(
    index_topk=2048,
    index_n_heads=64,
    index_head_dim=128,
    qk_rope_head_dim=64,
    rms_norm_eps=1e-6,
    rope_type="default",
    factor=2.0,
    mscale_all_dim=False,
    apply_yarn_scaling=True,
    indexer_rope_interleave=False,
    kv_lora_rank=512,
    rope_interleaved: bool = True,
):
    return SimpleNamespace(
        index_topk=index_topk,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_parameters={
            "rope_type": rope_type,
            "factor": factor,
            "mscale_all_dim": mscale_all_dim,
            "apply_yarn_scaling": apply_yarn_scaling,
        },
        rope_interleave=True,
        rope_interleaved=rope_interleaved,
        indexer_rope_interleave=indexer_rope_interleave,
        kv_lora_rank=kv_lora_rank,
        use_mome=True,
        router_sliding_window=3,
        param_sink_number=128,
        param_sink_with_value=True,
        torch_dtype=torch.bfloat16,
    )


def _make_vllm_config(
    speculative_config=None,
    decode_gear_list=None,
    cudagraph_capture_sizes=None,
):
    return SimpleNamespace(
        speculative_config=speculative_config,
        kv_transfer_config=None,
        npu_compilation_config=SimpleNamespace(decode_gear_list=decode_gear_list or [1]),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=cudagraph_capture_sizes,
            static_forward_context={},
        ),
        cache_config=SimpleNamespace(block_size=128),
    )


@contextmanager
def _mock_model_extra_config(
    seq_parallel=False,
    dsa_seq_parallel=False,
    omni_cache=False,
    mlaprolog_op=False,
    mtp_remove_redundant_kv=False,
    enable_dsa=False,
    sharded_o_proj=False,
    use_noncontiguous_kv=False,
    kv_nz=False,
):
    with patch(
        f"{DSA_MODULE}.model_extra_config",
        MagicMock(
            parall_config=MagicMock(
                ena_seq_parallel=seq_parallel,
                ena_context_parallel=dsa_seq_parallel,
                sharded_o_proj=sharded_o_proj,
            ),
            operator_opt_config=MagicMock(
                use_omni_cache=omni_cache,
                enable_mlaprolog=mlaprolog_op,
                mtp_remove_redundant_kv=mtp_remove_redundant_kv,
                enable_dsa=enable_dsa,
                use_noncontiguous_kv=use_noncontiguous_kv,
                kv_nz=kv_nz,
                merge_q_kv_conv=False,
            ),
        ),
    ):
        yield


@contextmanager
def _mock_forward_context(seq_lens: list, prefill: bool = True, pd_mixed: bool = False):
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(),
        virtual_engine=0,
        capturing=False,
        no_compile_layers={},
    )

    class _StageMetadata:
        def __init__(self, q_lens: list, kv_lens: list, pg: int = 128):
            cu_q_lens = torch.cumsum(torch.tensor(q_lens, **cfg_i32), dim=0)
            self.query_cumlens = cu_q_lens
            self.query_start_loc = torch.tensor([0] + cu_q_lens.tolist(), **cfg_i32)
            self.seq_lens = torch.tensor(kv_lens, **cfg_i32)
            self.block_table = torch.zeros(sum(q_lens), pg, **cfg_i32)
            self.prefix_meta = None

    if pd_mixed:
        ctx.attn_metadata.prefill = _StageMetadata(seq_lens, seq_lens)
        ctx.attn_metadata.decode = _StageMetadata([1] * len(seq_lens), seq_lens)
        ctx.attn_metadata.slot_mapping = torch.arange(len(seq_lens) + sum(seq_lens), **cfg_i64)
        ctx.attn_metadata.prefill.slot_mapping = ctx.attn_metadata.slot_mapping[len(seq_lens):]
        ctx.attn_metadata.decode.slot_mapping = ctx.attn_metadata.slot_mapping[:len(seq_lens)]
        ctx.attn_metadata.num_decodes = len(seq_lens)
        ctx.attn_metadata.num_prefills = len(seq_lens)
        ctx.attn_metadata.num_actual_tokens = len(seq_lens) + sum(seq_lens)
        ctx.attn_metadata.num_decode_tokens = len(seq_lens)
    elif prefill:
        ctx.attn_metadata.prefill = _StageMetadata(seq_lens, seq_lens)
        ctx.attn_metadata.decode = None
        ctx.attn_metadata.slot_mapping = torch.arange(sum(seq_lens), **cfg_i64)
        ctx.attn_metadata.prefill.slot_mapping = ctx.attn_metadata.slot_mapping
        ctx.attn_metadata.num_decodes = 0
        ctx.attn_metadata.num_prefills = len(seq_lens)
        ctx.attn_metadata.num_actual_tokens = sum(seq_lens)
        ctx.attn_metadata.num_decode_tokens = 0

        from omni_npu.v1.layers.attention.npu_dsa import get_tp_group, model_extra_config
        if model_extra_config.parall_config.ena_seq_parallel:
            metadata = ctx.attn_metadata.prefill
            metadata.sp_manager = _FakeSPManager(
                metadata=metadata,
                sp_size=get_tp_group().world_size,
            )
            metadata.cache_fn = lambda ki, cache: None
    else:
        ctx.attn_metadata.decode = _StageMetadata([1] * len(seq_lens), seq_lens)
        ctx.attn_metadata.prefill = None
        ctx.attn_metadata.slot_mapping = torch.arange(len(seq_lens), **cfg_i64)
        ctx.attn_metadata.decode.slot_mapping = ctx.attn_metadata.slot_mapping
        ctx.attn_metadata.num_decodes = 2
        ctx.attn_metadata.num_prefills = 0
        ctx.attn_metadata.num_actual_tokens = 2
        ctx.attn_metadata.num_decode_tokens = 2

    # npu_dsa_forward slices top-level slot_mapping_2d (see NPUDSAMetadataBuilder.build)
    sm = ctx.attn_metadata.slot_mapping
    _kv_block_size = 128  # match _make_vllm_config cache_config.block_size
    ctx.attn_metadata.slot_mapping_2d = torch.stack(
        [sm // _kv_block_size, sm % _kv_block_size], dim=-1
    )
    # Indexer.forward (use_noncontiguous_kv) reads stage metadata .slot_mapping_2d
    if pd_mixed:
        n = len(seq_lens)
        ctx.attn_metadata.prefill.slot_mapping_2d = ctx.attn_metadata.slot_mapping_2d[n:]
        ctx.attn_metadata.decode.slot_mapping_2d = ctx.attn_metadata.slot_mapping_2d[:n]
    elif prefill and ctx.attn_metadata.prefill is not None:
        ctx.attn_metadata.prefill.slot_mapping_2d = ctx.attn_metadata.slot_mapping_2d
    elif not prefill and ctx.attn_metadata.decode is not None:
        ctx.attn_metadata.decode.slot_mapping_2d = ctx.attn_metadata.slot_mapping_2d

    with patch(f"{DSA_MODULE}.get_forward_context", return_value=ctx):
        yield


# =========================
# patch_and_gen_configs
# =========================

@contextmanager
def _patch_and_gen_configs(
    prefill: bool = True,
    ena_seq_parallel: bool = False,
    ena_context_parallel: bool = False,
    use_omni_cache: bool = False,
    enable_mlaprolog: bool = False,
    init_flash_comm = None,
    seq_lens: list = [32, 47],
    hidden_size: int = 2048,
    q_lora_rank: int = 1536,
    index_topk: int = 2048,
    index_n_heads: int = 64,
    index_head_dim: int = 128,
    qk_rope_head_dim: int = 64,
    rms_norm_eps: float = 1e-6,
    num_heads: int = 32,
    qk_nope_head_dim: int = 64,
    v_head_dim: int = 128,
    kv_lora_rank: int = 512,
    tp_size: int = 4,
    tp_rank: int = 0,
    pg: int = 128,
    rope_type: str = "default",
    indexer_rope_interleave: bool = False,
    factor: float = 2.0,
    mscale_all_dim: bool = False,
    apply_yarn_scaling: bool = True,
    pd_mixed: bool = False,
    use_noncontiguous_kv: bool = False,
    rope_interleaved: bool = True,
):
    env = SimpleNamespace(
        seq_lens=seq_lens,
        tp_size=tp_size,
        cfg_bf16=dict(**cfg_bf16),
        hidden_size=hidden_size,
        num_heads=num_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        pg=pg,
        param_sink_number=128,
    )
    cfg = _make_dsa_config(
        index_topk=index_topk,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_type=rope_type,
        factor=factor,
        mscale_all_dim=mscale_all_dim,
        apply_yarn_scaling=apply_yarn_scaling,
        indexer_rope_interleave=indexer_rope_interleave,
        kv_lora_rank=kv_lora_rank,
        rope_interleaved=rope_interleaved,
    )
    vllm_cfg = _make_vllm_config(
        speculative_config=None,
        decode_gear_list=[1],
    )
    mock_omni = _mock_omni_cache(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        index_head_dim=index_head_dim,
        num_slots=16, pg=pg,
    ) if use_omni_cache else nullcontext()

    # patch讲究顺序
    with (
        # 基础模块
        _mock_torch_npu_stream(),
        _mock_torch_npu(),
        _mock_misc(),
        # 配置项
        _mock_vllm_distributed(cards=tp_size, rank=tp_rank),
        _mock_model_extra_config(
            seq_parallel=ena_seq_parallel,
            dsa_seq_parallel=ena_context_parallel,
            omni_cache=use_omni_cache,
            mlaprolog_op=enable_mlaprolog,
            enable_dsa=True,
            use_noncontiguous_kv=use_noncontiguous_kv,
        ),
        patch(f"{DSA_MODULE}.get_current_vllm_config", return_value=vllm_cfg, create=True),
        # 功能模块
        _mock_flash_comm_linear(init_comm=init_flash_comm),
        _mock_layernorm_rmsnorm(),
        _mock_mla_attention(num_slots=64, pg=pg, use_omni_cache=use_omni_cache),
        mock_omni,
        # 运行时
        _mock_forward_context(seq_lens=seq_lens, prefill=prefill, pd_mixed=pd_mixed),
    ):
        yield cfg, vllm_cfg, env


# =========================
# Indexer 用例
# =========================

class TestIndexer:

    def test_case_1(self):
        with _patch_and_gen_configs(
            prefill=True,
            ena_seq_parallel=False,
            use_omni_cache=False,
            indexer_rope_interleave=False,
            rope_type="default",
        ) as (cfg, vllm_cfg, env):
            from omni_npu.v1.layers.attention.npu_dsa import Indexer, get_forward_context

            idx = Indexer(
                vllm_config=vllm_cfg,
                config=cfg,
                hidden_size=env.hidden_size,
                q_lora_rank=env.q_lora_rank,
                quant_config=None,
                cache_config=vllm_cfg.cache_config,
                sink_len=128,
            )
            D, R = env.hidden_size, env.qk_rope_head_dim
            QR, KI = env.q_lora_rank, cfg.index_head_dim

            attn_metadata = get_forward_context().attn_metadata
            meta = attn_metadata.prefill or attn_metadata.decode
            T = meta.query_cumlens.flatten()[-1].item()
            K = cfg.index_topk
            tok_idx, ki = idx.forward(
                x=torch.zeros(T, D, **env.cfg_bf16),
                qr=torch.zeros(T, QR, **env.cfg_bf16),
                cos=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                sin=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                attn_metadata=meta,
                ki_cache=torch.zeros(16, env.pg, 1, KI, **env.cfg_bf16),
            )
            assert tok_idx.shape == (T, 1, K)
            assert ki.shape == (T, 1, KI)

    def test_case_2(self):
        with _patch_and_gen_configs(
            prefill=True,
            ena_seq_parallel=False,
            use_omni_cache=False,
            indexer_rope_interleave=True,
            rope_type="deepseek_yarn",
        ) as (cfg, vllm_cfg, env):
            from omni_npu.v1.layers.attention.npu_dsa import Indexer, get_forward_context

            idx = Indexer(
                vllm_config=vllm_cfg,
                config=cfg,
                hidden_size=env.hidden_size,
                q_lora_rank=env.q_lora_rank,
                quant_config=None,
                cache_config=vllm_cfg.cache_config,
            )
            D, R = env.hidden_size, env.qk_rope_head_dim
            QR, KI = env.q_lora_rank, cfg.index_head_dim

            attn_metadata = get_forward_context().attn_metadata
            meta = attn_metadata.prefill or attn_metadata.decode
            T = meta.query_cumlens.flatten()[-1].item()
            K = cfg.index_topk
            tok_idx, ki = idx.forward(
                x=torch.zeros(T, D, **env.cfg_bf16),
                qr=torch.zeros(T, QR, **env.cfg_bf16),
                cos=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                sin=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                attn_metadata=meta,
                ki_cache=torch.zeros(16, env.pg, 1, KI, **env.cfg_bf16),
            )
            assert tok_idx.shape == (T, 1, K)
            assert ki.shape == (T, 1, KI)

    def test_indexer_forward_noncontiguous_kv_uses_2d_slots_and_enhance(self):
        """Covers Indexer _update_cache / _apply_lightning_indexer when use_noncontiguous_kv is True."""
        with _patch_and_gen_configs(
            prefill=True,
            use_noncontiguous_kv=True,
        ) as (cfg, vllm_cfg, env):
            from omni_npu.v1.layers.attention.npu_dsa import Indexer, get_forward_context

            idx = Indexer(
                vllm_config=vllm_cfg,
                config=cfg,
                hidden_size=env.hidden_size,
                q_lora_rank=env.q_lora_rank,
                quant_config=None,
                cache_config=vllm_cfg.cache_config,
                sink_len=128,
            )
            D, R = env.hidden_size, env.qk_rope_head_dim
            QR, KI = env.q_lora_rank, cfg.index_head_dim
            attn_metadata = get_forward_context().attn_metadata
            meta = attn_metadata.prefill or attn_metadata.decode
            T = meta.query_cumlens.flatten()[-1].item()
            K = cfg.index_topk
            tok_idx, ki = idx.forward(
                x=torch.zeros(T, D, **env.cfg_bf16),
                qr=torch.zeros(T, QR, **env.cfg_bf16),
                cos=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                sin=torch.zeros(T, 1, 1, R, **env.cfg_bf16),
                attn_metadata=meta,
                ki_cache=torch.zeros(16, env.pg, 1, KI, **env.cfg_bf16),
            )
            assert tok_idx.shape == (T, 1, K)
            assert ki.shape == (T, 1, KI)

# =========================
# NPUDeepseekSparseAttention 用例
# =========================

class TestNPUDeepseekSparseAttention:

    def _test_with_cfg(self,
        prefill: bool = True,
        pd_mixed: bool = False,
        ena_seq_parallel: bool = False,
        ena_context_parallel: bool = False,
        use_omni_cache: bool = False,
        enable_mlaprolog: bool = False,
        qk_nope_head_dim: int = 64,
        rope_type: str = "deepseek_yarn",
        use_noncontiguous_kv: bool = False,
        rope_interleaved: bool = True,
    ):
        def init_flash_comm(linear):
            def reduce_scatter(x):
                T, tp = x.size(0), linear.tp_size
                return x.new_zeros(-(-T // tp), *x.shape[1:])

            if ena_seq_parallel:
                if ena_context_parallel:
                    if "q_b_proj" in linear.prefix:
                        linear.tp_size = 1
                    if "kv_b_proj" in linear.prefix:
                        linear.tp_size = 1
                if "o_proj" in linear.prefix:
                    linear.y_transform = reduce_scatter

        with _patch_and_gen_configs(
            prefill=prefill,
            ena_seq_parallel=ena_seq_parallel,
            ena_context_parallel=ena_context_parallel,
            use_omni_cache=use_omni_cache,
            enable_mlaprolog=enable_mlaprolog,
            qk_nope_head_dim=qk_nope_head_dim,
            rope_type=rope_type,
            init_flash_comm=init_flash_comm,
            pd_mixed=pd_mixed,
            use_noncontiguous_kv=use_noncontiguous_kv,
            rope_interleaved=rope_interleaved,
        ) as (cfg, vllm_cfg, env):
            from omni_npu.v1.layers.attention.npu_dsa import (
                NPUDeepseekSparseAttention,
                get_forward_context,
            )
            import omni_npu.v1.layers.attention.npu_dsa as npu_dsa_mod
            if not hasattr(NPUDeepseekSparseAttention, "weight_loader"):
                NPUDeepseekSparseAttention.weight_loader = (
                    NPUDeepseekSparseAttention.sink_kv_weight_loader
                    if hasattr(NPUDeepseekSparseAttention, "sink_kv_weight_loader")
                    else (lambda self, param, loaded_weight: None)
                )
            if hasattr(npu_dsa_mod, "npu_dsa_forward"):
                torch.ops.vllm.npu_dsa_forward = npu_dsa_mod.npu_dsa_forward
            npu_dsa_mod.AggregateConv = _FakeAggregateConv

            m = NPUDeepseekSparseAttention(
                vllm_config=vllm_cfg,
                config=cfg,
                hidden_size=env.hidden_size,
                num_heads=env.num_heads,
                qk_nope_head_dim=env.qk_nope_head_dim,
                qk_rope_head_dim=env.qk_rope_head_dim,
                v_head_dim=env.v_head_dim,
                q_lora_rank=env.q_lora_rank,
                kv_lora_rank=env.kv_lora_rank,
                cache_config=vllm_cfg.cache_config,
                quant_config=None,
            )
            if ena_context_parallel and hasattr(m.attn, "impl"):
                m.attn.impl.W_UK_T = torch.zeros(
                    m.num_heads,
                    env.qk_nope_head_dim,
                    env.kv_lora_rank,
                    **env.cfg_bf16,
                )
                m.attn.impl.W_UV = torch.zeros(
                    m.num_heads,
                    env.kv_lora_rank,
                    env.v_head_dim,
                    **env.cfg_bf16,
                )
            if not hasattr(m, "conv"):
                m.conv = None
            D, R = env.hidden_size, env.qk_rope_head_dim
            forward_ctx = get_forward_context()
            forward_ctx.no_compile_layers = {m.prefix: m}
            attn_metadata = forward_ctx.attn_metadata
            meta = attn_metadata.prefill or attn_metadata.decode
            T = meta.query_start_loc.flatten()[-1].item()
            T0 = T # for cos, sin
            if ena_seq_parallel:
                T = -(-T // env.tp_size) # ceil_div
            out = m.forward(
                x=torch.zeros(T, D, **env.cfg_bf16),
                cos=torch.zeros(T0, 1, 1, R, **env.cfg_bf16),
                sin=torch.zeros(T0, 1, 1, R, **env.cfg_bf16),
            )
            assert out.shape == (T, D)

    def test_prefill(self):
        self._test_with_cfg(
            prefill=True,
        )

    def test_prefill_sp(self):
        self._test_with_cfg(
            prefill=True,
            qk_nope_head_dim=128,
            ena_seq_parallel=True,
        )

    def test_prefill_cp(self):
        self._test_with_cfg(
            ena_seq_parallel=True,
            ena_context_parallel=True,
        )

    def test_decode(self):
        self._test_with_cfg(
            prefill=False,
        )

    def test_decode_op_mlaprolog(self):
        self._test_with_cfg(
            prefill=False,
            enable_mlaprolog=True,
            rope_type="default"
        )

    def test_prefill_decode_mixed(self):
        self._test_with_cfg(
            pd_mixed=True,
        )

    def test_decode_npu_rotary_mul_when_not_interleaved(self):
        """Exercises _q_absorb npu_rotary_mul branch (not npu_interleave_rope)."""
        self._test_with_cfg(
            prefill=False,
            rope_type="default",
            rope_interleaved=False,
        )
