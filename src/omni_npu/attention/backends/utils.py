# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
import numpy as np
from functools import wraps
from importlib.metadata import entry_points

from vllm.utils.math_utils import cdiv
from vllm.distributed import GroupCoordinator
from vllm.logger import init_logger

logger = init_logger(__name__)
NPU_ATTENTION_BACKEND = {}


def register_attention_backend(backend: str):

    def decorator(cls: type) -> type:
        attn_module = f"{cls.__module__}.{cls.__qualname__}"
        logger.debug("Register attention %s with module %s", backend,
                     attn_module)
        NPU_ATTENTION_BACKEND[backend] = attn_module
        return cls

    return decorator

def get_attention_backend(name: str) -> str | None:
    """Get a registered attention backend path string by name."""
    return NPU_ATTENTION_BACKEND.get(name)

def load_plugin_backends():
    """
    Load attention backend plugins from entry points.

    This should be called during module initialization.
    Plugins can override the base backends by registering with the same name.
    """
    eps = entry_points(group="omni.attention_backends")
    for ep in eps:
        try:
            backend_cls = ep.load()
            name = backend_cls.get_name()
            attn_module = f"{backend_cls.__module__}.{backend_cls.__qualname__}"
            logger.debug("Register attention plugin %s with module %s", name,
                         attn_module)
            logger.info("Loaded attention backend plugin: %s from %s", name, ep.name)
        except Exception as e:
            logger.warning("Failed to load backend plugin %s: %s", ep.name, e)

def get_available_backends() -> list[str]:
    """List all registered backend names."""
    return list(NPU_ATTENTION_BACKEND.keys())


def lazy_init(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, "_registered_lazy_init"):
            self._registered_lazy_init = {}
        def initializer():
            func(self, *args, **kwargs)
        self._registered_lazy_init[func.__name__] = initializer
    return wrapper

def depends_on(init_method):
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if hasattr(self, "_registered_lazy_init"):
                initializer = self._registered_lazy_init.pop(
                    init_method.__name__, lambda: None)
                initializer()
            return func(self, *args, **kwargs)
        return wrapper
    return decorator

def support_cache(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        name: str = kwargs.pop("cached", None)
        if name:
            cache_name = f"{func.__name__}.{name}"
            if not hasattr(self, "_cached_list"):
                self._cached_list = {}
            if cache_name in self._cached_list: # no checking input
                return self._cached_list[cache_name]
        y = func(self, *args, **kwargs)
        if name:
            self._cached_list[cache_name] = y
        return y
    return wrapper


class SPManager:
    """
    This module handles sequence parallelism (SP).

    SP here refers to standard SP splitting, i.e., splitting tokens with ceil division
    based on sp_size.

    CP refers to zigzag-form SP splitting, aimed at adjusting query distribution to
    balance attention computation across ranks.
    """

    def __init__(self, sp_group: GroupCoordinator):
        self.sp_group = sp_group
        self.sp_size = sp_group.world_size
        self.sp_rank = sp_group.rank_in_group
        self.sp_comm = sp_group.device_group
        assert self.sp_size > 0

    @staticmethod
    def init_sp(sp_group: GroupCoordinator, tok: int):
        sp_manager = SPManager(sp_group)
        sp_manager._scheme_sp_ctrl(tok)
        return sp_manager

    @staticmethod
    def init_cp(
        sp_group: GroupCoordinator,
        cumlens: torch.Tensor,         # [B + 1]
        cumlens_np: np.ndarray = None, # [B + 1]
        page_size: int = 128,
        table_size: int = 128,
    ):
        if cumlens_np is None:
            cumlens_np = np.array(cumlens.tolist(), dtype=np.int32)
        assert cumlens.dim() == 1 and cumlens_np.ndim == 1
        assert cumlens_np.size == cumlens.size(0)
        assert cumlens.size(0) > 1 # at least 2 elements in a valid batch, [B + 1]

        sp_manager = SPManager(sp_group)
        sp_manager._scheme_sp_ctrl(cumlens_np[-1])
        sp_manager._scheme_cp_attn(cumlens, page_size, table_size)
        sp_manager._scheme_cp_slice(cumlens_np)
        sp_manager._scheme_cp_reorg(cumlens_np)
        return sp_manager


    @lazy_init
    def _scheme_sp_ctrl(self, tok: int):
        self.tok = int(tok)
        self.sp_len = cdiv(self.tok, self.sp_size)
        self.sp_align = self.sp_len * self.sp_size
        a = min(self.tok, self.sp_rank * self.sp_len)
        b = min(self.tok, a + self.sp_len)
        self.slice_domain = (a, b)

    @depends_on(_scheme_sp_ctrl)
    def align_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) == self.tok
        if self.tok == self.sp_align:
            return x
        y = x.new_zeros(self.sp_align, *x.shape[1:])
        y[:self.tok] = x
        return y

    @depends_on(_scheme_sp_ctrl)
    @support_cache
    def slice_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) >= self.tok
        a, b = self.slice_domain
        if b == a + self.sp_len:
            return x[a:b]
        y = x.new_zeros(self.sp_len, *x.shape[1:])
        if b > a:
            y[:b - a] = x[a:b]
        return y

    @depends_on(_scheme_sp_ctrl)
    def ag_tokens(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(0) == self.sp_len
        return self.sp_group.all_gather(x, dim=0)[:self.tok]


    @lazy_init
    def _scheme_cp_reorg(self, cumlens: np.ndarray): # [B + 1]
        frag_num = self.sp_size * 2
        frag_lens = cdiv(np.diff(cumlens), frag_num)

        ends = cumlens[1:].repeat(2)
        frags = frag_lens.repeat(2)
        frags_base = frags.cumsum() - frags
        sp_len = int(cdiv(cumlens[-1], self.sp_size))
        cp_len = int(frags.sum())

        class slicer:
            def __init__(self, src, dst, cp, raw):
                self.src, self.dst = int(src), int(dst)
                self.cp, self.raw = int(cp), int(raw)
                self.len = 0
            def slice_src(self, x: torch.Tensor):
                return x[self.src : self.src + self.raw]
            def slice_dst(self, x: torch.Tensor):
                return x[self.dst : self.dst + self.raw]

        def _recv(cp: int, sends: list):
            prev = slicer(0, 0, cp, 0)
            sends[0].append(prev)
            left = np.stack([
                cumlens[:-1] + cp * frag_lens,
                cumlens[:-1] + (frag_num - 1 - cp) * frag_lens,
            ]).transpose().flatten()
            right = np.clip(left + frags, a_max=ends, a_min=None)
            for p, a, b in zip(frags_base, left, right):
                while(a < b):
                    inc = sp_len - a % sp_len
                    sect = slicer(a % sp_len, p, cp, raw=min(inc, b - a))
                    sends[a // sp_len].append(sect)
                    prev.len = sect.dst - prev.dst
                    prev = sect; a += inc; p += inc
            prev.len = cp_len - prev.dst

        parallel = range(self.sp_size)
        sends = [[] for sp in parallel] # [sp, *]
        for cp in parallel: _recv(cp, sends)
        sends[0] = [it for it in sends[0] if it.len > 0]

        a2a_map = [] # [sp, cp]
        for sp_sects in sends:
            send_split = [0 for cp in parallel]
            dst = 0
            for sect in sp_sects:
                sect.dst = dst # post-a2a -> pre-a2a
                dst += sect.len
                send_split[sect.cp] += sect.len
            a2a_map.append(send_split)

        sends = sends[self.sp_rank]
        sp_split = a2a_map[self.sp_rank]
        cp_split = [it[self.sp_rank] for it in a2a_map]

        self.cp_reorg_metadata = (sends, sp_split, cp_split, sp_len, cp_len)

    @depends_on(_scheme_cp_reorg)
    @support_cache
    def sp_to_cp(self, sp: torch.Tensor) -> torch.Tensor:
        sends, sp_split, cp_split, sp_len, cp_len = self.cp_reorg_metadata
        assert sp.size(0) == sp_len
        tmp = sp.new_zeros(sum(sp_split), *sp.shape[1:])
        for it in sends:
            it.slice_dst(tmp).copy_(it.slice_src(sp))
        cp = sp.new_empty(cp_len, *sp.shape[1:])
        # split could be all 0, for send-only or recv-only case
        torch.distributed.all_to_all_single(
            cp, tmp, cp_split, sp_split,
            group=self.sp_comm)
        return cp # output zigzag

    @depends_on(_scheme_cp_reorg)
    @support_cache
    def cp_to_sp(self, cp: torch.Tensor) -> torch.Tensor:
        sends, sp_split, cp_split, sp_len, cp_len = self.cp_reorg_metadata
        assert cp.size(0) == cp_len
        tmp = cp.new_empty(sum(sp_split), *cp.shape[1:])
        # split could be all 0, for send-only or recv-only case
        torch.distributed.all_to_all_single(
            tmp, cp, sp_split, cp_split,
            group=self.sp_comm)
        sp = cp.new_zeros(sp_len, *cp.shape[1:])
        for it in sends:
            it.slice_src(sp).copy_(it.slice_dst(tmp))
        return sp


    @lazy_init
    def _scheme_cp_slice(self, cumlens: np.ndarray):
        frag_num = self.sp_size * 2
        frag_lens = cdiv(np.diff(cumlens), frag_num)

        ends = cumlens[1:].repeat(2)
        frags = frag_lens.repeat(2)
        frags_base = frags.cumsum() - frags

        left = np.stack([
            cumlens[:-1] + self.sp_rank * frag_lens,
            cumlens[:-1] + (frag_num - 1 - self.sp_rank) * frag_lens,
        ]).transpose().flatten()
        right = np.clip(left + frags, a_max=ends, a_min=None)

        sects = [(dst, src, end - src) for dst, src, end
            in zip(frags_base, left, right) if src < end]
        cp_len, tok = int(frags.sum()), int(cumlens[-1])
        self.cp_slice_metadata = (sects, cp_len, tok)

    @depends_on(_scheme_cp_slice)
    @support_cache
    def cp_slice(self, x: torch.Tensor) -> torch.Tensor:
        sects, cp_len, tok = self.cp_slice_metadata
        assert x.size(0) >= tok
        y = x.new_zeros(cp_len, *x.shape[1:])
        for dst, src, n in sects:
            y[dst : dst + n] = x[src : src + n]
        return y


    @lazy_init
    def _scheme_cp_attn(self, cumlens: torch.Tensor, pg: int, tab: int):
        frag_num = self.sp_size * 2
        cumlens = cumlens.to(torch.int32)    # [B + 1]
        seq_lens = cumlens.diff()            # [B]
        frag_lens = cdiv(seq_lens, frag_num) # [B]
        seq_blks = cdiv(seq_lens, pg)   # [B]

        kv_lens_1 = frag_lens * (self.sp_rank + 1)                # [B]
        kv_lens_2 = frag_lens * (frag_num - self.sp_rank)         # [B]
        frag_cumlens = frag_lens.cumsum(dim=0, dtype=torch.int32) # [B]
        self.cp_attn_metadata_half = (frag_cumlens, frag_cumlens, kv_lens_1, kv_lens_2)

        q_lens = frag_lens.repeat_interleave(2, dim=0)      # [2B]
        q_cumlens = q_lens.cumsum(dim=0, dtype=torch.int32) # [2B]
        kv_lens = torch.stack([kv_lens_1, kv_lens_2])       # [2, B]
        kv_lens = kv_lens.transpose(0, 1).flatten()         # [2B]

        blk_base = seq_blks.cumsum(dim=0, dtype=torch.int32) - seq_blks
        table0 = torch.arange(tab, dtype=torch.int32, device=cumlens.device)
        blk_table = (table0.view(1, -1) + blk_base.repeat_interleave(2, dim=0).view(-1, 1))
        self.cp_attn_metadata = (q_cumlens, kv_lens, blk_table)

        tok = int(cumlens[-1])
        seq_lens = seq_lens.tolist()
        align_lens = (seq_blks * pg).tolist()
        self.blk_align_metadata = (seq_lens, align_lens, pg, tok)

    @depends_on(_scheme_cp_attn)
    def cp_attn_meta(self) -> tuple: # FA once:
        return self.cp_attn_metadata # q_cumlens, kv_lens, blk_table

    @depends_on(_scheme_cp_attn)
    def cp_attn_meta_2(self) -> tuple:
        # return q_cumlens_1, q_cumlens_2, kv_lens_1, kv_lens_2
        return self.cp_attn_metadata_half

    @depends_on(_scheme_cp_attn)
    def page_align(self, x: torch.Tensor) -> torch.Tensor:
        seq_lens, align_lens, pg, tok = self.blk_align_metadata
        assert x.size(0) == tok
        y = x.new_empty(sum(align_lens), *x.shape[1:])
        torch.split_with_sizes_copy(x, seq_lens,
            out=[it[:n] for it, n in
                zip(y.split(align_lens), seq_lens)])
        return y.view(-1, pg, 1, x.size(-1))


class DummySPManager:

    def __init__(self, sp_group: GroupCoordinator):
        self.sp_size = sp_group.world_size
        # in dummy_run, we assert token_num divisible by sp_size

    def sp_to_cp(self, x: torch.Tensor, cached=None):
        return x
    def cp_to_sp(self, x: torch.Tensor, cached=None):
        return x
    def align_tokens(self, x: torch.Tensor):
        return x
    def page_align(self, x: torch.Tensor):
        return x

    def slice_tokens(self, x: torch.Tensor, cached=None):
        return x[: x.size(0) // self.sp_size].clone()
    def cp_slice(self, x: torch.Tensor, cached=None):
        return x[: x.size(0) // self.sp_size].clone()
    def ag_tokens(self, x: torch.Tensor):
        return torch.cat([x] * self.sp_size)
    def cp_attn_meta(self) -> tuple:
        return None, None, None


def paged_scatter(
    slot_mapping: torch.Tensor,  # [T]
    cumlens: np.ndarray,         # [B + 1]
    computed: np.ndarray = None, # [B]
    pg: int = 128,
):
    if type(cumlens) is torch.Tensor:
        cumlens = np.array(cumlens.tolist(), dtype=np.int32)
    assert cumlens.ndim == 1 and cumlens.size > 1
    assert slot_mapping.dim() == 1
    assert slot_mapping.size(0) == cumlens[-1]

    seq_lens = np.diff(cumlens, axis=0)

    if computed is not None:
        assert computed.ndim == 1
        assert seq_lens.size() == computed.size()
        pre_lens = computed % pg
    else:
        pre_lens = seq_lens * 0

    pre_odds = (pg - pre_lens) % pg
    pre_odds = np.clip(pre_odds, a_min=0, a_max=seq_lens)
    full_base = cumlens[:-1] + pre_odds
    full_lens = (seq_lens - pre_odds) // pg * pg
    full_ends = full_base + full_lens
    odd_base = np.concatenate(([0], full_ends))
    odd_lens = np.concatenate((full_base, [cumlens[-1]])) - odd_base

    def extraction(base: np.ndarray, lens: np.ndarray):
        return [(int(src), int(src + num)) for src, num
            in zip(base, lens) if num > 0]

    def extract(x: torch.Tensor, frags: list):
        if len(frags) == 0:
            return x.new_empty(0)
        return torch.cat([x[a:b] for a, b in frags])

    ori_len = int(cumlens[-1])
    odd_frags = extraction(odd_base, odd_lens)
    full_frags = extraction(full_base, full_lens)

    odds_slots = extract(slot_mapping, odd_frags)
    full_slots = extract(slot_mapping, full_frags)
    page_idx = full_slots[::pg].contiguous() // pg

    def full_pages(x: torch.Tensor): # [T, ...]
        assert x.dim() >= 2 and x.size(0) == ori_len
        x = extract(x, full_frags).view(-1, pg, *x.shape[1:])
        return x, page_idx # [*, pg, ...], [*]

    def odd_tokens(x: torch.Tensor): # [T, ...]
        assert x.dim() >= 2 and x.size(0) == ori_len
        return extract(x, odd_frags), odds_slots # [T, ...], [T]

    return full_pages, odd_tokens


def paged_cache(
    slot_mapping: torch.Tensor,  # [T]
    cumlens: np.ndarray,         # [B + 1]
    computed: np.ndarray = None, # [B]
    pg: int = 128,
):
    full_pages, odd_tokens = paged_scatter(
        slot_mapping, cumlens, computed, pg)

    def cache_fn(x: torch.Tensor, cache: torch.Tensor):
        assert x.dim() == 2 and cache.dim() >= 3
        assert cache.size(-1) == x.size(-1)
        D = x.size(-1)
        odd_x, odd_slots = odd_tokens(x) # [T, D],     [D]
        full_x, page_idx = full_pages(x) # [*, pg, D], [D]
        cache.view(-1, D)[odd_slots] = odd_x
        cache.view(-1, pg * D)[page_idx] = full_x.view(-1, pg * D)

    return cache_fn
