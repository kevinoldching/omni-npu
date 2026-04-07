# AICPU Tiling + SWA/DSA 图模式适配

## 概述

本分支 (`feature/mla-tensor-metadata`) 基于 `omninpu_pg2_perf`，适配新版算子包的以下变更：

1. **新增** `_npu_fused_infer_attention_sink_metadata`：设备侧 AICPU tiling 预计算
2. **移除** `_npu_fused_infer_attention_sink_get_max_workspace`：不再需要 host 侧 workspace
3. **移除** `npu_fused_infer_attention_sink.out()`：新算子包无 `.out()` 重载

核心挑战：新算子包移除了 `.out()` 重载，导致原有的 `graph_task_group_begin/end` 机制不可用。同时 metadata 算子和 DSA 算子 (`npu_ai_infra_sparse_flash_attention_pioneer`) **只接受 tensor 类型的 seq_lens**，不能用 `cpu_update_input`（仅更新 host 侧 list 数据）。

最终方案：**Persistent Tensor** —— 在 graph capture 之前分配 tensor，capture 时传给算子（录入内存地址），replay 前通过 `.copy_()` 原地更新内容，算子从同一地址读到新值。

---

## 修改文件

### 1. `src/omni_npu/attention/backends/mla.py`

**MLA MetadataBuilder 源头 Tensor 化**

| 改动 | 说明 |
|------|------|
| `NPUMLAPrefillMetadata.query_cumlens/seq_lens` | `list[int]` → `torch.Tensor` |
| `NPUMLADecodeMetadata` | 新增 `_num_tokens: int`、`_query_cumlens_list`、`_seq_lens_list` |
| `_build_decode_metadata()` | `seq_lens` / `query_cumlens` 保留为 device tensor（int64），同时保存 list 副本供 workspace 分配使用 |
| `build()` | `query_cumlens[-1]` → `_num_tokens`（避免 D2H sync）；`seq_lens` sink 补零用 `torch.where` 替代 list comprehension |
| Prefill metadata | `query_cumlens` / `seq_lens` 同样改为 tensor |
| Sink capture path | 新增 `meta_data_args` 构造 + `_npu_fused_infer_attention_sink_metadata` 调用 |
| Non-sink capture path | 传 `_query_cumlens_list` / `_seq_lens_list` 给 workspace 分配（list 类型） |

### 2. `src/omni_npu/compilation/utils.py`

**capture 函数适配新算子包**

| 改动 | 说明 |
|------|------|
| `capture_multi_fia_graph_size` | 新增 `workspace_const_args` 参数 |
| `capture_multi_fia_v2_graph_size` | 同上 |
| `capture_multi_fia_sink_graph_size` | 新增 `workspace_const_args` + `meta_data_const_args` 参数 |
| 新算子包路径 (`meta_data_const_args is not None`) | 使用 persistent tensor 替换 seq_lens → 调用 `_npu_fused_infer_attention_sink_metadata` → 调用 `npu_fused_infer_attention_sink`（非 `.out()`） → `attn_output.copy_()` |
| 旧算子包路径 (`else`) | 保留 event + task group + workspace + `.out()` 原有逻辑 |

### 3. `src/omni_npu/compilation/acl_graph.py`

**图模式核心：persistent tensor 分配 + 更新 + auto_dispatch_capture**

| 改动 | 说明 |
|------|------|
| `ACLGraphEntry` | 新增 `persistent_seq_lens: Optional[dict]` 字段 |
| `__init__` | （无额外变化） |
| Capture 路径 | `auto_dispatch_capture=True`；capture 前分配 4 个 persistent tensor（asl/aslkv × int64/int32），存入 `entry.persistent_seq_lens` 和 `forward_context.persistent_seq_lens` |
| Replay 路径 | 替换 `cpu_update_input` → persistent tensor `.copy_()` 更新 |
| `_pad_tensor()` | 新增方法，tensor 版 `_pad_list` |
| `_update_fia_params()` | 新增 tensor 路径（原来仅支持 list） |
| `_update_attn_fia_params()` | sink 分支：移除 `.out()` 调用，改为普通调用 + `captured_result_0.copy_()`；新增 metadata 重建逻辑 |
| `_update_mla_attn_params()` | 过滤条件 `isinstance(seq_lens, list)` → `seq_lens is not None`；新增 `continue` 跳过 DSA 层（无 task group）；sink 分支同上 |
| list → tensor 转换 | 所有 task group update 分支增加 `isinstance(actual_seq_len, list)` → `torch.tensor()` 转换 |

### 4. `src/omni_npu/v1/layers/attention/npu_pangu.py`

**SWA/DSA 层适配**

| 改动 | 说明 |
|------|------|
| `_apply_SWA_attention_decode` (非 A5) | `query_cumlens[-1]` → `_num_tokens`；新增 `meta_data_args` 构造；capture 路径传 `meta_data_const_args` 给 `capture_multi_fia_sink_graph_size`；eager 路径先调 metadata 再调算子 |
| `_apply_SWA_attention_prefill` (非 A5) | 新增 `meta_data_args` 构造 + metadata 调用 |
| `_apply_DSA_attention` (非 A5) | Capture 时使用 `persistent_seq_lens["asl_i32"]` / `["aslkv_i32"]`；eager 时使用原始 tensor |

---

## 数据流

### Eager Path（Prefill + 首次 Decode）
```
seq_lens (tensor) → _npu_fused_infer_attention_sink_metadata → meta_data
                  → npu_fused_infer_attention_sink(meta_data=meta_data)
```

### Graph Capture（首次 Decode 入图）
```
acl_graph.py: 分配 persistent tensor (int64 + int32)，填入初始 seq_lens
            ↓
torch.npu.graph(auto_dispatch_capture=True):
  SWA 层: utils.py 用 persistent tensor 替换 seq_lens
        → metadata(persistent_asl_i64) → sink(persistent_asl_i64)
  DSA 层: npu_pangu.py 用 persistent_asl_i32 / persistent_aslkv_i32
        → pioneer(persistent_asl_i32)
```

### Graph Replay（后续 Decode）
```
acl_graph.py:
  1. 取当前 metadata 的 query_cumlens / seq_lens
  2. _pad_tensor → persistent tensor .copy_() (原地更新 int64 + int32)
  3. replay() → 算子从同一内存地址读到新值
  4. _update_mla_attn_params (task group update, 仅旧算子包层)
```

---

## 关键设计决策

1. **为什么不用 `cpu_update_input` + list？**
   - `_npu_fused_infer_attention_sink_metadata` 和 `npu_ai_infra_sparse_flash_attention_pioneer` **只接受 tensor**
   - `cpu_update_input` 只能更新 host 侧数据（list），无法触及 device tensor

2. **为什么不用 `.clone()` 做 persistent tensor？**
   - `.clone()` 在 capture 内会被录入 graph
   - Replay 时 `.clone()` 重新执行，从原始 tensor（旧值）克隆，覆盖 `.copy_()` 的更新
   - 必须在 capture **之前**分配 tensor，capture 内只传引用

3. **为什么用 `auto_dispatch_capture=True`？**
   - 新算子无 `.out()` 重载，不能用 `graph_task_group_begin/end`
   - `auto_dispatch_capture` 录制算子 dispatch，replay 时重新 dispatch
   - 配合 persistent tensor，算子从同一地址读到更新后的数据

4. **int64 vs int32？**
   - `_npu_fused_infer_attention_sink_metadata` 需要 int64
   - `npu_ai_infra_sparse_flash_attention_pioneer` 需要 int32
   - 同时分配两种 dtype 的 persistent tensor

---

## 跳过的路径

- A5 (Ascend950) 相关代码路径（`on_ascend950`）
- Context Parallel (`_apply_DSA_attention_cp`)
- 非 MLA 模型路径
