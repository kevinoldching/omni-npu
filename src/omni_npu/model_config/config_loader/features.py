# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import os
from vllm.logger import logger


def is_mlp_weight_prefetch_on():
    from .loader import model_extra_config
    return (model_extra_config.operator_opt_config.enable_prefetch and 
            model_extra_config.operator_opt_config.expert_gate_up_prefetch and
            model_extra_config.operator_opt_config.expert_down_prefetch)


def apply_eager_mode_config(model_extra_config):
    """Apply eager-mode modifications to the given ModelExtraConfig.

    """
    if model_extra_config.task_config.graph_mode == "eager_mode":
        model_extra_config.operator_opt_config.moe_multi_stream_tune = False
        model_extra_config.operator_opt_config.enable_scmoe_multi_stream = False
        model_extra_config.operator_opt_config.enable_super_kernel = False
        model_extra_config.operator_opt_config.enable_prefetch = False
        model_extra_config.operator_opt_config.expert_gate_up_prefetch = 0
        model_extra_config.operator_opt_config.expert_down_prefetch = 0
        model_extra_config.operator_opt_config.attn_prefetch = 0
        model_extra_config.operator_opt_config.dense_mlp_prefetch = 0
        model_extra_config.operator_opt_config.lm_head_prefetch = 0
        model_extra_config.operator_opt_config.shared_expert_gate_up_prefetch = 0
        model_extra_config.operator_opt_config.shared_expert_down_prefetch = 0
        logger.warning(
            f"[WARNING] Eager mode disables all these optimization configurations by default."
        )


def apply_seq_parallel(model_extra_config):
    # validate seq_parallel
    cfg = model_extra_config.parall_config
    layer_cfg = cfg.layer_parallel_config
    ena_sp = cfg.ena_seq_parallel
    ena_dsa_sp = cfg.ena_context_parallel

    plugins = os.environ.get("VLLM_PLUGINS", "").split(',')
    if "omni_custom_models" not in plugins:
        cfg.ena_seq_parallel = False
        cfg.ena_context_parallel = False
        default_tp_cfg = {
            "self_attn.o_proj": {"y_transform": {"type": "AllReduce"}},
            "mlp.gate_up_proj": {},
            "mlp.down_proj": {"y_transform": {"type": "AllReduce"}},
            "self_attn.q_b_proj": {},
            "self_attn.kv_b_proj": {},
        }

        if ena_sp or ena_dsa_sp:
            layer_cfg.update(default_tp_cfg)
            logger.warning(f"[WARNING] base-layer does not support 'ena_seq_parallel' or 'ena_context_parallel', disabled")
        return

    def assert_comm(layer: dict, phase: str, type: str, dim=0):
        linear = layer_cfg.get(layer, {})
        comm = linear.get(phase, {})
        if comm.get("tp_size_or_ranks", None) != 1:
            assert comm.get("type", None) == type
            assert comm.get("dim", -1) == dim

    if ena_dsa_sp:
        assert ena_sp, "ena_context_parallel requires ena_seq_parallel"
    if ena_sp:
        assert_comm("self_attn.o_proj", "y_transform", "ReduceScatter")
        assert_comm("mlp.gate_up_proj", "x_transform", "AllGather")
        assert_comm("mlp.down_proj", "y_transform", "ReduceScatter")


def apply_omni_cache(additional_config):
    pass
