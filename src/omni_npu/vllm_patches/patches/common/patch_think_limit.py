# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.


import argparse
import json

from vllm import EngineArgs, SamplingParams
from vllm.config import VllmConfig
from vllm.entrypoints.openai.protocol import ChatCompletionRequest
from vllm.logger import logger

from omni_npu.v1.config import ReasoningConfig
from omni_npu.v1.sample.logits_processor import ThinkingTokenBudgetLogitsProcessor
from omni_npu.vllm_patches.core import VLLMPatch, register_patch
from omni_npu.vllm_patches.patches.common.patch_args_utils import (
    EngineArgsPatch as _EngineArgsPatchUpstream,
    VllmConfigPatch as _VllmConfigPatchUpstream,
)

# 在覆盖已注册的「EngineArgsPatch」之前，从 patch_args_utils 保存上游实现。
# add_cli_args / create_engine_config 为「静态/实例」形态，直接引用即可。
# from_cli_args 为 classmethod：若写 _EngineArgsPatchUpstream.from_cli_args（绑定方法），
# 再调用时 cls 会固定为上游类；此处取 .__func__ 得到裸函数，在子类中可写成
# _orig_ea_from_cli_args(cls, args)，使 cls 为本次调用的类（如 EngineArgs），
# 与 patch_args_utils 里 _original_from_cli_args(cls, args) 的传递方式一致。
_orig_ea_add_cli_args = _EngineArgsPatchUpstream.add_cli_args
_orig_ea_from_cli_args = _EngineArgsPatchUpstream.from_cli_args.__func__
_orig_ea_create_engine_config = _EngineArgsPatchUpstream.create_engine_config


def _relay_patch_attrs(
        dst_cls: type,
        src_cls: type,
        *,
        exclude: tuple[str, ...] = (),
) -> None:
    """从上游 patch 类把指定属性复用到本模块的 patch 类上。"""
    for name in src_cls._attr_names_to_apply:
        if name in exclude:
            continue
        if name in src_cls.__dict__:
            setattr(dst_cls, name, src_cls.__dict__[name])


# ---------------------------------------------------------------------------
# Relay-patch: VllmConfig — upstream fields + ``reasoning_config``.
# ---------------------------------------------------------------------------


@register_patch("VllmConfigPatch", VllmConfig)
class VllmConfigPatch(VLLMPatch):
    """Relay ``patch_args_utils.VllmConfigPatch`` and add ``reasoning_config``."""

    _attr_names_to_apply = list(_VllmConfigPatchUpstream._attr_names_to_apply) + [
        "reasoning_config",
    ]
    reasoning_config: ReasoningConfig | None = None


_relay_patch_attrs(VllmConfigPatch, _VllmConfigPatchUpstream)


# ---------------------------------------------------------------------------
# Relay-patch: EngineArgs — upstream methods + reasoning.
# ---------------------------------------------------------------------------


@register_patch("EngineArgsPatch", EngineArgs)
class EngineArgsPatch(VLLMPatch):
    """Relay ``patch_args_utils.EngineArgsPatch`` and add reasoning CLI / config."""

    _attr_names_to_apply = list(_EngineArgsPatchUpstream._attr_names_to_apply) + [
        "reasoning_config",
    ]
    reasoning_config: ReasoningConfig | None = None

    @staticmethod
    def add_cli_args(parser):
        parser = _orig_ea_add_cli_args(parser)
        # Adapter group for reasoning_config, kept independent of upstream groups.
        vllm_group = parser.add_argument_group(
            title="VllmConfig",
            description=VllmConfig.__doc__,
        )
        vllm_group.add_argument(
            "--reasoning-config",
            **ReasoningConfig.as_argparse_dict(),
        )
        return parser

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        instance = _orig_ea_from_cli_args(cls, args)

        raw_reasoning = getattr(args, "reasoning_config", None)
        if raw_reasoning:
            try:
                if isinstance(raw_reasoning, str):
                    config_dict = json.loads(raw_reasoning)
                    instance.reasoning_config = ReasoningConfig(**config_dict)
                else:
                    instance.reasoning_config = raw_reasoning
            except Exception as exc:  # noqa: BLE001 - surface any parse failure
                logger.error("Error parsing reasoning_config: %s", exc)
                instance.reasoning_config = None
        return instance

    def create_engine_config(
            self,
            usage_context=None,
            headless: bool = False,
    ) -> VllmConfig:
        vllm_config = _orig_ea_create_engine_config(
            self, usage_context, headless
        )

        reasoning_config = getattr(self, "reasoning_config", None)
        if reasoning_config is not None and vllm_config.model_config is not None:
            reasoning_config.initialize_token_ids(vllm_config.model_config)
            vllm_config.reasoning_config = reasoning_config

            if getattr(reasoning_config, "is_thinking_enabled", False):
                model_config = vllm_config.model_config
                existing = list(model_config.logits_processors or [])
                if ThinkingTokenBudgetLogitsProcessor not in existing:
                    existing.append(ThinkingTokenBudgetLogitsProcessor)
                    model_config.logits_processors = existing
        return vllm_config


_relay_patch_attrs(
    EngineArgsPatch,
    _EngineArgsPatchUpstream,
    exclude=("add_cli_args", "from_cli_args", "create_engine_config"),
)

"""
Passing args thinking_token_budget  
"""

_to_sampling_params = ChatCompletionRequest.to_sampling_params


@register_patch("ChatCompletionRequestPatch", ChatCompletionRequest)
class ChatCompletionRequestPatch(VLLMPatch):
    """
    Patch to ChatCompletionRequest to support the 'thinking_token_budget'
    parameter in API requests, allowing per-request control over reasoning length.
    """

    _attr_names_to_apply = ['to_sampling_params']

    def to_sampling_params(
            self,
            max_tokens: int,
            logits_processor_pattern: str | None,
            default_sampling_params: dict,
    ) -> SamplingParams:
        # adapter reasoning_config and thinking_token_budget
        thinking_token_budget = None
        if hasattr(self, "model_extra") and self.model_extra:
            thinking_token_budget = self.model_extra.get("thinking_token_budget")

        sampling_params: SamplingParams = _to_sampling_params(
            self, max_tokens, logits_processor_pattern, default_sampling_params
        )

        # Serialized and passed to the worker process
        if sampling_params.extra_args is None:
            sampling_params.extra_args = {}
        sampling_params.extra_args["thinking_token_budget"] = thinking_token_budget
        setattr(sampling_params, "thinking_token_budget", thinking_token_budget)

        return sampling_params


@register_patch("SamplingParamsPatch", SamplingParams)
class SamplingParamsPatch(VLLMPatch):
    _attr_names_to_apply = ['from_optional']

    @staticmethod
    def from_optional(thinking_token_budget: int | None = None, **kwargs) -> "SamplingParams":
        budget = kwargs.pop('thinking_token_budget', thinking_token_budget)

        if kwargs.get('logit_bias'):
            lb = kwargs.get("logit_bias")
            kwargs["logit_bias"] = {int(k): min(100.0, max(-100.0, v)) for k, v in lb.items()}

        instance = SamplingParams(**kwargs)
        # Serialized and passed to the worker process
        if instance.extra_args is None:
            instance.extra_args = {}
        instance.extra_args["thinking_token_budget"] = budget

        return instance


"""
Adding LogitsProcessors to BUILTIN_LOGITS_PROCESSORS
"""
import vllm.v1.sample.logits_processor as lp_module

if ThinkingTokenBudgetLogitsProcessor not in lp_module.BUILTIN_LOGITS_PROCESSORS:
    lp_module.BUILTIN_LOGITS_PROCESSORS.append(ThinkingTokenBudgetLogitsProcessor)

processor_name = ThinkingTokenBudgetLogitsProcessor.__name__

if processor_name not in lp_module.__all__:
    lp_module.__all__.append(processor_name)
