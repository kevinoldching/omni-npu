# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Non-invasive patch for APC (Automatic Prefix Caching) stats in PD-disaggregated serving.
#
# Load order: this file must sort *after* patch_prefilled_token_skip_tokenize.py and
# patch_routed_experts.py (filename: patch_serving_apc_relay > patch_routed / patch_prefilled)
# so `register_patch` names below overwrite upstream registrations and relay calls
# delegate to the captured upstream methods.
#
# Changes vs upstream vLLM:
#   1. PromptTokenUsageInfo gains a `cached_rate` field.
#   2. A helper `prompt_cache_hit_rate()` is injected into the protocol module.
#   3. A helper `resolve_num_cached_tokens_for_usage()` is injected into the utils module.
#      In PD-disagg mode the decode node reads the prefill's APC stats from
#      kv_transfer_params instead of the local engine value.
#   4. serving_chat stream generator: uses resolve_num_cached_tokens_for_usage and
#      a stream_usage_info closure that includes cached_rate.
#   5. serving_chat full generator: adds cached_rate to usage and writes APC stats
#      back into kv_transfer_params so the proxy can forward them.
#   6. serving_completion stream/full generator: same as (4)/(5).
#   7. disagg/serving.py full generator: same as (5).

import vllm.entrypoints.openai.protocol as _protocol_module
import vllm.entrypoints.openai.utils as _utils_module

from omni_npu.vllm_patches.core import VLLMPatch, register_patch

import json
import inspect
from collections.abc import AsyncGenerator

from vllm.entrypoints.openai.protocol import (
    PromptTokenUsageInfo,
    ErrorResponse,
)
from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
from vllm.entrypoints.openai.serving_completion import OpenAIServingCompletion
from vllm.entrypoints.serve.disagg.serving import ServingTokens

from omni_npu.vllm_patches.patches.common.patch_routed_experts import (
    ExpertIdServingChatStream,
    ExpertIdServingCompletionStream,
)
from omni_npu.vllm_patches.patches.common.patch_prefilled_token_skip_tokenize import OpenAIServingChatPatch


# ---------------------------------------------------------------------------
# 1. prompt_cache_hit_rate helper + PromptTokenUsageInfo.cached_rate field
# ---------------------------------------------------------------------------

def _prompt_cache_hit_rate(cached_tokens: int, prompt_tokens: int) -> float:
    """cached_tokens / prompt_tokens, rounded to 4 decimals; 0.0 if no prompt."""
    if prompt_tokens <= 0:
        return 0.0
    return round(cached_tokens / prompt_tokens, 4)


# Inject the free function into the protocol module so other modules that
# already do `from vllm.entrypoints.openai.protocol import prompt_cache_hit_rate`
# will find it after the patch is applied.
if not hasattr(_protocol_module, "prompt_cache_hit_rate"):
    _protocol_module.prompt_cache_hit_rate = _prompt_cache_hit_rate


@register_patch("PromptTokenUsageInfoPatch", PromptTokenUsageInfo)
class PromptTokenUsageInfoPatch(VLLMPatch):
    """Add cached_rate field to PromptTokenUsageInfo."""

    _attr_names_to_apply = ["cached_rate"]
    cached_rate: float | None = None


# ---------------------------------------------------------------------------
# 2. resolve_num_cached_tokens_for_usage helper injected into utils module
# ---------------------------------------------------------------------------


def _resolve_num_cached_tokens_for_usage(
        request,
        engine_num_cached: int | None,
) -> int:
    """Return the cached token count for usage reporting.

    In PD disaggregated mode the decode node receives the prefill's APC
    stats inside *kv_transfer_params*.  When present, prefer those over
    the local engine value (which only reflects the decode-side cache).
    """
    kv_params = getattr(request, "kv_transfer_params", None)
    if kv_params and "prefill_cached_tokens" in kv_params:
        return int(kv_params["prefill_cached_tokens"])
    return int(engine_num_cached or 0)


if not hasattr(_utils_module, "resolve_num_cached_tokens_for_usage"):
    _utils_module.resolve_num_cached_tokens_for_usage = (
        _resolve_num_cached_tokens_for_usage
    )


# ---------------------------------------------------------------------------
# Shared SSE chunk post-processor
# ---------------------------------------------------------------------------


def _normalize_usage_chunk(
        chunk: str,
        prefill_cached: int | None,
        enable_details: bool,
) -> str:
    """Ensure every SSE chunk that contains a `usage` object also has a
    `prompt_tokens_details` key (null when not enabled, populated when enabled).

    This makes all streaming interfaces consistent regardless of whether
    --enable-prompt-tokens-details is set.
    """
    if not (chunk.startswith("data: {") and '"usage"' in chunk):
        return chunk
    _, _, rest = chunk.partition("data: ")
    try:
        obj = json.loads(rest)
        usage = obj.get("usage")
        if not isinstance(usage, dict):
            return chunk

        if not enable_details or prefill_cached is None:
            # Normalise: always emit the key, value null.
            usage.setdefault("prompt_tokens_details", None)
        else:
            pt = usage.get("prompt_tokens", 0)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                details["cached_tokens"] = prefill_cached
                details["cached_rate"] = _prompt_cache_hit_rate(prefill_cached, pt)
            else:
                usage["prompt_tokens_details"] = {
                    "cached_tokens": prefill_cached,
                    "cached_rate": _prompt_cache_hit_rate(prefill_cached, pt),
                }
        return f"data: {json.dumps(obj)}\n\n"
    except (json.JSONDecodeError, KeyError):
        return chunk


# ---------------------------------------------------------------------------
# 3 & 4. serving_chat: stream generator + full generator
# ---------------------------------------------------------------------------

_orig_chat_stream = ExpertIdServingChatStream.chat_completion_stream_generator
_orig_chat_full = OpenAIServingChatPatch.chat_completion_full_generator


# Relay-patch: overrides ExpertIdServingChatStream (same patch name) to wrap
# the stream generator and normalise prompt_tokens_details in usage chunks.
@register_patch("ExpertIdServingChatStream", OpenAIServingChat)
class OpenAIServingChatStreamAPCPatch(VLLMPatch):
    _attr_names_to_apply = ["chat_completion_stream_generator"]

    async def chat_completion_stream_generator(
            self,
            request,
            result_generator,
            request_id,
            model_name,
            conversation,
            tokenizer,
            request_metadata,
    ) -> AsyncGenerator[str, None]:
        kv_params = getattr(request, "kv_transfer_params", None)
        prefill_cached = (
            int(kv_params["prefill_cached_tokens"])
            if kv_params and "prefill_cached_tokens" in kv_params
            else None
        )

        async for chunk in _orig_chat_stream(
                self,
                request,
                result_generator,
                request_id,
                model_name,
                conversation,
                tokenizer,
                request_metadata,
        ):
            yield _normalize_usage_chunk(
                chunk,
                prefill_cached,
                self.enable_prompt_tokens_details,
            )


# Relay-patch: overrides PrefilledTokenSkipOpenAIServingChat (same patch name)
# to add cached_rate and write APC stats into kv_transfer_params.
@register_patch("PrefilledTokenSkipOpenAIServingChat", OpenAIServingChat)
class OpenAIServingChatFullAPCPatch(VLLMPatch):
    _attr_names_to_apply = ["chat_completion_full_generator"]

    async def chat_completion_full_generator(
            self,
            request,
            result_generator,
            request_id,
            model_name,
            conversation,
            tokenizer,
            request_metadata,
    ):
        result = await _orig_chat_full(
            self,
            request,
            result_generator,
            request_id,
            model_name,
            conversation,
            tokenizer,
            request_metadata,
        )
        if isinstance(result, ErrorResponse) or not self.enable_prompt_tokens_details:
            return result

        num_cached = _resolve_num_cached_tokens_for_usage(request, None)
        if result.usage and result.usage.prompt_tokens_details:
            details = result.usage.prompt_tokens_details
            if details.cached_rate is None:
                pt = result.usage.prompt_tokens or 0
                cached = details.cached_tokens or 0
                if num_cached:
                    cached = num_cached
                    details.cached_tokens = cached
                details.cached_rate = _prompt_cache_hit_rate(cached, pt)
        elif result.usage:
            pt = result.usage.prompt_tokens or 0
            cached = num_cached
            result.usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=cached,
                cached_rate=_prompt_cache_hit_rate(cached, pt),
            )

        if result.kv_transfer_params is not None:
            cached = result.usage.prompt_tokens_details.cached_tokens or 0
            result.kv_transfer_params["prefill_cached_tokens"] = cached
            result.kv_transfer_params["prefill_prompt_tokens"] = (
                    result.usage.prompt_tokens or 0
            )

        return result


# ---------------------------------------------------------------------------
# 5. serving_completion: stream generator + full generator
# ---------------------------------------------------------------------------

_orig_compl_stream = ExpertIdServingCompletionStream.completion_stream_generator
_orig_compl_create = OpenAIServingCompletion.create_completion


# Relay-patch: overrides ExpertIdServingCompletionStream (same patch name).
@register_patch("ExpertIdServingCompletionStream", OpenAIServingCompletion)
class OpenAIServingCompletionStreamAPCPatch(VLLMPatch):
    _attr_names_to_apply = ["completion_stream_generator"]

    async def completion_stream_generator(self, request, *args, **kwargs):
        kv_params = getattr(request, "kv_transfer_params", None)
        prefill_cached = (
            int(kv_params["prefill_cached_tokens"])
            if kv_params and "prefill_cached_tokens" in kv_params
            else None
        )

        async for chunk in _orig_compl_stream(self, request, *args, **kwargs):
            yield _normalize_usage_chunk(
                chunk,
                prefill_cached,
                self.enable_prompt_tokens_details,
            )


# No upstream omni patch on create_completion; register under a unique name.
@register_patch("OpenAIServingCompletionAPCPatch", OpenAIServingCompletion)
class OpenAIServingCompletionAPCPatch(VLLMPatch):
    _attr_names_to_apply = ["create_completion"]

    async def create_completion(self, request, raw_request=None):
        result = await _orig_compl_create(self, request, raw_request)
        if (
                inspect.isasyncgen(result)
                or isinstance(result, ErrorResponse)
                or not self.enable_prompt_tokens_details
        ):
            return result

        num_cached = _resolve_num_cached_tokens_for_usage(request, None)
        if result.usage and result.usage.prompt_tokens_details:
            details = result.usage.prompt_tokens_details
            if details.cached_rate is None:
                pt = result.usage.prompt_tokens or 0
                cached = details.cached_tokens or 0
                if num_cached:
                    cached = num_cached
                    details.cached_tokens = cached
                details.cached_rate = _prompt_cache_hit_rate(cached, pt)
        elif result.usage:
            pt = result.usage.prompt_tokens or 0
            cached = num_cached
            result.usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=cached,
                cached_rate=_prompt_cache_hit_rate(cached, pt),
            )

        if result.kv_transfer_params is not None:
            cached = result.usage.prompt_tokens_details.cached_tokens or 0
            result.kv_transfer_params["prefill_cached_tokens"] = cached
            result.kv_transfer_params["prefill_prompt_tokens"] = (
                    result.usage.prompt_tokens or 0
            )

        return result


# ---------------------------------------------------------------------------
# 6. disagg/serving.py: serve_tokens_full_generator
# ---------------------------------------------------------------------------

_orig_disagg_full = ServingTokens.serve_tokens_full_generator


@register_patch("ServingTokensAPCPatch", ServingTokens)
class ServingTokensAPCPatch(VLLMPatch):
    _attr_names_to_apply = ["serve_tokens_full_generator"]

    async def serve_tokens_full_generator(
            self,
            request,
            result_generator,
            request_id,
            model_name,
            request_metadata,
    ):
        result = await _orig_disagg_full(
            self,
            request,
            result_generator,
            request_id,
            model_name,
            request_metadata,
        )
        if isinstance(result, ErrorResponse) or not self.enable_prompt_tokens_details:
            return result

        num_cached = (
            int(result.usage.prompt_tokens_details.cached_tokens or 0)
            if (result.usage and result.usage.prompt_tokens_details)
            else 0
        )

        if result.usage and result.usage.prompt_tokens_details:
            details = result.usage.prompt_tokens_details
            if details.cached_rate is None:
                pt = result.usage.prompt_tokens or 0
                details.cached_rate = _prompt_cache_hit_rate(num_cached, pt)
        elif result.usage:
            pt = result.usage.prompt_tokens or 0
            result.usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=num_cached,
                cached_rate=_prompt_cache_hit_rate(num_cached, pt),
            )

        if result.kv_transfer_params is not None:
            result.kv_transfer_params["prefill_cached_tokens"] = num_cached
            result.kv_transfer_params["prefill_prompt_tokens"] = (
                    result.usage.prompt_tokens or 0
            )

        return result
