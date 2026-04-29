# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# This patch is used for reuse prefilled tokens

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from typing import Any, AsyncGenerator, Optional, Callable

from vllm.entrypoints.chat_utils import  ChatCompletionMessageParam, ChatTemplateContentFormatOption
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.engine.protocol import ErrorResponse
from vllm.entrypoints.openai.engine.serving import OpenAIServing, ChatLikeRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.inputs.data import PromptType, TokensPrompt
from vllm.tool_parsers import ToolParser
from vllm.tokenizers import TokenizerLike
from vllm.v1.engine import EngineCoreRequest
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput, CompletionOutput
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.request import Request
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.engine.serving import OpenAIServing
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.reasoning import ReasoningParser

from omni_npu.vllm_patches.core import VLLMPatch, register_patch

_original_chat_completion_full_generator = OpenAIServingChat.chat_completion_full_generator
_original_preprocess_chat = OpenAIServingChat._preprocess_chat
_original_preprocess_chat_engine = OpenAIServing._preprocess_chat
_original_update_waiting_for_remote_kv = Scheduler._update_waiting_for_remote_kv
_original_generate = AsyncLLM.generate

async def to_async_iterator(input: RequestOutput) -> AsyncIterator[RequestOutput]:
    yield input

class PrefilledTextPrompt(TokensPrompt):
    """
    This is used when the model supports reusing prefilled tokens.
    """
    prefilled_token_ids: Optional[list[int]] = []
    prefilled_texts: Optional[str] = ""

@register_patch("PrefilledTokenSkipOpenAIServingChat", OpenAIServingChat)
class OpenAIServingChatPatch(VLLMPatch):
    _attr_names_to_apply = ['chat_completion_full_generator', '_preprocess_chat']

    async def chat_completion_full_generator(
        self,
        request: ChatCompletionRequest,
        result_generator: AsyncIterator[RequestOutput],
        request_id: str,
        model_name: str,
        conversation: list,
        tokenizer: TokenizerLike | None,
        request_metadata,
        reasoning_parser: ReasoningParser | None = None,
    ) -> ErrorResponse | ChatCompletionResponse:
        final_res: RequestOutput | None = None

        try:
            async for res in result_generator:
                final_res = res
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")
        except ValueError as e:
            # TODO: Use a vllm-specific Validation Error
            return self.create_error_response(str(e))

        assert final_res is not None

        import os
        reuse_prefilled_tokens = os.getenv("OMNI_REUSE_PREFILLED_TOKENS", "0") == "1"
        skip_decode_tokenize = os.getenv("OMNI_SKIP_DECODE_TOKENIZE", "0") == "1"

        if reuse_prefilled_tokens:
            if request.kv_transfer_params and "prefilled_token" in request.kv_transfer_params:
                prompt_token_ids = request.kv_transfer_params["prefilled_token"]
                new_tokens = tokenizer.convert_ids_to_tokens(prompt_token_ids[0])
                prompt_text = tokenizer.convert_tokens_to_string([new_tokens])
                final_res.outputs[0].text = prompt_text + final_res.outputs[0].text
        ## In Prefill node, the response will carry prompt_token_ids with kv_transfer_params

        if skip_decode_tokenize:
            if final_res.kv_transfer_params:
                final_res.kv_transfer_params["prompt_token_ids"] = final_res.prompt_token_ids
        if reuse_prefilled_tokens:
            if final_res.kv_transfer_params:
                final_res.kv_transfer_params["prefilled_token"] = [final_res.outputs[0].token_ids[0]]
                final_res.kv_transfer_params["stop_reasons"] = [
                    output.stop_reason for output in final_res.outputs
                ]

        response = await _original_chat_completion_full_generator(self, request, to_async_iterator(final_res), request_id, model_name, conversation, tokenizer, request_metadata)
        if isinstance(response, ErrorResponse):
            return response
        if reuse_prefilled_tokens:
            if request.kv_transfer_params and "prefilled_token" in request.kv_transfer_params:
                response.usage.total_tokens += 1
        return response

    async def _preprocess_chat(
            self,
            request: ChatLikeRequest | ResponsesRequest,
            tokenizer: TokenizerLike | None,
            messages: list[ChatCompletionMessageParam],
            chat_template: str | None,
            chat_template_content_format: ChatTemplateContentFormatOption,
            add_generation_prompt: bool = True,
            continue_final_message: bool = False,
            tool_dicts: list[dict[str, Any]] | None = None,
            documents: list[dict[str, str]] | None = None,
            chat_template_kwargs: dict[str, Any] | None = None,
            default_chat_template_kwargs: dict[str, Any] | None = None,
            tool_parser: Callable[[TokenizerLike], ToolParser] | None = None,
            add_special_tokens: bool = False,
    ):
        conversation, [engine_prompt] = await _original_preprocess_chat(
            self, request, tokenizer, messages, chat_template,
            chat_template_content_format, add_generation_prompt,
            continue_final_message, tool_dicts, documents,
            chat_template_kwargs, default_chat_template_kwargs, tool_parser,
            add_special_tokens)
        reuse_prefilled_tokens = os.getenv("OMNI_REUSE_PREFILLED_TOKENS",
                                           "0") == "1"
        if reuse_prefilled_tokens:
            if request.kv_transfer_params and "prefilled_token" in request.kv_transfer_params:
                new_tokens = tokenizer.convert_ids_to_tokens(
                    request.kv_transfer_params["prefilled_token"][0])
                delta_text = tokenizer.convert_tokens_to_string([new_tokens])
                # If the decoded text ends with '�', it indicates an incomplete UTF-8 sequence — abandon reuse.
                # If the prefilled side has already triggered a stop reason, we also fall back to normal generation.
                if delta_text.endswith("�") or any(s is not None for s in request.kv_transfer_params["stop_reasons"]) or \
                        request.kv_transfer_params["prefilled_token"][0] == tokenizer.eos_token_id:
                    request.kv_transfer_params.pop("prefilled_token", None)
                else:
                    engine_prompt[
                        "prefilled_token_ids"] = request.kv_transfer_params[
                            "prefilled_token"]
                    engine_prompt["prefilled_texts"] = delta_text
        return conversation, [engine_prompt]

@register_patch("PrefilledTokenSkipOpenAIServing", OpenAIServing)
class OpenAIServingPatch(VLLMPatch):
    _attr_names_to_apply = ['_preprocess_chat']

    async def _preprocess_chat(
        self,
        request: Any,
        tokenizer: TokenizerLike | None,
        messages: list,
        chat_template: str | None,
        chat_template_content_format: str,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        tool_dicts: list[dict[str, Any]] | None = None,
        documents: list[dict[str, str]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        default_chat_template_kwargs: dict[str, Any] | None = None,
        tool_parser=None,
        add_special_tokens: bool = False,
    ):
        conversation, [engine_prompt] = await _original_preprocess_chat(
            self, request, tokenizer, messages, chat_template,
            chat_template_content_format, add_generation_prompt,
            continue_final_message, tool_dicts, documents,
            chat_template_kwargs, default_chat_template_kwargs, tool_parser,
            add_special_tokens)
        if request.kv_transfer_params and "prompt_token_ids" in request.kv_transfer_params:
            engine_prompt = PrefilledTextPrompt(
                prompt_token_ids=request.kv_transfer_params["prompt_token_ids"])
        return conversation, [engine_prompt]


@register_patch("PrefilledTokenSkipScheduler", Scheduler)
class SchedulerPatch(VLLMPatch):
    _attr_names_to_apply = ['_update_waiting_for_remote_kv']

    def _update_waiting_for_remote_kv(self, request: Request) -> bool:
        result = _original_update_waiting_for_remote_kv(self, request)
        if result:
            import os
            reuse_prefilled_tokens = os.getenv("OMNI_REUSE_PREFILLED_TOKENS", "0") == "1"
            if reuse_prefilled_tokens:
                if request.sampling_params.extra_args['kv_transfer_params'] and "prefilled_token" in request.sampling_params.extra_args['kv_transfer_params']:
                    request.prompt_token_ids.extend(
                        request.sampling_params.extra_args['kv_transfer_params']['prefilled_token'])
                    request.append_output_token_ids(
                        request.sampling_params.extra_args['kv_transfer_params']['prefilled_token'])
        return result


@register_patch("PrefilledTokenSkipAsyncLLM", AsyncLLM)
class AsyncLLMPatch(VLLMPatch):
    _attr_names_to_apply = ['generate']
    async def generate(
        self,
        prompt: EngineCoreRequest | PromptType,
        sampling_params,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        reasoning_ended: bool | None = None,
    )-> AsyncGenerator[RequestOutput, None]:
        import os
        reuse_prefilled_tokens = os.getenv("OMNI_REUSE_PREFILLED_TOKENS", "0") == "1"
        if reuse_prefilled_tokens and not isinstance(prompt, EngineCoreRequest):
            if "prefilled_token_ids" in prompt and prompt["prefilled_token_ids"] != []:
                if sampling_params.n == 1:
                    output = RequestOutput(request_id=request_id,
                                           prompt=None, finished=False, prompt_logprobs=None,
                                           prompt_token_ids=prompt["prompt_token_ids"],
                                           outputs=[CompletionOutput(index=0,
                                                                     cumulative_logprob=None, logprobs=None,
                                                                     text=prompt["prefilled_texts"],
                                                                     token_ids=prompt["prefilled_token_ids"])])
                else:
                    # Fan out child requests (for n>1).
                    parent_request = ParentRequest(request_id, sampling_params)
                    for idx in range(sampling_params.n):
                        request_id_child, params = parent_request.get_child_info(idx)
                        output = RequestOutput(request_id=request_id_child,
                                               prompt=None, finished=False, prompt_logprobs=None,
                                               prompt_token_ids=prompt["prompt_token_ids"],
                                               outputs=[CompletionOutput(index=idx,
                                                                         cumulative_logprob=None, logprobs=None,
                                                                         text=prompt["prefilled_texts"],
                                                                         token_ids=prompt["prefilled_token_ids"])])
                prompt["prefilled_token_ids"] = []
                yield output
        async for res in _original_generate(self, prompt, sampling_params, request_id, prompt_text = prompt_text, lora_request=lora_request,
                                 tokenization_kwargs=tokenization_kwargs, trace_headers=trace_headers, priority=priority, data_parallel_rank=data_parallel_rank):
            yield res
