"""A layer that compute logits from hidden_stats."""

import torch

from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
    get_dp_group,get_tp_group
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from omni_npu.v1.distributed.communication_op_ext import all_to_all


@LogitsProcessor.register_oot
class NPULogitsProcessor(LogitsProcessor):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # adapt for lm head parallel
    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if lm_head.parallel_lmhead:
            hidden_states = get_dp_group().all_gather(hidden_states, dim=0)
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        if lm_head.parallel_lmhead:
            logits = all_to_all(logits)
        else:
            logits = tensor_model_parallel_all_gather(logits)
        # Remove paddings in vocab (if any).
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits