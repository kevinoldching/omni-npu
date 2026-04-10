import torch

from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from omni_npu.vllm_patches.core import VLLMPatch, register_patch


@register_patch("GPUModelRunnerPrefillAcceptPatch", GPUModelRunner)
class GPUModelRunnerPrefillAcceptPatch(VLLMPatch):

    _attr_names_to_apply = ['_update_states_after_model_execute']

    def _update_states_after_model_execute(
        self: GPUModelRunner, output_token_ids: torch.Tensor
    ) -> None:
        """Update the cached states after model execution.

        This is used for MTP/EAGLE for hybrid models, as in linear attention,
        only the last token's state is kept. In MTP/EAGLE, for draft tokens
        the state are kept util we decide how many tokens are accepted for
        each sequence, and a shifting is done during the next iteration
        based on the number of accepted tokens.
        """
        if not self.speculative_config or not self.model_config.is_hybrid:
            return

        # Find the number of accepted tokens for each sequence.
        num_accepted_tokens = (
            (
                torch.cat(
                    [
                        output_token_ids,
                        torch.full(
                            (output_token_ids.size(0), 1),
                            -1,
                            device=output_token_ids.device,
                        ),
                    ],
                    dim=1,
                )
                == -1
            )
            .int()
            .argmax(-1)
            .cpu()
            .numpy()
        )
        for i, num_tokens in enumerate(num_accepted_tokens):
            if (self.input_batch.num_computed_tokens_cpu[i]
                    < self.input_batch.num_prompt_tokens[i]):
                # Prefill stage: treat all speculative tokens as accepted.
                self.input_batch.num_accepted_tokens_cpu[i] = (
                    1 + self.num_spec_tokens)
            else:
                self.input_batch.num_accepted_tokens_cpu[i] = num_tokens
