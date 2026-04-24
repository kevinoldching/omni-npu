# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from typing import TYPE_CHECKING

from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    HybridAttentionMambaModelConfig,
    MambaModelConfig,
)
import vllm.model_executor.models.config as models_config_module

from omni_npu.vllm_patches.core import VLLMPatch, register_patch

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = logging.getLogger(__name__)

_SKIP_HYBRID_ATTENTION_MAMBA_ARCHITECTURES = {"PanguV2MoEForCausalLM"}

_original_hybrid_verify_and_update_config = (
    HybridAttentionMambaModelConfig.__dict__["verify_and_update_config"]
)


class PanguV2MoEForCausalLMConfig(MambaModelConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:

        # set mamba_block_size
        # TODO: align pagesizes, particularly for dsa c8
        super().verify_and_update_config(vllm_config)


@register_patch("PanguV2MoEModelsConfigMapPatch", models_config_module)
class PanguV2MoEModelsConfigMapPatch(VLLMPatch):
    """Add PanguV2MoEForCausalLM to MODELS_CONFIG_MAP."""

    _attr_names_to_apply = ["MODELS_CONFIG_MAP"]
    MODELS_CONFIG_MAP = {
        **MODELS_CONFIG_MAP,
        "PanguV2MoEForCausalLM": PanguV2MoEForCausalLMConfig,
    }


@register_patch(
    "PanguV2MoEHybridAttentionMambaConfigPatch",
    HybridAttentionMambaModelConfig,
)
class PanguV2MoEHybridAttentionMambaConfigPatch(VLLMPatch):
    """Override HybridAttentionMambaModelConfig.verify_and_update_config
    to skip the hybrid page size alignment for PanguV2MoEForCausalLM,
    while still running MambaModelConfig.verify_and_update_config."""

    _attr_names_to_apply = ["verify_and_update_config"]

    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        architecture = vllm_config.model_config.architecture
        if architecture in _SKIP_HYBRID_ATTENTION_MAMBA_ARCHITECTURES:
            logger.info(
                "Skipping HybridAttentionMambaModelConfig."
                "verify_and_update_config for %s, "
                "only running MambaModelConfig.verify_and_update_config",
                architecture,
            )
            MambaModelConfig.verify_and_update_config(vllm_config)
            return
        _original_hybrid_verify_and_update_config.__func__(cls, vllm_config)
