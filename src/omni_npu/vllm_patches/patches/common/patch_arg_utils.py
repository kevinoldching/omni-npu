from typing import TYPE_CHECKING, Any
from vllm import EngineArgs
from vllm.config import VllmConfig

if TYPE_CHECKING:
    from vllm.usage.usage_lib import UsageContext
else:
    UsageContext = Any
from omni_npu.vllm_patches.core import VLLMPatch, register_patch

_orig_create_engine_config = EngineArgs.create_engine_config

@register_patch("EngineArgsConfig", EngineArgs)
class EngineConfigPatch(VLLMPatch):
    """
    EngineArgsConfig patch for reasoning config on NPU devices.
    """
    _attr_names_to_apply = ['create_engine_config']

    def create_engine_config(
        self,
        usage_context: UsageContext | None = None,
        headless: bool = False,
    ) -> VllmConfig:

        vllm_config: VllmConfig = _orig_create_engine_config(self, usage_context, headless)
        # adapter reasoning_config
        self_reasoning_config = getattr(self, "reasoning_config", None)
        if self_reasoning_config is not None and vllm_config.model_config is not None:
            self_reasoning_config.initialize_token_ids(vllm_config.model_config)
            vllm_config.reasoning_config = self_reasoning_config
        return vllm_config
