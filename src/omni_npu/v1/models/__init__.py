from vllm import ModelRegistry
from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig

class PanguV2MoEConfig(PretrainedConfig):
    model_type = "pangu_v2_moe"          # config.json
    keys_to_ignore_at_inference = ["past_key_values"]

def register_models():
    AutoConfig.register("pangu_v2_moe", PanguV2MoEConfig)

    ModelRegistry.register_model(
        "DeepseekV32ForCausalLM",
        "omni_npu.v1.models.deepseek.deepseek_v3:DeepseekV3ForCausalLM")
    ModelRegistry.register_model(
        "DeepseekV3ForCausalLM",
        "omni_npu.v1.models.deepseek.deepseek_v3:DeepseekV3ForCausalLM")
    ModelRegistry.register_model(
        "DeepSeekMTPModel",
        "omni_npu.v1.models.deepseek.deepseek_mtp:DeepSeekMTP")
    ModelRegistry.register_model(
        "Qwen2ForCausalLM",
        "omni_npu.v1.models.qwen.qwen2:Qwen2ForCausalLM")
    ModelRegistry.register_model(
        "Qwen3ForCausalLM",
        "omni_npu.v1.models.qwen.qwen3:Qwen3ForCausalLM")
    ModelRegistry.register_model(
        "Qwen3MoeForCausalLM",
        "omni_npu.v1.models.qwen.qwen3_moe:Qwen3MoeForCausalLM")
    ModelRegistry.register_model(
        "Qwen3VLForConditionalGeneration",
        "omni_npu.v1.models.qwen.qwen3_vl:Qwen3VLForConditionalGeneration")
    ModelRegistry.register_model(
        "Qwen3VLMoeForConditionalGeneration",
        "omni_npu.v1.models.qwen.qwen3_vl_moe:Qwen3VLMoeForConditionalGeneration")
    ModelRegistry.register_model(
        "PanguUltraMoEForCausalLM",
        "omni_npu.v1.models.pangu.pangu_ultra_moe:PanguUltraMoEForCausalLM")
    ModelRegistry.register_model(
        "Glm4MoeForCausalLM",
        "omni_npu.v1.models.glm.glm4_moe:Glm4MoeForCausalLM")
    ModelRegistry.register_model(
        "Glm4MoeMTPModel",
        "omni_npu.v1.models.glm.glm4_moe_mtp:Glm4MoeMTP")
    ModelRegistry.register_model(
        "GptOssForCausalLM",
        "omni_npu.v1.models.gpt_oss.gpt_oss:GptOssForCausalLM")
    ModelRegistry.register_model(
        "OpenPanguMTPModel",
        "omni_npu.v1.models.pangu.pangu_ultra_moe_mtp:OpenPanguMTP")
    ModelRegistry.register_model(
        "PanguProMoEV2ForCausalLM",
        "omni_npu.v1.models.pangu.pangu_pro_moe:PanguProMoEV2ForCausalLM")
    ModelRegistry.register_model(
        "PanguV2MoEForCausalLM",
        "omni_npu.v1.models.pangu.pangu_v2_moe:PanguV2MoEForCausalLM")
    ModelRegistry.register_model(
        "PanguV2MTPModel",
        "omni_npu.v1.models.pangu.pangu_v2_moe_mtp:PanguV2MTP")
        
    import os

    if (
        int(os.getenv("RANDOM_MODE", default='0'))
        or int(os.getenv("CAPTURE_MODE", default='0'))
        or int(os.getenv("REPLAY_MODE", default='0'))
    ):
        from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
        from omni_npu.v1.models.mock.mock import mock_model_class_factory

        ModelRegistry.register_model(
            "Qwen2ForCausalLM",
            mock_model_class_factory(Qwen2ForCausalLM))
