# SPDX-License-Identifier: Apache-2.0

import os
import traceback
from typing import Optional
import torch
import os
from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum
from omni_npu.logger import update_configure_vllm_root_logger

update_configure_vllm_root_logger()
logger = init_logger(__name__)

class NPUPlatform(Platform):
    try:
        # In case vllm already defined HUAWEI_NPU platform
        _enum = PlatformEnum.HUAWEI_NPU
    except AttributeError:
        # fallback to OOT
        _enum = PlatformEnum.OOT
    device_name: str = "npu"
    device_type: str = "npu"
    dispatch_key: str = "PrivateUse1"
    ray_device_key: str = "NPU"
    dist_backend: str = "hccl"
    device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    ]
    simple_compile_backend = "eager"

    def __init__(self):
        """Initialize the NPU platform and configure environment."""
        super().__init__()

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        torch.npu.set_device(device)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.npu.get_device_name(device_id)

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def import_kernels(cls):
        from omni_npu.compilation.decorators import patch_compile_decorators
        patch_compile_decorators()
        from omni_npu.connector.ec_connector import register_ec_connectors
        register_ec_connectors()
        if "omni_cache" in os.environ.get("VLLM_PLUGINS", ""):
            from omni_cache.connector import register_connectors
            register_connectors()
        else:
            from omni_npu.connector import register_connectors
            register_connectors()

    @classmethod
    def get_current_memory_usage(cls, device: Optional[torch.types.Device] = None) -> float:
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats(device)
        return torch.npu.max_memory_allocated(device)

    @classmethod
    def device_count(cls) -> int:
        return torch.npu.device_count()

    def is_cuda_alike(self) -> bool:
        """Stateless version of [torch.cuda.is_available][]."""
        scope = traceback.format_stack()[-2]
        is_npu = getattr(self, "device_type", None) == "npu"
        if is_npu:
            if "parallel.py" in scope and "is_cuda_alike" in scope:
                return True
        return self._enum in (PlatformEnum.CUDA, PlatformEnum.ROCM)

    @classmethod
    def pre_register_and_update(
        cls, parser: Optional["FlexibleArgumentParser"] = None
    ) -> None:
        """
        Do some pre-registration or update action for the current platform.

        This function is called before global VllmConfig is initialized or cli
        arguments are parsed. It's used for out-of-tree platforms to register or
        update the configuration.

        For example, the out-of-tree quantization config can be imported and
        registered here dynamically.
        """
        # Import NPU custom layers to ensure they're registered before use
        from omni_npu import layers

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:  # type: ignore[name-defined]
        # Minimal defaults to match vLLM expectations.
        parallel_config = vllm_config.parallel_config

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "omni_npu.worker.npu_worker.NPUWorker"

        cache_config = vllm_config.cache_config
        if cache_config and cache_config.block_size is None:
            cache_config.block_size = 128

        vllm_config.compilation_config.pass_config.fuse_norm_quant = False
        vllm_config.compilation_config.pass_config.fuse_act_quant = False
        vllm_config.compilation_config.pass_config.fuse_attn_quant = False
        
        from vllm.config.compilation import CUDAGraphMode
        
        if (vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY or 
           vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL):
            logger.info("using only ACL Graph Mode")
            vllm_config.compilation_config.splitting_ops = []

    @classmethod
    def get_punica_wrapper(cls) -> str:
        # Use CPU punica wrapper by default
        return "vllm.lora.punica_wrapper.punica_cpu.PunicaWrapperCPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        # Point vLLM to our HCCL-based communicator implementation
        return "omni_npu.distributed.communicator.NPUCommunicator"

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads: int | None = None,
    ) -> str:
        if attn_selector_config.use_mla:
            if attn_selector_config.use_sparse:
                return "omni_npu.attention.backends.dsa.NPUDSABackend"
            else:
                return "omni_npu.attention.backends.mla.NPUMLABackend"
        else:
            return "omni_npu.attention.backends.attention.NPUAttentionBackend"

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        """
        Returns if the graph mode is supported by the current platform.
        """
        return True

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        """
        Get piecewise backend class for piecewise graph.
        """
        return "omni_npu.compilation.acl_graph.ACLGraphWrapper"

    @classmethod
    def get_pass_manager_cls(cls) -> str:
        """
        Get the pass manager class for the current platform.
        """
        return "omni_npu.compilation.pass_manager.GraphPassManager"

    @classmethod
    def get_compile_backend(cls) -> str:
        """
        Get the custom compile backend for current platform.
        """
        return "omni_npu.compilation.npugraph_ex.NpuGraphExAdaptor"

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    def is_sleep_mode_available(self) -> bool:
        """
        Returns if the sleep mode is available for the current platform.
        """
        return True

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True
