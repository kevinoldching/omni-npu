# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import List, Optional, Tuple, Dict, Union

import torch
import torch_npu

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.parameter import ChannelQuantScaleParameter, ModelWeightParameter

from omni_npu.v1.distributed.communication_op_ext import layer_parallel_all2all_single, layer_parallel_all_gather
from omni_npu.v1.layers.fused_mlp.layer import FusedMLPMethodBase
from omni_npu.v1.layers.linear import (
    FlashCommLinearMethodBase,
    layer_parallel_communication_op
)
from omni_npu.v1.layers.utils import get_npu_execution_type
from omni_npu.v1.utils import ACL_FORMAT_FRACTAL_NZ
from omni_npu.v1.models.config_loader.loader import model_extra_config


logger = init_logger(__name__)


class W8A8Int8FCLinearMethod(FlashCommLinearMethodBase):
    """FlashComm Linear method for NPU W8A8.

    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: CompressedTensorsConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        weight_dtype = torch.int8

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        logger.debug("NpuW8A8LinearMethod params_dtype=%s", params_dtype)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty(sum(output_partition_sizes), dtype=params_dtype),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        weight_offset = ChannelQuantScaleParameter(
            data=torch.empty(sum(output_partition_sizes), dtype=params_dtype),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight_data = torch_npu.npu_format_cast(
            layer.weight.data.t().contiguous(), ACL_FORMAT_FRACTAL_NZ
        )
        layer.weight = torch.nn.Parameter(weight_data, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            layer.weight_scale.data.view(-1), requires_grad=False
        )

        # NOTE(Daylight): mlaprolog need q_b_proj weight scale in float dtype
        if model_extra_config.operator_opt_config.enable_mlaprolog and "q_b_proj" in layer.prefix:
            layer.weight_scale.data = layer.weight_scale.data.float()

        if hasattr(layer, 'weight_offset'):
            layer.weight_offset = torch.nn.Parameter(
                layer.weight_offset.data.view(-1).float(), requires_grad=False
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: Union[torch.Tensor, Dict[str, torch.Tensor]],
        bias: Optional[torch.Tensor] = None,
        x_transform: Optional[str] = None,
        x_dim: Optional[int] = 0,
        throw_dequant: Optional[bool] = False,
    ) -> torch.Tensor:
        if isinstance(x, Dict):
            x_scale = x.get('pertoken_scale', None)
            x = x.get('x_int8', None)
        else:
            x, x_scale = torch_npu.npu_dynamic_quant(x)
        # TODO scale_parallel is not supported yet. scale_parallel = model_extra_config.operator_opt_config.enable_scale_parallel
        if x_transform == "AllGather":
            x_scale = layer_parallel_all_gather(
                x_scale, layer.layer_name_inside_block, "x", x_dim
            )
            x = layer_parallel_all_gather(x, layer.layer_name_inside_block, "x", x_dim)
        elif x_transform == "ALL2ALL":
            x_scale = layer_parallel_all2all_single(
                x_scale, layer.layer_name_inside_block, "x", x_dim
            )
            x = layer_parallel_all2all_single(
                x, layer.layer_name_inside_block, "x", x_dim
            )
        if throw_dequant and bias is None:
            y = torch_npu.npu_quant_matmul(
                x1=x,
                x2=layer.weight,
                scale=layer.weight_scale,
                bias=None,
                output_dtype=torch.int32,
            )
            return y, x_scale
        else:
            y = torch_npu.npu_quant_matmul(
                x1=x,
                x2=layer.weight,
                scale=layer.weight_scale,
                pertoken_scale=x_scale,
                bias=bias,
                output_dtype=layer.orig_dtype,
            )
            return y

class W8A8Hif8FCLinearMethod(FlashCommLinearMethodBase):
    """FlashComm Linear method for NPU W8A8 Hif8.

    Args:
        quant_config: The quantization config.
    """


    def __init__(self, quant_config: CompressedTensorsConfig):
        self.quant_config = quant_config
    
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        weight_dtype = torch.uint8

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        
        logger.debug("NpuW8A8LinearMethod params_dtype=%s", params_dtype)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty(sum(output_partition_sizes), dtype=params_dtype),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        weight_offset = ChannelQuantScaleParameter(
            data=torch.empty(sum(output_partition_sizes), dtype=params_dtype),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_offset", weight_offset)
    
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # TODO wjc
        weight_data = layer.weight.data.t().contiguous()
        # weight_data = torch_npu.npu_format_cast(
        #     layer.weight.data.t().contiguous(), ACL_FORMAT_FRACTAL_NZ
        # )
        layer.weight = torch.nn.Parameter(weight_data, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            layer.weight_scale.data.view(-1), requires_grad=False
        )

        # NOTE(Daylight): mlaprolog need q_b_proj weight scale in float dtype
        # TODO wjc
        layer.weight_scale.data = layer.weight_scale.data.float()
        # if model_extra_config.operator_opt_config.enable_mlaprolog and "q_b_proj" in layer.prefix:
        #     layer.weight_scale.data = layer.weight_scale.data.float()

        if hasattr(layer, 'weight_offset'):
            layer.weight_offset = torch.nn.Parameter(
                layer.weight_offset.data.view(-1).float(), requires_grad=False
            )
    
    def apply(
        self,
        layer: torch.nn.Module,
        x: Union[torch.Tensor, Dict[str, torch.Tensor]],
        bias: Optional[torch.Tensor] = None,
        x_transform: Optional[str] = None,
        x_dim: Optional[int] = 0,
        throw_dequant: Optional[bool] = False,
    ) -> torch.Tensor:
        # TODO wjc: move bias transfrom to another place.
        if bias is not None:
            bias = bias.to(torch.float32)
        if isinstance(x, Dict):
            x_scale = x.get('pertoken_scale',None)
            x = x.get('x_hif8',None)
        else:
            # TODO wjc
            # x_hif8, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type = torch_npu.hifloat8)
            x_scale = torch.ones((x.shape[0], ), dtype=torch.float32, device=x.device)
            x = torch_npu.npu_dtype_cast(x, torch_npu.hifloat8)
        # TODO scale_parallel is not supported yet. scale_parallel = model_extra_config.operator_opt_config.enable_scale_parallel
        if x_transform == "AllGather":
            x_scale = layer_parallel_all_gather(
                x_scale, layer.layer_name_inside_block, "x", x_dim
            )
            x = layer_parallel_all_gather(x, layer.layer_name_inside_block, "x", x_dim)
        elif x_transform == "ALL2ALL":
            x_scale = layer_parallel_all2all_single(
                x_scale, layer.layer_name_inside_block, "x", x_dim
            )
            x = layer_parallel_all2all_single(
                x, layer.layer_name_inside_block, "x", x_dim
            )
        if throw_dequant and bias is None:
            raise Exception("Not support yet.")
            # y = torch_npu.npu_quant_matmul(
            #     x1=x,
            #     x2=layer.weight,
            #     scale=layer.weight_scale,
            #     bias=None,
            #     x1_dtype=torch_npu.hifloat8, 
            #     x2_dtype=torch_npu.hifloat8, 
            #     output_dtype=torch.float32,
            # )
            # return y, x_scale
        else:
            y = torch_npu.npu_quant_matmul(
                x1=x,
                x2=layer.weight,
                scale=layer.weight_scale,
                pertoken_scale=x_scale,
                bias=bias,
                x1_dtype=torch_npu.hifloat8, 
                x2_dtype=torch_npu.hifloat8, 
                output_dtype=layer.orig_dtype,
            )
        return y

class W8A8Int8MlpMethod(FusedMLPMethodBase):
    """Apply dequant_swiglu_quant fused kernel.

    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.gate_up_proj.weight_scale = torch.nn.Parameter(
            layer.gate_up_proj.weight_scale.data.float(), requires_grad=False
        )

    def apply_quant(
        self,
        x: torch.Tensor,
        stream_label: Optional[str | torch.npu.Stream] = None,
    ):
        with get_npu_execution_type(stream_label):
            x, x_scale = torch_npu.npu_dynamic_quant(x)
        return x, x_scale

    def apply_part1_gate_up_on_stream(
        self,
        layer: torch.nn.Module,
        x: Dict[str, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        with get_npu_execution_type(stream_label):
            gate_up, _ = layer.gate_up_proj(x, throw_dequant=True)

        return gate_up

    def apply_part2_activation_on_stream(
        self,
        layer: torch.nn.Module,
        gate_up: Tuple[torch.Tensor, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with get_npu_execution_type(stream_label):
            x = {
                'x_int8': gate_up[0],
                'pertoken_scale': gate_up[1],
                'out_scale': layer.gate_up_proj.weight_scale
            }
            x = layer.act_fn(x, quant_symbol=True)

        return x

    def apply_part3_down_on_stream(
        self,
        layer: torch.nn.Module,
        x: Dict[str, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        with get_npu_execution_type(stream_label):
            output, _ = layer.down_proj(x)

        return output

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        x, x_scale = self.apply_quant(x, stream_label)

        x = {'x_int8': x, 'pertoken_scale': x_scale}
        gate_up = self.apply_part1_gate_up_on_stream(
            layer, x, stream_label
        )

        x = self.apply_part2_activation_on_stream(
            layer, gate_up, stream_label
        )

        output = self.apply_part3_down_on_stream(
            layer, x, stream_label
        )
        return output

class W8A8Hif8MlpMethod(FusedMLPMethodBase):
    """Apply dequant_swiglu_quant fused kernel.

    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.gate_up_proj.weight_scale = torch.nn.Parameter(
            layer.gate_up_proj.weight_scale.data.float(), requires_grad=False
        )

    def apply_quant(
        self,
        x: torch.Tensor,
        x_transform: str = None,
        stream_label: Optional[str | torch.npu.Stream] = None,
    ):
        with get_npu_execution_type(stream_label):
            # TODO wjc
            # x, x_scale = torch_npu.npu_dynamic_quant(x, dst_type = torch_npu.hifloat8)
            x_scale = torch.ones((x.shape[0], ), dtype=torch.float32, device=x.device)
            x = torch_npu.npu_dtype_cast(x, torch_npu.hifloat8)
        return x, x_scale
    
    def apply_part1_gate_up_on_stream(
        self,
        layer: torch.nn.Module,
        x: Dict[str, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        # TODO wjc: dequant here.
        with get_npu_execution_type(stream_label):
            gate_up, _ = layer.gate_up_proj(x, throw_dequant=False)

        return gate_up
    
    def apply_part2_activation_on_stream(
        self,
        layer: torch.nn.Module,
        gate_up: Tuple[torch.Tensor, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with get_npu_execution_type(stream_label):
            x = {
                'x_hif8': gate_up,
                'quant_type': 1
            }
            x = layer.act_fn(x, quant_symbol=True)

        return x

    def apply_part3_down_on_stream(
        self,
        layer: torch.nn.Module,
        x: Dict[str, torch.Tensor],
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        with get_npu_execution_type(stream_label):
            output, _ = layer.down_proj(x)

        return output
    
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        stream_label: Optional[str | torch.npu.Stream] = None,
    ) -> torch.Tensor:
        x, x_scale = self.apply_quant(x, stream_label)

        x = {'x_hif8': x, 'pertoken_scale': x_scale}
        gate_up = self.apply_part1_gate_up_on_stream(
            layer, x, stream_label
        )

        x = self.apply_part2_activation_on_stream(
            layer, gate_up, stream_label
        )

        output = self.apply_part3_down_on_stream(
            layer, x, stream_label
        )
        return output