from collections.abc import Callable
from typing import Any

import torch
import torch._inductor.compile_fx
import torch.fx as fx
import torchair

from vllm.compilation.compiler_interface import CompilerInterface
from vllm.logger import init_logger

logger = init_logger(__name__)

class NpuGraphExAdaptor(CompilerInterface):
    name = "npugraph_ex"

    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        compiler_config: dict[str, Any],
        runtime_shape: int | None = None,
        key: str | None = None,
    ) -> tuple[Callable | None, Any | None]:

        from omni_npu.compilation.npugraph_ex_config import get_aclgraph_config
        npugraph_ex_config = get_aclgraph_config().npugraph_ex_config
        if not npugraph_ex_config.get("enable", False):
            return graph, None
        from torch._inductor.compile_fx import graph_returns_tuple
        fx_graph = graph.graph
        if not graph_returns_tuple(graph):
            output_node = fx_graph.output_node()
            return_value = output_node.args[0]
            with fx_graph.inserting_before(output_node):
                tuple_node = fx_graph.create_node("call_function", tuple, args=([return_value], ))
            output_node.args = (tuple_node, )
            graph.recompile()

        config = torchair.CompilerConfig()
        # use aclgraph mode, avoid the transformation from fx graph to Ascend IR.
        config.mode = "reduce-overhead"
        # execute FX graph in eager mode before graph mode to optimize FX graph.
        config.debug.run_eagerly = True
        # static kernel switch, suitable for static shapes or scenes with less shape changes.
        if npugraph_ex_config.get("static_kernel_compile", False) or npugraph_ex_config.get("super_kernel_optimize", False):
            config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
            if "static_kernel_build_dir" in npugraph_ex_config:
                config.experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir = \
                    npugraph_ex_config.get("static_kernel_build_dir")
            # Control whether to enable super kernel optimize
            if npugraph_ex_config.get("super_kernel_optimize", False):
                config.experimental_config.aclgraph._super_kernel_optimize = True
        # Acquisition count limit configuration
        if npugraph_ex_config.get("capture_limit", 64) != 64:
            config.debug.aclgraph.static_capture_size_limit = npugraph_ex_config.get("capture_limit")
        # Control whether to clone inputs
        if not npugraph_ex_config.get("clone_input", True):
            config.debug.aclgraph.clone_input = False
        # Control whether to clone outputs
        if npugraph_ex_config.get("clone_output", False):
            config.debug.aclgraph.enable_output_clone = True 
        # Redundant operator elimination configuration
        if not npugraph_ex_config.get("remove_noop_ops", True):
            config.experimental_config.remove_noop_ops = False
        # Replace non-in-place operators in the middle of FX graph with in-place operators
        if not npugraph_ex_config.get("inplace_pass", True):
            config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass = False
        # Convert operators that were converted to non-in-place operations by dynamo Functionalize in inputs back to in-place operators
        if not npugraph_ex_config.get("input_inplace_pass", True):
            config.debug.aclgraph.disable_reinplace_input_mutated_ops_pass = False
        # Configuration for enabling operator fusion Pass in FX graph
        if not npugraph_ex_config.get("pattern_fusion_pass", True):
            config.experimental_config.pattern_fusion_pass = False
        # Freeze model weights and computation graph to prevent dynamic changes
        if npugraph_ex_config.get("frozen_parameter", False):
            config.experimental_config.frozen_parameter = True
        # insert the GraphPassManager into the torchair config
        if "post_grad_custom_post_pass" in compiler_config:
            config.post_grad_custom_post_pass = compiler_config["post_grad_custom_post_pass"]
        if "post_grad_custom_pre_pass" in compiler_config:
            config.post_grad_custom_pre_pass = compiler_config["post_grad_custom_pre_pass"]
        
        logger.debug(f"static_kernel_compile: {config.experimental_config.aclgraph._aclnn_static_shape_kernel}")
        logger.debug(f"static_capture_size_limit: {config.debug.aclgraph.static_capture_size_limit}")
        logger.debug(f"clone_input: {config.debug.aclgraph.clone_input}")
        logger.debug(f"clone_output: {config.debug.aclgraph.enable_output_clone}")
        logger.debug(f"remove_noop_ops: {config.experimental_config.remove_noop_ops}")
        logger.debug(f"disable_reinplace_inplaceable_ops_pass: {config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass}")
        logger.debug(f"disable_reinplace_input_mutated_ops_pass: {config.debug.aclgraph.disable_reinplace_input_mutated_ops_pass}")
        logger.debug(f"pattern_fusion_pass: {config.experimental_config.pattern_fusion_pass}")
        logger.debug(f"frozen_parameter: {config.experimental_config.frozen_parameter}")

        npugraph_ex = torchair.get_npu_backend(compiler_config=config)
        compile_graph = npugraph_ex(graph, example_inputs)
        return compile_graph, None