from collections.abc import Callable
import torch
import torch._inductor.compile_fx
import torch.fx as fx

import pytest
from unittest.mock import patch, MagicMock, ANY

from omni_npu.compilation.npugraph_ex import NpuGraphExAdaptor


@pytest.fixture
def default_npugraph_ex_adaptor():
    return NpuGraphExAdaptor()


@pytest.fixture
def mock_inputs():
    graph = MagicMock(spec=fx.GraphModule)
    example_inputs = [torch.tensor([1, 2, 3])]
    compiler_config = {"key": "value"}
    return graph, example_inputs, compiler_config


class TestNpuGraphExAdaptor:
    def test_compile_with_tuple_output(self, default_npugraph_ex_adaptor, mock_inputs):
        """Test graph_returns_tuple output is tuple"""
        with patch("torch._inductor.compile_fx.graph_returns_tuple") as mock_graph_returns_tuple:
            with patch("torchair.get_npu_backend") as mock_get_npu_backend:
                with patch("omni_npu.compilation.npugraph_ex_config.get_aclgraph_config") as mock_get_aclgraph_config:
                    mock_graph_returns_tuple.return_value = True

                    graph, example_inputs, compiler_config = mock_inputs

                    mock_config = MagicMock()
                    mock_config.npugraph_ex_config = {"enable": True, "static_kernel_compile": True, "static_kernel_build_dir": "./"}
                    mock_get_aclgraph_config.return_value = mock_config

                    mock_npugraph_ex = MagicMock()
                    mock_npugraph_ex.return_value = MagicMock(spec=Callable)
                    mock_get_npu_backend.return_value = mock_npugraph_ex

                    result = default_npugraph_ex_adaptor.compile(graph, example_inputs, compiler_config)

                    assert isinstance(result, tuple)
                    assert len(result) == 2
                    assert callable(result[0])
                    assert result[1] is None

                    mock_graph_returns_tuple.assert_called_once_with(graph)
                    mock_get_npu_backend.assert_called_once()
                    mock_npugraph_ex.assert_called_once_with(graph, example_inputs)


    def test_compile_with_non_tuple_output(self, default_npugraph_ex_adaptor, mock_inputs):
        """Test graph_returns_tuple output is not tuple"""
        with patch("torch._inductor.compile_fx.graph_returns_tuple") as mock_graph_returns_tuple:
            with patch("torchair.get_npu_backend") as mock_get_npu_backend:
                with patch("omni_npu.compilation.npugraph_ex_config.get_aclgraph_config") as mock_get_aclgraph_config:
                    # Trigger the logic for rewriting the FX Graph
                    mock_graph_returns_tuple.return_value = False

                    graph, example_inputs, compiler_config = mock_inputs
                    # mock fx graph
                    mock_fx_graph = MagicMock()
                    mock_output_node = MagicMock()
                    mock_return_value = MagicMock()
                    mock_output_node.args = (mock_return_value, )
                    mock_fx_graph.output_node.return_value = mock_output_node
                    # mock create_node and recompile function
                    mock_fx_graph.create_node = MagicMock()
                    mock_fx_graph.inserting_before = MagicMock()
                    graph.graph = mock_fx_graph

                    mock_config = MagicMock()
                    mock_config.npugraph_ex_config = {"enable": True, "static_kernel_compile": True, "static_kernel_build_dir": "./"}
                    mock_get_aclgraph_config.return_value = mock_config

                    mock_npugraph_ex = MagicMock()
                    mock_npugraph_ex.return_value = MagicMock(spec=Callable)
                    mock_get_npu_backend.return_value = mock_npugraph_ex

                    result = default_npugraph_ex_adaptor.compile(graph, example_inputs, compiler_config)

                    assert isinstance(result, tuple)
                    assert len(result) == 2
                    assert callable(result[0])
                    assert result[1] is None

                    mock_graph_returns_tuple.assert_called_once_with(graph)
                    mock_get_npu_backend.assert_called_once()
                    mock_npugraph_ex.assert_called_once_with(graph, example_inputs)

                    # Verify that the logic for rewriting the FX Graph has been executed
                    mock_fx_graph.output_node.assert_called_once()
                    mock_fx_graph.create_node.assert_called_once_with("call_function", tuple, args=([mock_return_value],))
                    graph.recompile.assert_called_once()
    
    
    def test_compile_with_enable_false(self, default_npugraph_ex_adaptor, mock_inputs):
        """Test when npugraph_ex_config.enable is False"""
        with patch("omni_npu.compilation.npugraph_ex_config.get_aclgraph_config") as mock_get_aclgraph_config:
            graph, example_inputs, compiler_config = mock_inputs

            mock_config = MagicMock()
            mock_config.npugraph_ex_config = {"enable": False}
            mock_get_aclgraph_config.return_value = mock_config

            result = default_npugraph_ex_adaptor.compile(graph, example_inputs, compiler_config)

            assert isinstance(result, tuple)
            assert len(result) == 2
            assert result[0] is graph
            assert result[1] is None

            mock_get_aclgraph_config.assert_called_once()

    def test_compile_with_multiple_config_options(self, default_npugraph_ex_adaptor, mock_inputs):
        """Test with multiple configuration options set"""
        with patch("torch._inductor.compile_fx.graph_returns_tuple") as mock_graph_returns_tuple:
            with patch("torchair.get_npu_backend") as mock_get_npu_backend:
                with patch("omni_npu.compilation.npugraph_ex_config.get_aclgraph_config") as mock_get_aclgraph_config:
                    with patch("torchair.CompilerConfig") as mock_compiler_config_class:
                        mock_graph_returns_tuple.return_value = True

                        graph, example_inputs, compiler_config = mock_inputs

                        custom_post_pass = MagicMock()
                        custom_pre_pass = MagicMock()
                        compiler_config["post_grad_custom_post_pass"] = custom_post_pass
                        compiler_config["post_grad_custom_pre_pass"] = custom_pre_pass

                        mock_config = MagicMock()
                        mock_config.npugraph_ex_config = {
                            "enable": True,
                            "capture_limit": 100,
                            "clone_input": False,
                            "clone_output": True,
                            "remove_noop_ops": False,
                            "inplace_pass": False,
                            "input_inplace_pass": False,
                            "pattern_fusion_pass": False,
                         }
                        mock_get_aclgraph_config.return_value = mock_config
 
                        mock_config_obj = MagicMock()
                        mock_compiler_config_class.return_value = mock_config_obj
 
                        mock_npugraph_ex = MagicMock()
                        mock_npugraph_ex.return_value = MagicMock(spec=Callable)
                        mock_get_npu_backend.return_value = mock_npugraph_ex

                        result = default_npugraph_ex_adaptor.compile(graph, example_inputs, compiler_config)

                        # Verify all configurations were applied
                        assert mock_config_obj.debug.aclgraph.static_capture_size_limit == 100
                        assert mock_config_obj.debug.aclgraph.clone_input is False
                        assert mock_config_obj.debug.aclgraph.enable_output_clone is True
                        assert mock_config_obj.experimental_config.remove_noop_ops is False
                        assert mock_config_obj.debug.aclgraph.disable_reinplace_inplaceable_ops_pass is False
                        assert mock_config_obj.debug.aclgraph.disable_reinplace_input_mutated_ops_pass is False
                        assert mock_config_obj.experimental_config.pattern_fusion_pass is False
                        assert mock_config_obj.post_grad_custom_post_pass == custom_post_pass
                        assert mock_config_obj.post_grad_custom_pre_pass == custom_pre_pass
                        assert result[0] is not None
if __name__ == "__main__":
    pytest.main([__file__, "-v"])