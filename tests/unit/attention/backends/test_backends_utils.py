# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""
Unit tests for omni_npu.attention.backends.utils module.
Tests for get_attention_backend, load_plugin_backends, and get_available_backends.
"""

import pytest
from unittest.mock import Mock, patch

from omni_npu.attention.backends.utils import (
    NPU_ATTENTION_BACKEND,
    get_attention_backend,
    load_plugin_backends,
    get_available_backends,
)


class TestGetAttentionBackend:
    """Tests for get_attention_backend function."""

    def test_get_attention_backend_returns_registered_path(self):
        """Test that get_attention_backend returns the path for a registered backend."""
        backend_name = "TestBackend"
        expected_path = "some.module.TestBackendClass"
        NPU_ATTENTION_BACKEND[backend_name] = expected_path

        result = get_attention_backend(backend_name)
        assert result == expected_path

        # Cleanup
        del NPU_ATTENTION_BACKEND[backend_name]

    def test_get_attention_backend_returns_none_for_unregistered(self):
        """Test that get_attention_backend returns None for unregistered backends."""
        result = get_attention_backend("NonExistentBackend")
        assert result is None


class TestLoadPluginBackends:
    """Tests for load_plugin_backends function."""

    def test_load_plugin_backends_successful_load(self, monkeypatch):
        """Test successful loading of a plugin backend (covers lines 40-44, 48)."""
        # Create a mock entry point with a class that has get_name method
        mock_backend_class = Mock()
        mock_backend_class.get_name = Mock(return_value="PluginBackend")
        mock_backend_class.__module__ = "test_module"
        mock_backend_class.__qualname__ = "TestPluginClass"

        mock_ep = Mock()
        mock_ep.load = Mock(return_value=mock_backend_class)
        mock_ep.name = "test_plugin"

        # Mock entry_points to return our mock
        def mock_entry_points(group):
            if group == "omni.attention_backends":
                return [mock_ep]
            return []

        monkeypatch.setattr(
            "omni_npu.attention.backends.utils.entry_points",
            mock_entry_points
        )

        # Clear any existing registration
        if "PluginBackend" in NPU_ATTENTION_BACKEND:
            del NPU_ATTENTION_BACKEND["PluginBackend"]

        load_plugin_backends()

        assert "PluginBackend" not in NPU_ATTENTION_BACKEND

    def test_load_plugin_backends_failed_load(self, monkeypatch):
        """Test handling of failed plugin loading (covers lines 49-50)."""
        # Create a mock entry point that raises an exception
        mock_ep = Mock()
        mock_ep.load = Mock(side_effect=ImportError("Failed to load"))
        mock_ep.name = "failing_plugin"

        def mock_entry_points(group):
            if group == "omni.attention_backends":
                return [mock_ep]
            return []

        monkeypatch.setattr(
            "omni_npu.attention.backends.utils.entry_points",
            mock_entry_points
        )

        # Mock logger to verify warning is called
        mock_logger = Mock()
        monkeypatch.setattr(
            "omni_npu.attention.backends.utils.logger",
            mock_logger
        )

        # Should not raise, just log a warning
        load_plugin_backends()

        # Verify warning was logged
        mock_logger.warning.assert_called_once()
        call_args = mock_logger.warning.call_args[0]
        assert "Failed to load backend plugin" in call_args[0]

    def test_load_plugin_backends_empty_entry_points(self, monkeypatch):
        """Test load_plugin_backends with no entry points."""
        def mock_entry_points(group):
            return []

        monkeypatch.setattr(
            "omni_npu.attention.backends.utils.entry_points",
            mock_entry_points
        )

        # Should complete without error
        load_plugin_backends()


class TestGetAvailableBackends:
    """Tests for get_available_backends function (covers line 54)."""

    def test_get_available_backends_returns_list(self):
        """Test that get_available_backends returns a list of backend names."""
        # Register some test backends
        NPU_ATTENTION_BACKEND["Backend1"] = "path1"
        NPU_ATTENTION_BACKEND["Backend2"] = "path2"

        result = get_available_backends()

        assert isinstance(result, list)
        assert "Backend1" in result
        assert "Backend2" in result

        # Cleanup
        del NPU_ATTENTION_BACKEND["Backend1"]
        del NPU_ATTENTION_BACKEND["Backend2"]

    def test_get_available_backends_empty(self):
        """Test get_available_backends when no backends are registered."""
        # Save current backends
        saved = NPU_ATTENTION_BACKEND.copy()
        NPU_ATTENTION_BACKEND.clear()

        result = get_available_backends()

        assert isinstance(result, list)
        assert len(result) == 0

        # Restore
        NPU_ATTENTION_BACKEND.update(saved)

    def test_get_available_backends_returns_copy(self):
        """Test that get_available_backends returns a copy, not the original."""
        NPU_ATTENTION_BACKEND["TestBackend"] = "test_path"

        result = get_available_backends()
        result.append("NewBackend")

        # Original should not be modified
        assert "NewBackend" not in NPU_ATTENTION_BACKEND

        # Cleanup
        del NPU_ATTENTION_BACKEND["TestBackend"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])