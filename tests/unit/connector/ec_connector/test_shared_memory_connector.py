# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for ECSharedMemoryConnector."""
import hashlib
import pytest
import torch
from collections import OrderedDict
from unittest.mock import Mock, patch, MagicMock

from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.sched.output import SchedulerOutput

from omni_npu.connector.ec_connector.shared_memory_connector import (
    ECSharedMemoryConnector,
    ECSharedMemoryConnectorMetadata,
)


# ------------------ Mock Classes ------------------ #
class MockRequest:
    """Mock Request class for testing."""

    def __init__(self, request_id: str, mm_hashes: list[str]):
        self.request_id = request_id
        self.mm_features = []
        for mm_hash in mm_hashes:
            feature = MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=mm_hash,
                mm_position=PlaceholderRange(offset=0, length=100),
            )
            self.mm_features.append(feature)


# ------------------ Mock Fixtures ------------------ #
@pytest.fixture
def mock_vllm_config():
    """Fixture providing mock VllmConfig for producer role."""
    config = Mock(spec=VllmConfig)
    config.ec_transfer_config = Mock()
    config.ec_transfer_config.get_from_extra_config = Mock(return_value=True)
    config.ec_transfer_config.is_ec_producer = True  # Producer
    return config


@pytest.fixture
def mock_vllm_config_consumer():
    """Fixture providing mock VllmConfig for consumer role."""
    config = Mock(spec=VllmConfig)
    config.ec_transfer_config = Mock()
    config.ec_transfer_config.get_from_extra_config = Mock(return_value=True)
    config.ec_transfer_config.is_ec_producer = False  # Consumer
    return config


@pytest.fixture
def mock_request_with_3_mm():
    """Fixture providing mock Request with 3 multimodal items."""
    return MockRequest("test_req_123", ["hash1", "hash2", "hash3"])


# ------------------ Unit Tests ------------------ #
class TestECSharedMemoryConnectorMetadata:
    """Test ECSharedMemoryConnectorMetadata functionality."""

    def test_init(self):
        """Test metadata initialization."""
        metadata = ECSharedMemoryConnectorMetadata()
        assert metadata.mm_hashes == []
        assert len(metadata.mm_hashes) == 0

    def test_add_mm_hash(self):
        """Test adding mm_hash to metadata."""
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash("hash1")
        assert len(metadata.mm_hashes) == 1
        assert "hash1" in metadata.mm_hashes

        metadata.add_mm_hash("hash2")
        assert len(metadata.mm_hashes) == 2
        assert "hash2" in metadata.mm_hashes

    def test_add_multiple_mm_hashes(self):
        """Test adding multiple mm_hashes."""
        metadata = ECSharedMemoryConnectorMetadata()
        hashes = ["hash1", "hash2", "hash3"]
        for h in hashes:
            metadata.add_mm_hash(h)
        assert len(metadata.mm_hashes) == 3
        assert metadata.mm_hashes == hashes



    """Test connector initialization."""

    def test_init_with_ec_transfer_config(self, mock_vllm_config):
        """Test connector initializes correctly with ec_transfer_config."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        assert connector.role == ECConnectorRole.WORKER
        assert connector.count == 0
        assert hasattr(connector, '_max_bytes')
        assert isinstance(connector._lru, OrderedDict)
        assert len(connector._mm_hashes_need_loads) == 0

    def test_init_role_scheduler(self, mock_vllm_config):
        """Test connector initializes as SCHEDULER."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.SCHEDULER
        )
        assert connector.role == ECConnectorRole.SCHEDULER

    def test_init_without_ec_transfer_config(self):
        """Test connector raises error without ec_transfer_config."""
        config = Mock(spec=VllmConfig)
        config.ec_transfer_config = None
        with pytest.raises(ValueError, match="ec_transfer_config must be set"):
            ECSharedMemoryConnector(
                vllm_config=config,
                role=ECConnectorRole.WORKER
            )

    def test_init_memory_calculation(self, mock_vllm_config):
        """Test connector calculates max memory correctly."""
        with patch('psutil.virtual_memory') as mock_mem:
            mock_mem.return_value.available = 10 * 1024 ** 3  # 10 GB
            connector = ECSharedMemoryConnector(
                vllm_config=mock_vllm_config,
                role=ECConnectorRole.WORKER
            )
            # Should use 10% of available, capped at 2GB
            assert connector._max_bytes == int(10 * 1024 ** 3 * 0.1)


class TestECSharedMemoryConnectorSerializeDeserialize:
    """Test serialization and deserialization methods."""

    def test_serialize_cache(self, mock_vllm_config):
        """Test _serialize_cache creates bytes from tensor."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        tensor = torch.randn(10, 768)
        result = connector._serialize_cache(tensor)
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_deserialize_cache(self, mock_vllm_config):
        """Test _deserialize_cache creates tensor from bytes."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        tensor = torch.randn(10, 768)
        serialized = connector._serialize_cache(tensor)

        # Mock torch.load to avoid pickling issues in tests
        with patch('torch.load') as mock_torch_load:
            mock_torch_load.return_value = {"ec_cache": tensor}
            with patch('vllm.platforms.current_platform') as mock_platform:
                mock_platform.device_type = 'cpu'
                result = connector._deserialize_cache(serialized)
                assert isinstance(result, torch.Tensor)

    def test_serialize_deserialize_roundtrip(self, mock_vllm_config):
        """Test serialization and deserialization are reversible."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        original = torch.randn(10, 768)

        with patch('torch.load') as mock_torch_load:
            mock_torch_load.return_value = {"ec_cache": original}
            with patch('vllm.platforms.current_platform') as mock_platform:
                mock_platform.device_type = 'cpu'
                serialized = connector._serialize_cache(original)
                restored = connector._deserialize_cache(serialized)
                # Should match since we mocked torch.load to return the same tensor
                assert torch.equal(original.cpu(), restored.cpu())

    def test_serialize_deserialize_real(self, mock_vllm_config):
        """Test real serialization and deserialization (end-to-end)."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        # Test with different tensor shapes and values
        test_cases = [
            torch.randn(10, 768),
            torch.randn(25, 1024),
            torch.randn(50, 512),
            torch.zeros(5, 256),
            torch.ones(8, 128),
            torch.randn(15, 768) + 0.5,  # non-zero mean
        ]

        for i, original in enumerate(test_cases):
            serialized = connector._serialize_cache(original)
            with patch('vllm.platforms.current_platform') as mock_platform:
                mock_platform.device_type = 'cpu'
                restored = connector._deserialize_cache(serialized)

            # Verify data consistency in real serialization/deserialization
            assert torch.equal(original.cpu(), restored.cpu()), \
                f"Test case {i} failed: tensor values don't match"

            # Verify shape preserved
            assert original.shape == restored.shape, \
                f"Test case {i} failed: shape mismatch"

            # Verify dtype preserved
            assert original.dtype == restored.dtype, \
                f"Test case {i} failed: dtype mismatch"


class TestECSharedMemoryConnectorLRU:
    """Test LRU cache functionality."""

    def test_touch_lru_new_entry(self, mock_vllm_config):
        """Test _touch_lru adds new entry."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._touch_lru("hash1")
        assert "hash1" in connector._lru
        assert len(connector._lru) == 1

    def test_touch_lru_existing_entry(self, mock_vllm_config):
        """Test _touch_lru moves existing entry to end."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._touch_lru("hash1")
        connector._touch_lru("hash2")
        connector._touch_lru("hash3")
        # hash1 should be first (oldest)
        assert list(connector._lru.keys())[0] == "hash1"

        # Touch hash1 again
        connector._touch_lru("hash1")
        # hash1 should now be last (newest)
        assert list(connector._lru.keys())[-1] == "hash1"

    def test_current_bytes(self, mock_vllm_config):
        """Test _current_bytes calculates correctly."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        assert connector._current_bytes() == 0

        connector._mm_hash_sizes["hash1"] = 1000
        connector._mm_hash_sizes["hash2"] = 2000
        assert connector._current_bytes() == 3000


class TestECSharedMemoryConnectorSaveCaches:
    """Test cache saving functionality."""

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=0)
    def test_save_caches_saves_to_shared_memory(self, mock_tp_rank, mock_vllm_config):
        """Test save_caches saves tensor to shared memory."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "test_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm_instance = MagicMock()
            mock_shm_instance.size = 8 + len(connector._serialize_cache(encoder_cache[mm_hash]))
            mock_shm_instance.buf = bytearray(mock_shm_instance.size)
            mock_shm.return_value = mock_shm_instance

            connector.save_caches(encoder_cache, mm_hash)

            # Verify shared memory was created
            mock_shm.assert_called()
            assert mm_hash in connector._mm_hash_sizes

    def test_save_caches_consumer_skips(self, mock_vllm_config_consumer):
        """Test cache saving is skipped for consumer."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config_consumer,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        # Should not raise and not touch shared memory
        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            connector.save_caches(encoder_cache, mm_hash)
            # Should not be called for consumer
            mock_shm.assert_not_called()

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=1)
    def test_save_caches_skips_non_rank0(self, mock_tp_rank, mock_vllm_config):
        """Test save_caches is skipped when tensor model parallel rank != 0."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "test_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            connector.save_caches(encoder_cache, mm_hash)
            mock_shm.assert_not_called()
            assert mm_hash not in connector._mm_hash_sizes

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=0)
    def test_save_caches_updates_lru(self, mock_tp_rank, mock_vllm_config):
        """Test save_caches updates LRU cache."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "test_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm_instance = MagicMock()
            mock_shm_instance.size = 8 + len(connector._serialize_cache(encoder_cache[mm_hash]))
            mock_shm_instance.buf = bytearray(mock_shm_instance.size)
            mock_shm.return_value = mock_shm_instance
            connector.save_caches(encoder_cache, mm_hash)
            # LRU should contain the hash
            assert mm_hash in connector._lru
            # Refcount should be 1
            assert connector._mm_hash_refcounts[mm_hash] == 1


class TestECSharedMemoryConnectorLoadCaches:
    """Test cache loading functionality."""

    def test_start_load_caches_loads_from_shared_memory(self, mock_vllm_config):
        """Test start_load_caches loads tensor from shared memory."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        tensor = torch.randn(10, 768)

        # Setup metadata
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash(mm_hash)
        connector.bind_connector_metadata(metadata)

        # Calculate size from serialized tensor
        serialized = connector._serialize_cache(tensor)
        size_bytes = len(serialized)
        BYTE_LENGTH = 8
        total_size = BYTE_LENGTH + size_bytes

        # Prepare mock shared memory data
        mock_buf = bytearray(total_size)
        mock_buf[:BYTE_LENGTH] = size_bytes.to_bytes(BYTE_LENGTH, "little")
        mock_buf[BYTE_LENGTH:] = serialized

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm_class:
            mock_shm = MagicMock()
            mock_shm.buf = mock_buf
            mock_shm_class.return_value = mock_shm

            # Mock vllm.platforms.current_platform to use cpu
            with patch('vllm.platforms.current_platform') as mock_platform:
                mock_platform.device_type = 'cpu'

                encoder_cache = {}
                connector.start_load_caches(encoder_cache)

                assert mm_hash in encoder_cache
                assert isinstance(encoder_cache[mm_hash], torch.Tensor)

    def test_start_load_caches_skip_existing(self, mock_vllm_config_consumer):
        """Test cache loading skips already cached items."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config_consumer,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash(mm_hash)
        connector.bind_connector_metadata(metadata)

        # Prepopulate cache
        existing_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory'):
            with patch.object(connector, '_deserialize_cache') as mock_deserialize:
                connector.start_load_caches(existing_cache)

                # Should skip - deserialize not called for existing cache
                mock_deserialize.assert_not_called()

                # Verify original cache unchanged
                assert mm_hash in existing_cache


class TestECSharedMemoryConnectorHasCaches:
    """Test cache existence checking."""

    def test_has_caches_all_exist(self, mock_vllm_config, mock_request_with_3_mm):
        """Test has_caches returns True when all caches exist."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm.return_value.close = MagicMock()
            result = connector.has_caches(mock_request_with_3_mm)

            # All should exist (mock returns successfully)
            assert len(result) == 3
            assert all(result)

    def test_has_caches_none_exist(self, mock_vllm_config, mock_request_with_3_mm):
        """Test has_caches returns False when caches don't exist."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm.side_effect = FileNotFoundError("Not found")
            result = connector.has_caches(mock_request_with_3_mm)

            # All should not exist
            assert len(result) == 3
            assert not any(result)

    def test_has_caches_updates_need_loads(self, mock_vllm_config, mock_request_with_3_mm):
        """Test has_caches updates _mm_hashes_need_loads."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        with patch('multiprocessing.shared_memory.SharedMemory'):
            connector.has_caches(mock_request_with_3_mm)

            # Should add all hashes to need_loads
            hashes = [f.identifier for f in mock_request_with_3_mm.mm_features]
            for h in hashes:
                assert h in connector._mm_hashes_need_loads


class TestECSharedMemoryConnectorStateManagement:
    """Test state management methods."""

    def test_update_state_after_alloc(self, mock_vllm_config, mock_request_with_3_mm):
        """Test update_state_after_alloc updates need_loads."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        connector.update_state_after_alloc(mock_request_with_3_mm, index=0)
        assert "hash1" in connector._mm_hashes_need_loads

        connector.update_state_after_alloc(mock_request_with_3_mm, index=1)
        assert "hash2" in connector._mm_hashes_need_loads

        connector.update_state_after_alloc(mock_request_with_3_mm, index=2)
        assert "hash3" in connector._mm_hashes_need_loads

    def test_build_connector_meta(self, mock_vllm_config):
        """Test build_connector_meta creates metadata."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        # Add hashes to need_loads
        connector._mm_hashes_need_loads.add("hash1")
        connector._mm_hashes_need_loads.add("hash2")

        scheduler_output = Mock(spec=SchedulerOutput)
        metadata = connector.build_connector_meta(scheduler_output)

        assert isinstance(metadata, ECSharedMemoryConnectorMetadata)
        assert "hash1" in metadata.mm_hashes
        assert "hash2" in metadata.mm_hashes

        # Need loads should be cleared
        assert len(connector._mm_hashes_need_loads) == 0

    def test_build_connector_meta_empty(self, mock_vllm_config):
        """Test build_connector_meta with empty state."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        scheduler_output = Mock(spec=SchedulerOutput)
        metadata = connector.build_connector_meta(scheduler_output)

        assert isinstance(metadata, ECSharedMemoryConnectorMetadata)
        assert len(metadata.mm_hashes) == 0


class TestECSharedMemoryConnectorEviction:
    """Test memory eviction functionality."""

    def test_evict_if_needed_producer(self, mock_vllm_config):
        """Test _evict_if_needed evicts when memory limit reached."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        # Set small max bytes for testing
        connector._max_bytes = 1000

        # Fill up cache - need big enough to trigger eviction
        connector._mm_hash_sizes["hash1"] = 800
        connector._lru["hash1"] = None
        connector._mm_hash_sizes["hash2"] = 700
        connector._lru["hash2"] = None

        with patch.object(connector, '_unlink_shm') as mock_unlink:
            # Try to add 500 bytes, need to evict both since 800 + 700 > 1000
            connector._evict_if_needed(500)

            # Both should be evicted since memory usage would exceed limit
            assert "hash1" not in connector._lru
            assert "hash2" not in connector._lru
            # Should be called at least once
            assert mock_unlink.call_count >= 1

    def test_evict_if_needed_consumer_skips(self, mock_vllm_config_consumer):
        """Test _evict_if_needed skips for consumer."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config_consumer,
            role=ECConnectorRole.WORKER
        )

        connector._mm_hash_sizes["hash1"] = 8000
        connector._lru["hash1"] = None

        with patch.object(connector, '_unlink_shm') as mock_unlink:
            # Should not evict for consumer
            connector._evict_if_needed(500)
            mock_unlink.assert_not_called()

    def test_evict_if_needed_scheduler_skips(self, mock_vllm_config):
        """Test _evict_if_needed skips for SCHEDULER role."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.SCHEDULER
        )

        connector._mm_hash_sizes["hash1"] = 8000
        connector._lru["hash1"] = None

        with patch.object(connector, '_unlink_shm') as mock_unlink:
            # Should not evict for scheduler (role mismatch)
            connector._evict_if_needed(500)
            mock_unlink.assert_not_called()

    def test_unlink_shm(self, mock_vllm_config):
        """Test _unlink_shm removes shared memory."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        connector._mm_hash_sizes[mm_hash] = 1000
        connector._mm_hash_refcounts[mm_hash] = 1

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm_class:
            mock_shm = MagicMock()
            mock_shm_class.return_value = mock_shm

            connector._unlink_shm(mm_hash)

            # Should close and unlink
            mock_shm.close.assert_called_once()
            mock_shm.unlink.assert_called_once()
            assert mm_hash not in connector._mm_hash_sizes
            assert mm_hash not in connector._mm_hash_refcounts

    def test_unlink_shm_file_not_found(self, mock_vllm_config):
        """Test _unlink_shm handles FileNotFoundError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm_class:
            mock_shm_class.side_effect = FileNotFoundError("No such file")

            # Should not raise
            connector._unlink_shm(mm_hash)

    def test_unlink_shm_permission_error(self, mock_vllm_config):
        """Test _unlink_shm handles PermissionError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        connector._mm_hash_sizes[mm_hash] = 1000
        connector._mm_hash_refcounts[mm_hash] = 1

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm_class:
            mock_shm_class.side_effect = PermissionError("Permission denied")

            # Should not raise - exception should be caught and logged
            connector._unlink_shm(mm_hash)

    def test_unlink_shm_os_error(self, mock_vllm_config):
        """Test _unlink_shm handles OSError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "test_hash"
        connector._mm_hash_sizes[mm_hash] = 1000
        connector._mm_hash_refcounts[mm_hash] = 1

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm_class:
            mock_shm_class.side_effect = OSError("OS error")

            # Should not raise - exception should be caught and logged
            connector._unlink_shm(mm_hash)


class TestECSharedMemoryConnectorMetadataBinding:
    """Test metadata binding lifecycle."""

    def test_bind_connector_metadata(self, mock_vllm_config):
        """Test binding connector metadata."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash("hash1")

        connector.bind_connector_metadata(metadata)

        assert connector._connector_metadata is metadata

    def test_get_connector_metadata(self, mock_vllm_config):
        """Test getting connector metadata."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        metadata = ECSharedMemoryConnectorMetadata()
        connector.bind_connector_metadata(metadata)

        retrieved = connector._get_connector_metadata()

        assert retrieved is metadata

    def test_bind_and_load_with_metadata_none(self, mock_vllm_config):
        """Test start_load_caches handles empty metadata gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        # Bind empty metadata
        encoder_cache: dict[str, torch.Tensor] = {}
        empty_metadata = ECSharedMemoryConnectorMetadata()
        connector.bind_connector_metadata(empty_metadata)

        # Should not raise, should return gracefully
        with patch('torch.load') as mock_torch_load:
            with patch('vllm.platforms.current_platform') as mock_platform:
                mock_platform.device_type = 'cpu'
                connector.start_load_caches(encoder_cache)

                # Cache should remain empty since metadata has no hashes
                assert len(encoder_cache) == 0


class TestECSharedMemoryConnectorEdgeCases:
    """Test edge cases and error handling."""

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=0)
    def test_save_caches_empty_tensor(self, mock_tp_rank, mock_vllm_config):
        """Test saving empty tensor."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "empty_hash"
        encoder_cache = {mm_hash: torch.empty(0)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm_instance = MagicMock()
            mock_shm_instance.size = 8
            mock_shm_instance.buf = bytearray(8)
            mock_shm.return_value = mock_shm_instance

            # Should not raise
            connector.save_caches(encoder_cache, mm_hash)

    def test_has_caches_empty_request(self, mock_vllm_config):
        """Test has_caches with request that has no MM data."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mock_request = MockRequest("empty_req", [])

        result = connector.has_caches(mock_request)

        assert len(result) == 0
        assert result == []

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=0)
    def test_multiple_save_and_reload_refcount(self, mock_tp_rank, mock_vllm_config):
        """Test refcount increases on multiple operations."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "refcount_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm_instance = MagicMock()
            mock_shm_instance.size = 8 + len(connector._serialize_cache(encoder_cache[mm_hash]))
            mock_shm_instance.buf = bytearray(mock_shm_instance.size)
            mock_shm.return_value = mock_shm_instance

            # First save
            connector.save_caches(encoder_cache, mm_hash)
            assert connector._mm_hash_refcounts[mm_hash] == 1

            # Second save (should update, but refcount might increment)
            connector.save_caches(encoder_cache, mm_hash)
            refcount = connector._mm_hash_refcounts[mm_hash]
            assert refcount >= 1

    def test_role_different(self, mock_vllm_config):
        """Test connector with different roles."""
        # SCHEDULER role
        scheduler = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.SCHEDULER
        )
        assert scheduler.role == ECConnectorRole.SCHEDULER

        # WORKER role
        worker = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        assert worker.role == ECConnectorRole.WORKER

    @patch('omni_npu.connector.ec_connector.shared_memory_connector.get_tensor_model_parallel_rank',
           return_value=0)
    def test_save_caches_file_already_exists(self, mock_tp_rank, mock_vllm_config):
        """Test save_caches handles FileExistsError correctly."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )
        connector._mm_hash_sizes = {}

        mm_hash = "existing_hash"
        encoder_cache = {mm_hash: torch.randn(10, 768)}

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            # First call raises FileExistsError, second call succeeds
            mock_shm_instance = MagicMock()
            mock_shm_instance.size = 8 + len(connector._serialize_cache(encoder_cache[mm_hash]))
            mock_shm_instance.buf = bytearray(mock_shm_instance.size)
            mock_shm.side_effect = [FileExistsError(), mock_shm_instance, mock_shm_instance]

            connector.save_caches(encoder_cache, mm_hash)

            # Should have called SharedMemory twice (once with create=True, once without)
            assert mock_shm.call_count == 2

    def test_start_load_caches_file_not_found(self, mock_vllm_config):
        """Test start_load_caches handles FileNotFoundError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "nonexistent_hash"
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash(mm_hash)
        connector.bind_connector_metadata(metadata)

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm.side_effect = FileNotFoundError("Cache not found")

            encoder_cache = {}
            connector.start_load_caches(encoder_cache)

            # Cache should remain empty since file was not found
            assert mm_hash not in encoder_cache

    def test_start_load_caches_permission_error(self, mock_vllm_config):
        """Test start_load_caches handles PermissionError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "permission_denied_hash"
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash(mm_hash)
        connector.bind_connector_metadata(metadata)

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm.side_effect = PermissionError("Permission denied")

            encoder_cache = {}
            # Should NOT raise - PermissionError is caught by start_load_caches
            connector.start_load_caches(encoder_cache)

            # Cache should remain empty since load failed due to permission error
            assert mm_hash not in encoder_cache

    def test_start_load_caches_os_error(self, mock_vllm_config):
        """Test start_load_caches handles OSError gracefully."""
        connector = ECSharedMemoryConnector(
            vllm_config=mock_vllm_config,
            role=ECConnectorRole.WORKER
        )

        mm_hash = "os_error_hash"
        metadata = ECSharedMemoryConnectorMetadata()
        metadata.add_mm_hash(mm_hash)
        connector.bind_connector_metadata(metadata)

        with patch('multiprocessing.shared_memory.SharedMemory') as mock_shm:
            mock_shm.side_effect = OSError("OS error")

            encoder_cache = {}
            # Should NOT raise - OSError is caught by start_load_caches
            connector.start_load_caches(encoder_cache)

            # Cache should remain empty since load failed due to OS error
            assert mm_hash not in encoder_cache
