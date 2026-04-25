import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from omni_npu.v1.models.pangu import pangu_ultra_moe as ultra_mod


class TestPanguUltraMoeDecoderLayer(unittest.TestCase):
    @staticmethod
    def _base_cfg(**kwargs):
        cfg = SimpleNamespace(
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=64,
            hidden_act="silu",
            rms_norm_eps=1e-5,
            num_hidden_layers=2,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            kv_lora_rank=4,
            use_mhc=True,
            mhc_num_stream=2,
            first_k_dense_replace=99,
            max_position_embeddings=8192,
        )
        for key, value in kwargs.items():
            setattr(cfg, key, value)
        return cfg

    @staticmethod
    def _vllm_cfg(cfg):
        return SimpleNamespace(
            model_config=SimpleNamespace(hf_config=cfg),
            cache_config=None,
            quant_config=None,
            parallel_config=SimpleNamespace(),
        )

    @patch.object(ultra_mod, "NPUmHCRL")
    @patch.object(ultra_mod, "OpenPanguMLP")
    @patch.object(ultra_mod, "RMSNorm")
    @patch.object(ultra_mod, "NPUDeepseekMLAAttention")
    @patch.object(ultra_mod, "get_tp_group")
    def test_init_use_mhc_enabled_when_not_mtp(
        self, mock_get_tp, mock_attn, mock_norm, mock_mlp, mock_mhc
    ):
        mock_get_tp.return_value = SimpleNamespace(device_group=None)
        mock_attn.return_value = nn.Identity()
        mock_norm.side_effect = lambda *args, **kwargs: nn.Identity()
        mock_mlp.return_value = nn.Identity()
        mock_mhc.return_value = nn.Identity()

        cfg = self._base_cfg(num_hidden_layers=2, use_mhc=True)
        layer = ultra_mod.OpenPanguDecoderLayer(
            config=cfg,
            prefix="model.layers.0",
            vllm_config=self._vllm_cfg(cfg),
        )

        self.assertFalse(layer.is_mtp_layer)
        self.assertTrue(layer.use_mhc)
        self.assertEqual(mock_mhc.call_count, 2)

    @patch.object(ultra_mod, "NPUmHCRL")
    @patch.object(ultra_mod, "OpenPanguMLP")
    @patch.object(ultra_mod, "RMSNorm")
    @patch.object(ultra_mod, "NPUDeepseekMLAAttention")
    @patch.object(ultra_mod, "get_tp_group")
    def test_init_use_mhc_disabled_for_mtp_layer(
        self, mock_get_tp, mock_attn, mock_norm, mock_mlp, mock_mhc
    ):
        mock_get_tp.return_value = SimpleNamespace(device_group=None)
        mock_attn.return_value = nn.Identity()
        mock_norm.side_effect = lambda *args, **kwargs: nn.Identity()
        mock_mlp.return_value = nn.Identity()
        mock_mhc.return_value = nn.Identity()

        cfg = self._base_cfg(num_hidden_layers=2, use_mhc=True)
        layer = ultra_mod.OpenPanguDecoderLayer(
            config=cfg,
            prefix="model.layers.2",
            vllm_config=self._vllm_cfg(cfg),
        )

        self.assertTrue(layer.is_mtp_layer)
        self.assertFalse(layer.use_mhc)
        mock_mhc.assert_not_called()
