"""Unit tests for omni_npu.vllm_patches.patches.models.kimi.kimi_k25 module."""

import types

import pytest
import torch
from PIL import Image

from omni_npu.vllm_patches.patches.models.kimi.kimi_k25 import (
    KimiK25Config,
    KimiK25DataParser,
    KimiK25DummyInputsBuilder,
    KimiK25ForConditionalGeneration,
    KimiK25MultiModalProcessor,
    KimiK25ProcessingInfo,
    MoonshotKimiVAutoProcessor,
    VisionChunk,
    VisionChunkImage,
    VisionChunkProcessorItems,
    VisionChunkVideo,
    _to_media_tokens_input,
)
from omni_npu.vllm_patches.patches.models.kimi.kimi_k25_vit import KimiK25VisionConfig
import omni_npu.vllm_patches.patches.models.kimi.kimi_k25 as kimi_mod


# ── VisionChunk type tests ─────────────────────────────────────────────────


class TestVisionChunkTypes:

    def test_vision_chunk_image_fields(self):
        sentinel = object()
        chunk = VisionChunkImage(image=sentinel)
        assert chunk.type == "image"
        assert chunk.image is sentinel

    def test_vision_chunk_video_fields(self):
        frames = [object(), object()]
        chunk = VisionChunkVideo(video_chunk=frames)
        assert chunk.type == "video_chunk"
        assert chunk.video_chunk is frames


class TestVisionChunkProcessorItems:

    def test_none_data_wraps_as_single_none(self):
        items = VisionChunkProcessorItems(None)
        assert len(items) == 1
        assert items[0] is None

    def test_list_data_preserved(self):
        img = VisionChunkImage(image=object())
        vid = VisionChunkVideo(video_chunk=[object()])
        items = VisionChunkProcessorItems([img, vid])
        assert len(items) == 2
        assert items[0] is img
        assert items[1] is vid


# ── _to_media_tokens_input tests ──────────────────────────────────────────


class TestToMediaTokensInput:

    def test_image_chunk_conversion(self):
        sentinel = object()
        chunk = VisionChunkImage(image=sentinel)
        result = _to_media_tokens_input(chunk)
        assert result == {"type": "image", "image": sentinel}

    def test_video_chunk_conversion(self):
        frames = [object(), object()]
        chunk = VisionChunkVideo(video_chunk=frames)
        result = _to_media_tokens_input(chunk)
        assert result == {"type": "video_chunk", "video_chunk": frames}

    def test_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Unsupported vision chunk type"):
            _to_media_tokens_input("not_a_chunk")


# ── KimiK25VisionConfig tests ────────────────────────────────────────────


class TestKimiK25VisionConfig:

    def test_defaults(self):
        cfg = KimiK25VisionConfig()
        assert cfg.model_type == "kimi_k25_vision"
        assert cfg.patch_size == 14
        assert cfg.num_attention_heads == 16
        assert cfg.num_hidden_layers == 27
        assert cfg.hidden_size == 1152
        assert cfg.intermediate_size == 4304
        assert cfg.merge_kernel_size == (2, 2)
        assert cfg.mm_hidden_size == cfg.hidden_size

    def test_custom_values(self):
        cfg = KimiK25VisionConfig(
            patch_size=16,
            hidden_size=768,
            mm_hidden_size=4096,
        )
        assert cfg.patch_size == 16
        assert cfg.hidden_size == 768
        assert cfg.mm_hidden_size == 4096


# ── KimiK25Config tests ──────────────────────────────────────────────────


class TestKimiK25Config:

    def test_defaults(self):
        cfg = KimiK25Config()
        assert cfg.model_type == "kimi_k25"
        assert cfg.media_placeholder_token_id == 163605
        assert isinstance(cfg.vision_config, KimiK25VisionConfig)
        assert cfg.ignore_index == -100
        assert cfg.use_unified_vision_chunk is False

    def test_use_unified_vision_chunk_explicit_false(self):
        cfg = KimiK25Config(use_unified_vision_chunk=False)
        assert cfg.use_unified_vision_chunk is False

    def test_dict_vision_config(self):
        cfg = KimiK25Config(vision_config={"patch_size": 16, "hidden_size": 768})
        assert isinstance(cfg.vision_config, KimiK25VisionConfig)
        assert cfg.vision_config.patch_size == 16
        assert cfg.vision_config.hidden_size == 768

    def test_dict_text_config(self):
        cfg = KimiK25Config(text_config={"hidden_size": 2048})
        assert cfg.text_config.hidden_size == 2048

    def test_hidden_size_property(self):
        cfg = KimiK25Config(text_config={"hidden_size": 4096})
        assert cfg.hidden_size == 4096

    def test_vocab_size_property(self):
        cfg = KimiK25Config(text_config={"vocab_size": 32000})
        assert cfg.vocab_size == 32000

    def test_mm_hidden_size_auto_set_from_text_config(self):
        """When vision mm_hidden_size equals vision hidden_size, it should
        be replaced by text_config.hidden_size."""
        cfg = KimiK25Config(
            vision_config={"hidden_size": 1152},
            text_config={"hidden_size": 7168},
        )
        assert cfg.vision_config.mm_hidden_size == 7168

    def test_quantization_config_propagated(self):
        cfg = KimiK25Config(
            text_config={"quantization_config": {"quant_method": "awq"}},
        )
        assert cfg.quantization_config == {"quant_method": "awq"}


# ── KimiK25DataParser tests ──────────────────────────────────────────────


class TestKimiK25DataParser:

    def test_subparsers_includes_vision_chunk(self):
        parser = KimiK25DataParser()
        subparsers = parser._get_subparsers()
        assert "vision_chunk" in subparsers
        # Standard modalities should still exist
        assert "image" in subparsers
        assert "video" in subparsers
        assert "audio" in subparsers

    def test_parse_vision_chunk_none_returns_items_with_none(self):
        parser = KimiK25DataParser()
        result = parser._parse_vision_chunk_data(None)
        assert isinstance(result, VisionChunkProcessorItems)
        assert len(result) == 1

    def test_parse_vision_chunk_empty_returns_none(self):
        parser = KimiK25DataParser()
        result = parser._parse_vision_chunk_data([])
        assert result is None

    def test_parse_vision_chunk_single_item_wrapped_in_list(self):
        parser = KimiK25DataParser()
        chunk = VisionChunkImage(image=object())
        result = parser._parse_vision_chunk_data(chunk)
        assert isinstance(result, VisionChunkProcessorItems)
        assert len(result) == 1
        assert result[0] is chunk

    def test_parse_vision_chunk_list_filters_none(self):
        parser = KimiK25DataParser()
        img = VisionChunkImage(image=object())
        result = parser._parse_vision_chunk_data([img, None, img])
        assert isinstance(result, VisionChunkProcessorItems)
        assert len(result) == 2

    def test_parse_mm_data_with_vision_chunk(self):
        parser = KimiK25DataParser()
        img = VisionChunkImage(image=object())
        mm_data = {"vision_chunk": [img]}
        items = parser.parse_mm_data(mm_data)
        assert "vision_chunk" in items

    def test_parse_vision_chunk_list_all_none(self):
        parser = KimiK25DataParser()
        result = parser._parse_vision_chunk_data([None, None])
        assert isinstance(result, VisionChunkProcessorItems)
        assert len(result) == 0


# ── KimiK25ForConditionalGeneration.get_placeholder_str tests ─────────────


class TestGetPlaceholderStr:

    def test_image_modality(self):
        result = KimiK25ForConditionalGeneration.get_placeholder_str("image", 0)
        assert result == "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"

    def test_video_modality(self):
        result = KimiK25ForConditionalGeneration.get_placeholder_str("video", 0)
        assert result == "<|kimi_k25_video_placeholder|>"

    def test_unsupported_modality_raises(self):
        with pytest.raises(ValueError, match="Unsupported modality"):
            KimiK25ForConditionalGeneration.get_placeholder_str("text", 0)

    def test_vision_chunk_modality_raises(self):
        """vision_chunk is not handled by get_placeholder_str (matching 0.16.0)."""
        with pytest.raises(ValueError, match="Unsupported modality"):
            KimiK25ForConditionalGeneration.get_placeholder_str("vision_chunk", 0)


class TestMoonshotKimiVAutoProcessor:

    class _DummyTokenizer:
        def encode(self, text):
            return [10, 11, 12] if text == "abc" else [1, 99, 2, 99, 3]

    class _DummyMediaProcessor:
        def preprocess(self, processor_vision_chunks):
            _ = processor_vision_chunks
            return {
                "pixel_values": torch.randn(2, 3, 2, 2),
                "grid_thws": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.int32),
            }

        def media_tokens_calculator(self, chunk):
            return 2 if chunk["type"] == "image" else 3

    def _patch_processor_mixin_init(self, monkeypatch):
        monkeypatch.setattr(
            kimi_mod.ProcessorMixin,
            "__init__",
            lambda self, tokenizer=None, **kwargs: setattr(self, "tokenizer", tokenizer),
        )

    def test_init_requires_media_token_id(self, monkeypatch):
        self._patch_processor_mixin_init(monkeypatch)
        with pytest.raises(AssertionError):
            MoonshotKimiVAutoProcessor(
                media_processor=self._DummyMediaProcessor(),
                tokenizer=self._DummyTokenizer(),
                media_token_id=None,
            )

    def test_call_without_vision_chunks(self, monkeypatch):
        self._patch_processor_mixin_init(monkeypatch)
        proc = MoonshotKimiVAutoProcessor(
            media_processor=self._DummyMediaProcessor(),
            tokenizer=self._DummyTokenizer(),
            media_token_id=99,
        )
        out = proc(vision_chunks=None, text="abc")
        assert out["input_ids"].shape == (1, 3)
        assert "pixel_values" not in out

    def test_call_expands_media_placeholders(self, monkeypatch):
        self._patch_processor_mixin_init(monkeypatch)
        proc = MoonshotKimiVAutoProcessor(
            media_processor=self._DummyMediaProcessor(),
            tokenizer=self._DummyTokenizer(),
            media_token_id=99,
        )
        chunks = [
            VisionChunkImage(image=Image.new("RGB", (2, 2))),
            VisionChunkVideo(video_chunk=[Image.new("RGB", (2, 2))]),
        ]
        out = proc(vision_chunks=chunks, text=[1, 99, 2, 99, 3])
        # image -> 2 tokens, video_chunk -> 3 tokens
        assert torch.equal(out["input_ids"], torch.tensor([[1, 99, 99, 2, 99, 99, 99, 3]]))
        assert "pixel_values" in out and "grid_thws" in out


class TestKimiK25ForConditionalGenerationMethods:

    def _make_model_stub(self):
        model = object.__new__(KimiK25ForConditionalGeneration)
        torch.nn.Module.__init__(model)
        param = torch.nn.Parameter(torch.empty(1, dtype=torch.float16))
        model.vision_tower = types.SimpleNamespace(parameters=lambda: iter([param]))
        model.mm_projector = object()
        model.use_data_parallel = False
        return model

    def test_parse_and_validate_media_input_returns_none_without_pixel_values(self):
        model = self._make_model_stub()
        assert model._parse_and_validate_media_input(grid_thws=torch.tensor([[1, 1, 1]])) is None

    def test_parse_and_validate_media_input_reshape_and_cast(self):
        model = self._make_model_stub()
        pixel_values = torch.randn(1, 2, 3, 2, 2, dtype=torch.float32)
        grid_thws = torch.tensor([[[1, 1, 2]]], dtype=torch.int32)
        out = model._parse_and_validate_media_input(
            pixel_values=pixel_values,
            grid_thws=grid_thws,
        )
        assert out is not None
        assert out["pixel_values"].shape == (2, 3, 2, 2)
        assert out["pixel_values"].dtype == torch.float16
        assert out["grid_thws"].shape == (1, 3)

    def test_parse_and_validate_media_input_grid_type_raises(self):
        model = self._make_model_stub()
        with pytest.raises(AssertionError, match="expect grid_thws to be a tensor"):
            model._parse_and_validate_media_input(
                pixel_values=torch.randn(2, 3, 2, 2),
                grid_thws=[[1, 1, 1]],
            )

    def test_parse_and_validate_media_input_grid_shape_raises(self):
        model = self._make_model_stub()
        with pytest.raises(AssertionError, match="unexpected shape for grid_thws"):
            model._parse_and_validate_media_input(
                pixel_values=torch.randn(2, 3, 2, 2),
                grid_thws=torch.ones(2, 2, dtype=torch.int32),
            )

    def test_process_media_input_calls_vision_tower_forward(self, monkeypatch):
        model = self._make_model_stub()
        sentinel = [torch.randn(1, 4)]
        monkeypatch.setattr(kimi_mod, "vision_tower_forward", lambda *args, **kwargs: sentinel)
        out = model._process_media_input(
            {
                "pixel_values": torch.randn(2, 3, 2, 2),
                "grid_thws": torch.tensor([[1, 1, 2]], dtype=torch.int32),
            }
        )
        assert out is sentinel

    def test_embed_multimodal_none_and_non_none_paths(self, monkeypatch):
        model = self._make_model_stub()
        monkeypatch.setattr(model, "_parse_and_validate_media_input", lambda **kwargs: None)
        assert model.embed_multimodal(pixel_values=torch.randn(1, 3, 2, 2)) is None

        media_input = {"pixel_values": torch.randn(1, 3, 2, 2), "grid_thws": torch.tensor([[1, 1, 1]])}
        monkeypatch.setattr(model, "_parse_and_validate_media_input", lambda **kwargs: media_input)
        monkeypatch.setattr(model, "_process_media_input", lambda x: [torch.ones(1, 2)])
        out = model.embed_multimodal(pixel_values=torch.randn(1, 3, 2, 2))
        assert isinstance(out, list) and out[0].shape == (1, 2)

    def test_forward_compute_logits_and_get_language_model(self):
        class DummyLM:
            def __init__(self):
                self.kwargs = None

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return torch.tensor([[1.0]])

            def compute_logits(self, hidden_states):
                return hidden_states + 2

        model = object.__new__(KimiK25ForConditionalGeneration)
        lm = DummyLM()
        model.language_model = lm

        hidden_states = model.forward(
            input_ids=torch.tensor([[1, 2]]),
            positions=torch.tensor([[0, 1]]),
            intermediate_tensors=object(),
            inputs_embeds=torch.randn(1, 2, 3),
        )
        assert torch.equal(hidden_states, torch.tensor([[1.0]]))
        assert lm.kwargs["inputs_embeds"] is None
        assert model.get_language_model() is lm
        assert torch.equal(model.compute_logits(hidden_states), torch.tensor([[3.0]]))

    def test_parse_and_validate_media_input_list_pixel_values(self):
        model = self._make_model_stub()
        out = model._parse_and_validate_media_input(
            pixel_values=[torch.randn(1, 3, 2, 2), torch.randn(2, 3, 2, 2)],
            grid_thws=torch.tensor([[1, 1, 3]], dtype=torch.int32),
        )
        assert out is not None
        assert out["pixel_values"].shape == (3, 3, 2, 2)

    def test_forward_keeps_inputs_embeds_when_no_intermediate(self):
        class DummyLM:
            def __init__(self):
                self.kwargs = None

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return torch.tensor([[2.0]])

        model = object.__new__(KimiK25ForConditionalGeneration)
        lm = DummyLM()
        model.language_model = lm
        embeds = torch.randn(1, 2, 3)
        _ = model.forward(
            input_ids=torch.tensor([[1, 2]]),
            positions=torch.tensor([[0, 1]]),
            intermediate_tensors=None,
            inputs_embeds=embeds,
        )
        assert lm.kwargs["inputs_embeds"] is embeds

    def test_load_weights_uses_auto_weights_loader(self, monkeypatch):
        model = object.__new__(KimiK25ForConditionalGeneration)
        captured = {}

        class DummyLoader:
            def __init__(self, m):
                captured["model"] = m

            def load_weights(self, weights, mapper):
                captured["weights"] = list(weights)
                captured["mapper"] = mapper
                return "ok"

        monkeypatch.setattr(kimi_mod, "AutoWeightsLoader", DummyLoader)
        weights = [("x", torch.tensor([1]))]
        ret = model.load_weights(weights)
        assert ret == "ok"
        assert captured["model"] is model
        assert captured["weights"][0][0] == "x"
        assert captured["mapper"] is model.hf_to_vllm_mapper


class TestKimiK25ProcessingAndBuilder:

    def test_processing_info_accessors(self):
        info = object.__new__(KimiK25ProcessingInfo)
        info.hf_processor = object()
        info.ctx = types.SimpleNamespace(get_hf_config=lambda cls: ("cfg", cls))
        assert info.get_hf_processor() is info.hf_processor
        assert info.get_hf_config()[0] == "cfg"
        assert info.get_supported_mm_limits() == {"vision_chunk": None}

    def test_dummy_inputs_builder_text_and_mm_data(self):
        builder = object.__new__(KimiK25DummyInputsBuilder)
        builder.frame_per_chunk = 2
        builder.info = types.SimpleNamespace(
            media_tokens_calculator=lambda chunk: 5 if chunk["type"] == "video_chunk" else 3
        )
        builder._get_dummy_images = lambda height, width, num_images: [
            Image.new("RGB", (2, 2)) for _ in range(num_images)
        ]

        assert builder.get_dummy_text({"vision_chunk": 2}) == "<|media_pad|><|media_pad|>"
        items = builder.get_dummy_mm_items()
        assert len(items) == 1
        assert isinstance(items[0], VisionChunkVideo)

        mm_data = builder.get_dummy_mm_data(seq_len=8, mm_counts={"vision_chunk": 1})
        assert "vision_chunk" in mm_data
        assert len(mm_data["vision_chunk"]) == 1

    def test_dummy_inputs_builder_prefers_image_when_video_shorter(self):
        builder = object.__new__(KimiK25DummyInputsBuilder)
        builder.frame_per_chunk = 2
        builder.info = types.SimpleNamespace(
            media_tokens_calculator=lambda chunk: 1 if chunk["type"] == "video_chunk" else 2
        )
        builder._get_dummy_images = lambda height, width, num_images: [
            Image.new("RGB", (2, 2)) for _ in range(num_images)
        ]
        items = builder.get_dummy_mm_items()
        assert len(items) == 1
        assert isinstance(items[0], VisionChunkImage)


class TestApplyAclgraphSinklenPatch:

    def test_idempotent_when_already_applied(self):
        """When flag is True, a second call should be a no-op."""
        kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = True
        before = kimi_mod.ACLGraphWrapper.__call__
        kimi_mod._apply_kimi_k25_aclgraph_sinklen_patch()
        assert kimi_mod.ACLGraphWrapper.__call__ is before

    def test_patched_call_sets_and_cleans_sink_len(self, monkeypatch):
        """Patched __call__ sets sink_len=0 on decode objects and cleans up."""
        saved_call = kimi_mod.ACLGraphWrapper.__call__
        was_applied = getattr(kimi_mod.ACLGraphWrapper, "_kimi_k25_sinklen_patch_applied", False)
        try:
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = False

            observed = []

            def mock_original(self, *a, **kw):
                fc = kimi_mod.get_forward_context()
                for meta in fc.attn_metadata.values():
                    observed.append(getattr(meta.decode, "sink_len", "MISSING"))
                return "ok"

            kimi_mod.ACLGraphWrapper.__call__ = mock_original
            kimi_mod._apply_kimi_k25_aclgraph_sinklen_patch()

            decode_obj = types.SimpleNamespace()
            meta_dict = {"layer.attn": types.SimpleNamespace(decode=decode_obj)}
            fc = types.SimpleNamespace(attn_metadata=meta_dict)
            monkeypatch.setattr(kimi_mod, "get_forward_context", lambda: fc)

            wrapper = object.__new__(kimi_mod.ACLGraphWrapper)
            result = kimi_mod.ACLGraphWrapper.__call__(wrapper)

            assert result == "ok"
            assert observed == [0]
            assert not hasattr(decode_obj, "sink_len")
        finally:
            kimi_mod.ACLGraphWrapper.__call__ = saved_call
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = was_applied

    def test_skips_decode_with_existing_sink_len(self, monkeypatch):
        """Decode objects that already have sink_len are not touched."""
        saved_call = kimi_mod.ACLGraphWrapper.__call__
        was_applied = getattr(kimi_mod.ACLGraphWrapper, "_kimi_k25_sinklen_patch_applied", False)
        try:
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = False
            kimi_mod.ACLGraphWrapper.__call__ = lambda self, *a, **kw: None
            kimi_mod._apply_kimi_k25_aclgraph_sinklen_patch()

            decode_obj = types.SimpleNamespace(sink_len=42)
            meta_dict = {"layer.attn": types.SimpleNamespace(decode=decode_obj)}
            fc = types.SimpleNamespace(attn_metadata=meta_dict)
            monkeypatch.setattr(kimi_mod, "get_forward_context", lambda: fc)

            wrapper = object.__new__(kimi_mod.ACLGraphWrapper)
            kimi_mod.ACLGraphWrapper.__call__(wrapper)
            assert decode_obj.sink_len == 42
        finally:
            kimi_mod.ACLGraphWrapper.__call__ = saved_call
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = was_applied

    def test_handles_none_attn_metadata(self, monkeypatch):
        """When attn_metadata is None, no patching of decode is needed."""
        saved_call = kimi_mod.ACLGraphWrapper.__call__
        was_applied = getattr(kimi_mod.ACLGraphWrapper, "_kimi_k25_sinklen_patch_applied", False)
        try:
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = False

            called = []
            kimi_mod.ACLGraphWrapper.__call__ = lambda self, *a, **kw: called.append(True)
            kimi_mod._apply_kimi_k25_aclgraph_sinklen_patch()

            fc = types.SimpleNamespace(attn_metadata=None)
            monkeypatch.setattr(kimi_mod, "get_forward_context", lambda: fc)

            wrapper = object.__new__(kimi_mod.ACLGraphWrapper)
            kimi_mod.ACLGraphWrapper.__call__(wrapper)
            assert len(called) == 1
        finally:
            kimi_mod.ACLGraphWrapper.__call__ = saved_call
            kimi_mod.ACLGraphWrapper._kimi_k25_sinklen_patch_applied = was_applied


class TestSplitVideoChunks:

    def test_delegates_to_media_processor(self):
        proc = object.__new__(KimiK25MultiModalProcessor)
        sentinel = ["chunk1", "chunk2"]
        proc.info = types.SimpleNamespace(
            media_processor=types.SimpleNamespace(split_video_chunks=lambda v: sentinel)
        )
        assert proc.split_video_chunks("some_video") is sentinel


class TestKimiK25MultiModalProcessor:

    def _make_processor(self):
        proc = object.__new__(KimiK25MultiModalProcessor)
        proc.info = types.SimpleNamespace(
            get_hf_config=lambda: types.SimpleNamespace(media_placeholder_token_id=99),
            media_tokens_calculator=lambda chunk: 2 if chunk["type"] == "image" else 3,
        )
        return proc

    def test_get_data_parser_returns_kimi_parser(self):
        proc = self._make_processor()
        assert isinstance(proc._get_data_parser(), KimiK25DataParser)

    def test_get_mm_fields_config_contains_required_keys(self):
        proc = self._make_processor()
        cfg = proc._get_mm_fields_config(
            hf_inputs={"grid_thws": torch.tensor([[1, 2, 3]], dtype=torch.int32)},
            hf_processor_mm_kwargs={},
        )
        assert "pixel_values" in cfg
        assert "grid_thws" in cfg

    def test_get_prompt_updates_replacement(self):
        proc = self._make_processor()
        mm_items = types.SimpleNamespace(
            get_items=lambda modality, classes: VisionChunkProcessorItems(
                [VisionChunkImage(image=Image.new("RGB", (2, 2)))]
            )
        )
        updates = proc._get_prompt_updates(
            mm_items=mm_items,
            hf_processor_mm_kwargs={},
            out_mm_kwargs={},
        )
        assert len(updates) == 1
        replacement = updates[0].replacement(0)
        assert replacement == [99, 99]
