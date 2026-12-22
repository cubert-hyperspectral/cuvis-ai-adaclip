"""Tests for cuvis_ai_adaclip plugin (AdaCLIP wrapper + node).

These tests mirror the behavior of the AdaCLIP tests in CUVIS.AI but
operate on the plugin package that lives inside the forked AdaCLIP repo.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn

from cuvis_ai_adaclip import (
    ADACLIP_WEIGHTS,
    AdaCLIPDetector,
    AdaCLIPModel,
    download_weights,
    get_weights_dir,
    list_available_weights,
)

# ============================================================================
# Weight Manager Tests
# ============================================================================


class TestWeightManager:
    """Tests for plugin weight download manager."""

    def test_list_available_weights(self) -> None:
        """Test that available weights are listed correctly."""
        weights = list_available_weights()
        assert isinstance(weights, list)
        assert len(weights) >= 3
        assert "pretrained_all" in weights
        assert "pretrained_mvtec_colondb" in weights
        assert "pretrained_visa_clinicdb" in weights

    def test_get_weights_dir_creates_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that weights directory is created if it doesn't exist."""
        # Mock the home directory
        mock_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", lambda: mock_home)

        weights_dir = get_weights_dir()
        assert weights_dir.exists()
        assert "cuvis_ai" in str(weights_dir)
        assert "adaclip" in str(weights_dir)

    def test_adaclip_weights_registry(self) -> None:
        """Test that weight registry has correct structure."""
        for _name, cfg in ADACLIP_WEIGHTS.items():
            assert "registry_name" in cfg
            assert "description" in cfg
            assert "filename" in cfg
            assert cfg["registry_name"].startswith("adaclip_")
            assert cfg["filename"].endswith(".pth")

    def test_download_weights_invalid_name(self) -> None:
        """Test that invalid weight name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown weight"):
            download_weights("invalid_weight_name")


# ============================================================================
# AdaCLIP Detector Node Tests
# ============================================================================


class TestAdaCLIPDetectorNode:
    """Tests for plugin AdaCLIPDetector node."""

    def test_detector_initialization(self) -> None:
        """Test that AdaCLIPDetector initializes with correct parameters."""
        detector = AdaCLIPDetector(
            weight_name="pretrained_all",
            prompt_text="test prompt",
            gaussian_sigma=4.0,
        )

        assert detector.weight_name == "pretrained_all"
        assert detector.prompt_text == "test prompt"
        assert detector.gaussian_sigma == 4.0
        # Verify initialization buffer is registered
        assert "_initialized_flag" in dict(detector.named_buffers())
        assert detector._initialized_flag.item() is False

    def test_detector_port_specs(self) -> None:
        """Test that AdaCLIPDetector has correct port specs."""
        detector = AdaCLIPDetector()

        # Check input specs
        assert "rgb_image" in detector.INPUT_SPECS
        input_spec = detector.INPUT_SPECS["rgb_image"]
        assert input_spec.shape == (-1, -1, -1, 3)

        # Check output specs
        assert "scores" in detector.OUTPUT_SPECS
        assert "anomaly_score" in detector.OUTPUT_SPECS
        assert "per_layer_scores" in detector.OUTPUT_SPECS
        assert "image_score_2ch" in detector.OUTPUT_SPECS
        output_spec = detector.OUTPUT_SPECS["scores"]
        assert output_spec.shape == (-1, -1, -1, 1)

    def test_training_without_aggregation_emits_per_layer_outputs(self) -> None:
        """Training path should expose per-layer maps and 2-channel image scores."""
        detector = AdaCLIPDetector(training_aggregation=False, enable_gradients=True)
        detector.train()
        detector._preprocess = MagicMock(return_value=torch.rand(2, 3, 518, 518))  # type: ignore[assignment]

        class MockModel:
            device = torch.device("cpu")

            def predict(
                self,
                image: torch.Tensor,
                prompt: str = "",
                sigma: float = 4.0,
                aggregation: bool = True,
                enable_gradients: bool = False,
                return_components: bool = False,
            ) -> tuple[list[torch.Tensor], torch.Tensor]:
                b = image.shape[0]
                layer_1 = torch.softmax(torch.rand(b, 2, 8, 8), dim=1)
                layer_2 = torch.softmax(torch.rand(b, 2, 8, 8), dim=1)
                image_score_2ch = torch.softmax(torch.rand(b, 2), dim=1)
                return [layer_1, layer_2], image_score_2ch

        detector._adaclip_model = MockModel()  # type: ignore[assignment]
        detector._ensure_model_loaded = lambda: None  # type: ignore[method-assign]

        rgb = torch.rand(2, 32, 32, 3)
        out = detector.forward(rgb_image=rgb)

        assert out["scores"].shape == (2, 32, 32, 1)
        assert out["per_layer_scores"].shape == (2, 4, 32, 32)
        assert out["image_score_2ch"].shape == (2, 2)
        assert out["anomaly_score"].shape == (2,)

    def test_unfreeze_only_adapters_and_finetune_updates_them(self) -> None:
        """Fine-tuning should update adapter params while backbone stays frozen."""
        detector = AdaCLIPDetector(enable_gradients=True, use_half_precision=False)

        class TinyAdaClip(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.text_prompter = nn.Parameter(torch.tensor([0.1]))
                self.visual_prompter = nn.Parameter(torch.tensor([0.2]))
                self.patch_token_layer = nn.Parameter(torch.tensor([0.3]))
                self.cls_token_layer = nn.Parameter(torch.tensor([0.4]))
                self.dynamic_visual_prompt_generator = nn.Parameter(torch.tensor([0.5]))
                self.dynamic_text_prompt_generator = nn.Parameter(torch.tensor([0.6]))
                self.backbone_weight = nn.Parameter(torch.tensor([1.0]))

        tiny = TinyAdaClip()
        detector._adaclip_model = tiny  # type: ignore[assignment]
        detector._ensure_model_loaded = lambda: None  # type: ignore[method-assign]

        detector.freeze()
        assert all(not p.requires_grad for p in tiny.parameters())

        detector.unfreeze()
        named = dict(tiny.named_parameters())
        adapter_names = [
            "text_prompter",
            "visual_prompter",
            "patch_token_layer",
            "cls_token_layer",
            "dynamic_visual_prompt_generator",
            "dynamic_text_prompt_generator",
        ]
        for n in adapter_names:
            assert named[n].requires_grad
        assert not named["backbone_weight"].requires_grad

        initial = {k: v.detach().clone() for k, v in named.items()}
        opt = torch.optim.SGD([p for p in tiny.parameters() if p.requires_grad], lr=0.1)
        loss = sum((p**2).sum() for p in tiny.parameters() if p.requires_grad)
        loss.backward()
        opt.step()

        for n in adapter_names:
            assert not torch.allclose(named[n].detach(), initial[n])
        assert torch.allclose(named["backbone_weight"].detach(), initial["backbone_weight"])

    def test_detector_serialization(self) -> None:
        """Test that AdaCLIPDetector can be serialized via hparams."""
        detector = AdaCLIPDetector(
            weight_name="pretrained_all",
            prompt_text="my prompt",
            gaussian_sigma=2.0,
        )

        # Check hparams directly (as per serialization guide - avoid custom serialize())
        assert detector.hparams["weight_name"] == "pretrained_all"
        assert detector.hparams["prompt_text"] == "my prompt"
        assert detector.hparams["gaussian_sigma"] == 2.0

    def test_detector_preprocess_handles_float32_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that AdaCLIPDetector handles float32 RGB inputs (0-1 range)."""
        detector = AdaCLIPDetector()

        # Mock preprocessing and model to avoid downloading weights
        mock_preprocess = lambda pil: torch.rand(3, 518, 518)  # noqa: E731
        detector._preprocess = mock_preprocess  # type: ignore[assignment]

        class MockModel:
            device = torch.device("cpu")

            def predict(
                self,
                image: torch.Tensor,
                prompt: str = "",
                sigma: float = 4.0,
                aggregation: bool = True,
                enable_gradients: bool = False,  # NEW, default False
                return_components: bool = False,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return torch.rand(1, 32, 32), torch.tensor([0.5])

        detector._adaclip_model = MockModel()  # type: ignore[assignment]

        # Float32 input in 0-1 range
        rgb_float = torch.rand(1, 64, 64, 3, dtype=torch.float32)
        result = detector.forward(rgb_image=rgb_float)
        assert "scores" in result
        assert "anomaly_score" in result

    def test_detector_preprocess_handles_uint8_input(self) -> None:
        """Test that AdaCLIPDetector handles uint8 RGB inputs (0-255 range)."""
        detector = AdaCLIPDetector()

        # Mock preprocessing and model to avoid downloading weights
        detector._preprocess = MagicMock(return_value=torch.rand(1, 3, 518, 518))  # type: ignore[assignment]

        mock_model = MagicMock()
        mock_model.device = torch.device("cpu")
        mock_model.predict.return_value = (
            torch.rand(1, 32, 32),
            torch.tensor([0.5]),
        )
        detector._adaclip_model = mock_model  # type: ignore[assignment]

        # Uint8 input in 0-255 range
        rgb_uint8 = torch.randint(0, 256, (1, 64, 64, 3), dtype=torch.uint8)
        result = detector.forward(rgb_image=rgb_uint8)
        assert "scores" in result
        assert "anomaly_score" in result

    def test_detector_outputs_on_model_device(self) -> None:
        """Test that AdaCLIPDetector returns outputs on the model's device.

        Device placement is handled by the pipeline.to() of CUVIS.AI; the node should not
        move outputs to match the input device.
        """
        detector = AdaCLIPDetector()

        # Mock the model to avoid downloading weights
        mock_model = MagicMock()
        mock_model.device = torch.device("cpu")
        mock_model.predict.return_value = (
            torch.rand(1, 32, 32, device="cpu"),
            torch.tensor([0.5], device="cpu"),
        )
        detector._adaclip_model = mock_model  # type: ignore[assignment]
        detector._preprocess = MagicMock(return_value=torch.rand(1, 3, 518, 518))  # type: ignore[assignment]

        # Input on CPU
        rgb_input = torch.rand(1, 64, 64, 3, dtype=torch.float32)
        result = detector.forward(rgb_image=rgb_input)

        # Outputs should be on the model's device
        assert result["scores"].device.type == "cpu"
        assert result["anomaly_score"].device.type == "cpu"


# ============================================================================
# Core Model Wrapper Tests
# ============================================================================


class TestAdaCLIPModelWrapper:
    """Tests for AdaCLIPModel wrapper class in the plugin."""

    def test_adaclip_model_initialization(self) -> None:
        """Test AdaCLIPModel initialization (without loading weights)."""
        model = AdaCLIPModel(
            backbone="ViT-L-14-336",
            image_size=518,
            prompting_depth=4,
            prompting_length=5,
        )

        assert model.backbone == "ViT-L-14-336"
        assert model.image_size == 518
        assert model._clip_model is None  # Lazy initialization


# ============================================================================
# Integration Tests with CUVIS.AI pipeline
# ============================================================================


class TestIntegrationWithCuvisAI:
    """Integration tests for AdaCLIPDetector with CUVIS.AI pipeline components."""

    def test_band_selector_to_detector_pipeline(self) -> None:
        """Test a simple FixedWavelengthSelector -> AdaCLIPDetector pipeline wiring.

        Uses CuvisPipeline (current CUVIS.AI API) instead of the legacy CuvisCanvas.
        """
        try:
            from cuvis_ai.node import FixedWavelengthSelector
            from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
        except Exception as exc:  # pragma: no cover - optional dependency
            pytest.skip(f"CUVIS.AI integration not available: {exc}")

        pipeline = CuvisPipeline("test_band_to_adaclip_plugin")

        selector = FixedWavelengthSelector()
        detector = AdaCLIPDetector()

        # This should not raise any errors; just check PortSpec compatibility.
        pipeline.connect(
            (selector.outputs.rgb_image, detector.inputs.rgb_image),
        )

        # Check that nodes are in the pipeline graph
        assert len(list(pipeline._graph.nodes())) == 2

    def test_canvas_with_baseline_strategy(self) -> None:
        """Test pipeline setup with baseline band selector and plugin AdaCLIPDetector."""
        try:
            from cuvis_ai.node import FixedWavelengthSelector
            from cuvis_ai.node.data import LentilsAnomalyDataNode
            from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
        except Exception as exc:  # pragma: no cover - optional dependency
            pytest.skip(f"CUVIS.AI integration not available: {exc}")

        pipeline = CuvisPipeline("test_baseline_adaclip_plugin")
        data_node = LentilsAnomalyDataNode(
            normal_class_ids=[0, 1],
            wavelengths=np.linspace(400, 900, 50),
        )
        band_selector = FixedWavelengthSelector()
        detector = AdaCLIPDetector()

        pipeline.connect(
            (data_node.outputs.cube, band_selector.inputs.cube),
            (data_node.outputs.wavelengths, band_selector.inputs.wavelengths),
            (band_selector.outputs.rgb_image, detector.inputs.rgb_image),
        )

        assert len(list(pipeline._graph.nodes())) == 3
