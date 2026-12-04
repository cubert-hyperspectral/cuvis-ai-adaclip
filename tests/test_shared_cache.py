"""Coverage for the shared-model-cache redirection and the ``checkpoint_path`` override.

Exercises the CLIP-backbone cache-dir resolution in ``AdaCLIPModel._init_model`` and the
``checkpoint_path`` short-circuit in ``AdaCLIPDetector._ensure_model_loaded`` with the heavy
model construction / weight download stubbed out (no network, no real CLIP backbone).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from conftest import command_line, gated_download_error
from torch import nn

from cuvis_ai_adaclip import adaclip_upstream
from cuvis_ai_adaclip.adaclip_upstream import AdaCLIPModel
from cuvis_ai_adaclip.node import adaclip_node
from cuvis_ai_adaclip.node.adaclip_node import AdaCLIPDetector
from cuvis_ai_adaclip.weights import CLIP_BACKBONE, _shell_quote

pytestmark = pytest.mark.unit


def _patch_clip_builders(monkeypatch, captured: dict) -> None:
    """Stub the upstream OpenCLIP builders so ``_init_model`` runs offline."""

    def fake_create_model_and_transforms(model_name, img_size, pretrained, device, cache_dir):
        captured["cache_dir"] = cache_dir
        preprocess = MagicMock()
        preprocess.transforms = [MagicMock(), MagicMock()]
        return MagicMock(name="clip_model"), MagicMock(), preprocess

    monkeypatch.setattr(
        adaclip_upstream, "create_model_and_transforms", fake_create_model_and_transforms
    )
    monkeypatch.setattr(
        adaclip_upstream,
        "get_model_config",
        lambda backbone: {"embed_dim": 8, "vision_cfg": {"width": 16}},
    )
    # AdaCLIP is wrapped as a submodule; a real nn.Module keeps ._clip_model.to() valid.
    monkeypatch.setattr(adaclip_upstream, "AdaCLIP", lambda **kwargs: nn.Identity())
    from cuvis_ai_core.data.model_weights import ModelWeights

    def fake_materialize(cls, name, dest_dir, **kwargs):
        captured["materialize"] = (name, Path(dest_dir))
        return Path(dest_dir) / "ViT-L-14-336px.pt"

    monkeypatch.setattr(ModelWeights, "materialize", classmethod(fake_materialize))


class TestClipBackboneCacheDir:
    """``AdaCLIPModel`` routes the OpenCLIP backbone through the shared model cache."""

    def test_uses_shared_cache_when_env_set(self, tmp_path: Path, monkeypatch) -> None:
        """$CUVIS_MODEL_CACHE_DIR redirects the CLIP backbone under ``<cache>/clip``."""
        captured: dict = {}
        monkeypatch.setenv("CUVIS_MODEL_CACHE_DIR", str(tmp_path / "mc"))
        _patch_clip_builders(monkeypatch, captured)

        model = AdaCLIPModel(backbone="ViT-L-14-336", image_size=32, device="cpu")
        model._init_model()

        assert captured["cache_dir"] == str(tmp_path / "mc" / "clip")
        assert captured["materialize"] == ("clip_vit_l_14_336", tmp_path / "mc" / "clip")

    def test_defaults_to_the_user_clip_cache_when_env_unset(self, monkeypatch) -> None:
        """Without the env var the mirror file is seeded into OpenCLIP's ~/.cache/clip."""
        captured: dict = {}
        monkeypatch.delenv("CUVIS_MODEL_CACHE_DIR", raising=False)
        _patch_clip_builders(monkeypatch, captured)

        model = AdaCLIPModel(backbone="ViT-L-14-336", image_size=32, device="cpu")
        model._init_model()

        expected = Path.home() / ".cache" / "clip"
        assert captured["cache_dir"] == str(expected)
        assert captured["materialize"] == ("clip_vit_l_14_336", expected)


class TestClipBackboneAccessMessage:
    """A backbone that is not cached names the gate and the command for the backbone alone."""

    def test_missing_backbone_names_the_gate_and_the_backbone_only(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from cuvis_ai_core.data.model_weights import ModelWeights, ModelWeightsMissingError

        cache = tmp_path / "o'brien $HOME" / "hf"
        monkeypatch.setattr(ModelWeights, "default_cache_dir", classmethod(lambda cls: cache))

        def fake_materialize(cls, name, dest_dir, **kwargs):
            raise ModelWeightsMissingError(f"'{name}' is not in the model cache")

        monkeypatch.setattr(ModelWeights, "materialize", classmethod(fake_materialize))

        with pytest.raises(ModelWeightsMissingError, match="gated") as info:
            adaclip_upstream._seed_clip_backbone("ViT-L-14-336", tmp_path / "clip")
        message = str(info.value)
        line = command_line(message, CLIP_BACKBONE)
        assert line.endswith("--force")
        # The head may be another one or a local checkpoint_path; only the backbone is missing.
        assert "--repo-id cubert-gmbh/adaclip" not in message
        assert f"--cache-dir {_shell_quote(str(cache), windows=os.name == 'nt')}" in line

    def test_gated_backbone_names_the_gate_and_the_backbone_only(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from cuvis_ai_core.data.model_weights import (
            ModelDownloadError,
            ModelWeights,
            ModelWeightsMissingError,
        )

        monkeypatch.setattr(
            ModelWeights, "default_cache_dir", classmethod(lambda cls: tmp_path / "hf")
        )
        core_error = gated_download_error("cubert-gmbh/clip")

        def fake_materialize(cls, name, dest_dir, **kwargs):
            raise core_error

        monkeypatch.setattr(ModelWeights, "materialize", classmethod(fake_materialize))

        with pytest.raises(ModelDownloadError, match="gated") as info:
            adaclip_upstream._seed_clip_backbone("ViT-L-14-336", tmp_path / "clip")
        assert not isinstance(info.value, ModelWeightsMissingError)
        assert info.value.__cause__ is core_error
        message = str(info.value)
        assert command_line(message, CLIP_BACKBONE).endswith("--force")
        assert "--repo-id cubert-gmbh/adaclip" not in message


class _StubAdaCLIPModel(nn.Module):
    """Minimal stand-in for ``AdaCLIPModel`` to exercise the node's load path."""

    def load_weights(self, weight_path) -> None:
        self.loaded_path = str(weight_path)

    def get_preprocess(self):
        return MagicMock()


class TestCheckpointPathOverride:
    """``_ensure_model_loaded`` prefers an explicit ``checkpoint_path`` over a download."""

    def test_checkpoint_path_skips_download(self, monkeypatch) -> None:
        """A provided ``checkpoint_path`` loads the local file and never downloads."""
        download = MagicMock()
        monkeypatch.setattr(adaclip_node, "download_weights", download)
        stub = _StubAdaCLIPModel()
        monkeypatch.setattr(adaclip_node, "AdaCLIPModel", lambda **kwargs: stub)

        detector = AdaCLIPDetector(checkpoint_path="/provisioned/adaclip.pth")
        detector._ensure_model_loaded()

        download.assert_not_called()
        assert stub.loaded_path == "/provisioned/adaclip.pth"

    def test_downloads_when_no_checkpoint_path(self, tmp_path: Path, monkeypatch) -> None:
        """Without ``checkpoint_path`` the node falls back to ``download_weights``."""
        weight_file = tmp_path / "pretrained_all.pth"
        download = MagicMock(return_value=weight_file)
        monkeypatch.setattr(adaclip_node, "download_weights", download)
        stub = _StubAdaCLIPModel()
        monkeypatch.setattr(adaclip_node, "AdaCLIPModel", lambda **kwargs: stub)

        detector = AdaCLIPDetector()
        detector._ensure_model_loaded()

        download.assert_called_once_with("pretrained_all")
        assert stub.loaded_path == str(weight_file)
