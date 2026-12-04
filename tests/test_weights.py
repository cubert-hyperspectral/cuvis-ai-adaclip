"""Tests for the weight manager (cuvis_ai_adaclip/weights.py).

The heads are resolved through cuvis-ai-core's weight registry; core is stubbed, so
nothing touches the network or the Hugging Face cache.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest
from cuvis_ai_core.data.model_weights import (
    ModelDownloadError,
    ModelWeights,
    ModelWeightsMissingError,
)
from huggingface_hub.errors import GatedRepoError

from cuvis_ai_adaclip.weights import (
    ADACLIP_WEIGHTS,
    CLIP_BACKBONE,
    WEIGHTS,
    _shell_quote,
    download_weights,
    get_local_weight_path,
    get_weights_dir,
    list_available_weights,
)

pytestmark = pytest.mark.unit


def _stub_resolve(monkeypatch, result: Path | None = None, error: Exception | None = None):
    calls: list[tuple[str, dict]] = []

    def fake(cls, name, **kwargs):
        calls.append((name, kwargs))
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(ModelWeights, "resolve", classmethod(fake))
    return calls


class TestRegistry:
    """The weight table maps the upstream Drive filenames to core registry names."""

    def test_keys_are_the_upstream_filenames(self) -> None:
        for name, cfg in ADACLIP_WEIGHTS.items():
            assert cfg["filename"] == f"{name}.pth"
            assert cfg["registry_name"].startswith("adaclip_")
            assert cfg["description"]

    def test_list_available_weights(self) -> None:
        assert set(list_available_weights()) == {
            "pretrained_all",
            "pretrained_mvtec_colondb",
            "pretrained_visa_clinicdb",
        }


class TestDownloadWeights:
    """``download_weights`` goes through ``ModelWeights.resolve``."""

    def test_resolves_through_core(self, monkeypatch, tmp_path: Path) -> None:
        calls = _stub_resolve(monkeypatch, result=tmp_path / "pretrained_all.pth")

        assert download_weights("pretrained_all") == tmp_path / "pretrained_all.pth"
        assert calls == [("adaclip_all", {})]

    def test_dataset_heads_map_to_their_registry_names(self, monkeypatch, tmp_path: Path) -> None:
        calls = _stub_resolve(monkeypatch, result=tmp_path / "w.pth")

        download_weights("pretrained_mvtec_colondb")
        download_weights("pretrained_visa_clinicdb")
        assert [c[0] for c in calls] == ["adaclip_mvtec_colondb", "adaclip_visa_clinicdb"]

    def test_force_redownloads_through_core(self, monkeypatch, tmp_path: Path) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_download(cls, name, **kwargs):
            calls.append((name, kwargs))
            return tmp_path / "pretrained_all.pth"

        monkeypatch.setattr(ModelWeights, "download_model", classmethod(fake_download))
        _stub_resolve(monkeypatch, error=AssertionError("resolve must not be used with force"))

        assert download_weights("pretrained_all", force=True) == tmp_path / "pretrained_all.pth"
        assert calls == [("adaclip_all", {"force": True})]

    def test_invalid_name(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=AssertionError("resolve must not be called"))
        with pytest.raises(ValueError, match="Unknown weight"):
            download_weights("invalid_weight_name")


def _entry(name: str):
    return next(entry for entry in WEIGHTS if entry.name == name)


def _gated_download_error() -> ModelDownloadError:
    """Core's error for a gated mirror, chained from the hub's GatedRepoError as core raises it."""
    response = httpx.Response(
        401, request=httpx.Request("GET", "https://huggingface.co/cubert-gmbh/adaclip")
    )
    try:
        try:
            raise GatedRepoError("401 Client Error: gated repo", response=response)
        except GatedRepoError as exc:
            raise ModelDownloadError(
                "'cubert-gmbh/adaclip' is gated on Hugging Face; a Cubert mirror must be "
                "public and ungated (registry mis-pin)."
            ) from exc
    except ModelDownloadError as err:
        return err


class TestGatedMirrorMessage:
    """A head that is not cached and cannot be fetched names the gate and both commands."""

    @pytest.fixture(autouse=True)
    def _cache(self, monkeypatch, tmp_path: Path) -> None:
        # A quote and a dollar sign: both must reach download-model literally.
        self.cache = tmp_path / "o'brien $HOME" / "hf"
        monkeypatch.setattr(ModelWeights, "default_cache_dir", classmethod(lambda cls: self.cache))

    def _assert_recipe(self, message: str, head) -> None:
        assert "gated" in message
        for entry in (head, CLIP_BACKBONE):
            assert (
                f"--repo-id {entry.repo_id} --filename {entry.filename} --revision {entry.revision}"
            ) in message
        assert f"--cache-dir {_shell_quote(str(self.cache), windows=os.name == 'nt')}" in message

    def test_offline_miss_names_the_gate_and_both_files(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("'adaclip_all' is not cached"))
        with pytest.raises(ModelWeightsMissingError) as info:
            download_weights("pretrained_all")
        self._assert_recipe(str(info.value), _entry("adaclip_all"))

    def test_the_recipe_names_the_head_that_was_asked_for(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("not cached"))
        with pytest.raises(ModelWeightsMissingError) as info:
            download_weights("pretrained_visa_clinicdb")
        self._assert_recipe(str(info.value), _entry("adaclip_visa_clinicdb"))
        assert "pretrained_all.pth" not in str(info.value)

    def test_gated_download_names_the_gate_and_both_files(self, monkeypatch) -> None:
        core_error = _gated_download_error()
        _stub_resolve(monkeypatch, error=core_error)
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all")
        assert not isinstance(info.value, ModelWeightsMissingError)
        assert info.value.__cause__ is core_error
        self._assert_recipe(str(info.value), _entry("adaclip_all"))

    def test_gated_forced_redownload_names_the_gate(self, monkeypatch) -> None:
        """With force, huggingface_hub puts a ValueError between core's error and the gate."""

        def fake_download(cls, name, **kwargs):
            response = httpx.Response(
                401, request=httpx.Request("GET", "https://huggingface.co/cubert-gmbh/adaclip")
            )
            try:
                try:
                    raise GatedRepoError("401 Client Error: gated repo", response=response)
                except GatedRepoError as gated:
                    raise ValueError("Force download failed due to the above error.") from gated
            except ValueError as forced:
                raise ModelDownloadError("'adaclip_all': download failed") from forced

        monkeypatch.setattr(ModelWeights, "download_model", classmethod(fake_download))
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all", force=True)
        self._assert_recipe(str(info.value), _entry("adaclip_all"))

    def test_other_download_errors_pass_through_unchanged(self, monkeypatch) -> None:
        network_error = ModelDownloadError("'adaclip_all': the network is unreachable")
        _stub_resolve(monkeypatch, error=network_error)
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all")
        assert info.value is network_error


class TestShellQuote:
    """The cache folder in the access steps pastes into the platform's shell unchanged."""

    def test_windows_quotes_for_powershell(self) -> None:
        quoted = _shell_quote(r"C:\Users\o'brien\$HOME\hf", windows=True)
        assert quoted == r"'C:\Users\o''brien\$HOME\hf'"

    def test_posix_quotes_for_sh(self) -> None:
        quoted = _shell_quote("/home/o'brien/$HOME/hf", windows=False)
        assert quoted == "'/home/o'\"'\"'brien/$HOME/hf'"


class TestGetLocalWeightPath:
    """``get_local_weight_path`` is a pure cache lookup."""

    def test_returns_cached_path(self, monkeypatch, tmp_path: Path) -> None:
        calls = _stub_resolve(monkeypatch, result=tmp_path / "pretrained_all.pth")

        assert get_local_weight_path("pretrained_all") == tmp_path / "pretrained_all.pth"
        assert calls == [("adaclip_all", {"download": False})]

    def test_returns_none_when_not_cached(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("not cached"))
        assert get_local_weight_path("pretrained_all") is None

    def test_invalid_name_returns_none(self, monkeypatch) -> None:
        calls = _stub_resolve(monkeypatch, result=Path("unused"))
        assert get_local_weight_path("nonexistent_weights") is None
        assert calls == []


class TestSharedModelCacheRedirect:
    """The legacy ``get_weights_dir`` honors the orchestrator's shared model cache env."""

    def test_honors_cuvis_model_cache_dir(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("CUVIS_MODEL_CACHE_DIR", str(tmp_path / "mc"))
        result = get_weights_dir()
        assert result == tmp_path / "mc" / "adaclip"
        assert result.is_dir()

    def test_falls_back_to_user_cache_when_unset(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("CUVIS_MODEL_CACHE_DIR", raising=False)
        monkeypatch.setattr("cuvis_ai_adaclip.weights.Path.home", lambda: tmp_path / "home")
        result = get_weights_dir()
        assert result == tmp_path / "home" / ".cache" / "cuvis_ai" / "adaclip"
