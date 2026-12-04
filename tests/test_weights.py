"""Tests for the weight manager (cuvis_ai_adaclip/weights.py).

The heads are resolved through cuvis-ai-core's weight registry; core is stubbed, so
nothing touches the network or the Hugging Face cache.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path

import pytest
from conftest import command_line, gated_download_error, gated_repo_error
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
    _command,
    _shell_quote,
    download_weights,
    explain_gated_weights,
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


class TestGatedMirrorMessage:
    """A head that is not cached and cannot be fetched names the gate and both commands."""

    @pytest.fixture(autouse=True)
    def _cache(self, monkeypatch, tmp_path: Path) -> None:
        # A quote and a dollar sign: both must reach download-model literally.
        self.cache = tmp_path / "o'brien $HOME" / "hf"
        monkeypatch.setattr(ModelWeights, "default_cache_dir", classmethod(lambda cls: self.cache))

    def _assert_recipe(self, message: str, head) -> None:
        assert "gated" in message
        quoted_cache = _shell_quote(str(self.cache), windows=os.name == "nt")
        for entry in (head, CLIP_BACKBONE):
            line = command_line(message, entry)
            assert f"--cache-dir {quoted_cache}" in line
            # Only the missing weight is forced: a damaged cached file is replaced, while a
            # healthy 934 MB backbone is not fetched again.
            assert line.endswith("--force") == (entry is head)

    def test_offline_miss_names_the_gate_and_both_files(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("'adaclip_all' is not cached"))
        with pytest.raises(ModelWeightsMissingError) as info:
            download_weights("pretrained_all")
        self._assert_recipe(str(info.value), _entry("adaclip_all"))
        assert "is not in the model cache" in str(info.value)

    def test_the_recipe_names_the_head_that_was_asked_for(self, monkeypatch) -> None:
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("not cached"))
        with pytest.raises(ModelWeightsMissingError) as info:
            download_weights("pretrained_visa_clinicdb")
        self._assert_recipe(str(info.value), _entry("adaclip_visa_clinicdb"))
        assert "pretrained_all.pth" not in str(info.value)

    def test_gated_download_names_the_gate_and_both_files(self, monkeypatch) -> None:
        core_error = gated_download_error()
        _stub_resolve(monkeypatch, error=core_error)
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all")
        assert not isinstance(info.value, ModelWeightsMissingError)
        assert info.value.__cause__ is core_error
        self._assert_recipe(str(info.value), _entry("adaclip_all"))
        # A refused download says so; it does not claim the cache is empty.
        assert "could not be downloaded" in str(info.value)
        assert "is not in the model cache" not in str(info.value)

    def test_gated_forced_redownload_names_the_gate(self, monkeypatch) -> None:
        """With force, huggingface_hub puts a ValueError between core's error and the gate."""

        def fake_download(cls, name, **kwargs):
            try:
                try:
                    raise gated_repo_error()
                except GatedRepoError as gated:
                    raise ValueError("Force download failed due to the above error.") from gated
            except ValueError as forced:
                raise ModelDownloadError("'adaclip_all': download failed") from forced

        monkeypatch.setattr(ModelWeights, "download_model", classmethod(fake_download))
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all", force=True)
        self._assert_recipe(str(info.value), _entry("adaclip_all"))
        # A refused refresh can leave a healthy file in the cache; the message must not deny it.
        assert "is not in the model cache" not in str(info.value)

    def test_other_download_errors_pass_through_unchanged(self, monkeypatch) -> None:
        network_error = ModelDownloadError("'adaclip_all': the network is unreachable")
        _stub_resolve(monkeypatch, error=network_error)
        with pytest.raises(ModelDownloadError) as info:
            download_weights("pretrained_all")
        assert info.value is network_error

    def test_a_name_the_plugin_does_not_declare_passes_through(self) -> None:
        missing = ModelWeightsMissingError("'not_an_adaclip_weight' is not cached")
        with pytest.raises(ModelWeightsMissingError) as info:
            with explain_gated_weights("not_an_adaclip_weight"):
                raise missing
        assert info.value is missing

    def test_the_steps_name_this_environments_commands(self, monkeypatch, tmp_path: Path) -> None:
        windows = os.name == "nt"
        scripts = tmp_path / "env" / "Scripts"
        scripts.mkdir(parents=True)
        for name in ("download-model", "hf"):
            (scripts / (f"{name}.exe" if windows else name)).touch()
        monkeypatch.setattr(sys, "executable", str(scripts / "python.exe"))
        _use_scripts_folder(monkeypatch, scripts)
        _stub_resolve(monkeypatch, error=ModelWeightsMissingError("not cached"))
        with pytest.raises(ModelWeightsMissingError) as info:
            download_weights("pretrained_all")
        message = str(info.value)
        assert f"  {_command('download-model', windows=windows)} download --repo-id" in message
        assert f"{_command('hf', windows=windows)} auth login" in message
        assert "  download-model download" not in message


class TestShellQuote:
    """The cache folder in the access steps pastes into the platform's shell unchanged."""

    def test_windows_quotes_for_powershell(self) -> None:
        quoted = _shell_quote(r"C:\Users\o'brien\$HOME\hf", windows=True)
        assert quoted == r"'C:\Users\o''brien\$HOME\hf'"

    def test_posix_quotes_for_sh(self) -> None:
        quoted = _shell_quote("/home/o'brien/$HOME/hf", windows=False)
        assert quoted == "'/home/o'\"'\"'brien/$HOME/hf'"

    def test_windows_doubles_every_powershell_quote(self) -> None:
        # PowerShell ends a single-quoted string at U+2018 to U+201B as well as at '.
        for quote in "'\u2018\u2019\u201a\u201b":
            quoted = _shell_quote(f"C:\\Users\\o{quote}brien\\hf", windows=True)
            assert quoted == f"'C:\\Users\\o{quote}{quote}brien\\hf'"

    def test_windows_keeps_an_injected_statement_inside_the_quotes(self) -> None:
        quoted = _shell_quote("C:\\cache\u2019; Write-Output INJECTED; #", windows=True)
        assert quoted == "'C:\\cache\u2019\u2019; Write-Output INJECTED; #'"


def _use_scripts_folder(monkeypatch, folder: Path) -> None:
    """Make ``sysconfig`` name ``folder`` as this environment's console-script folder."""
    get_path = sysconfig.get_path

    def fake_get_path(name: str, *args, **kwargs) -> str:
        return str(folder) if name == "scripts" else get_path(name, *args, **kwargs)

    monkeypatch.setattr(sysconfig, "get_path", fake_get_path)


class TestRunningEnvironmentCommand:
    """The steps name the console scripts of the environment that raised them, by full path."""

    @pytest.fixture
    def scripts(self, monkeypatch, tmp_path: Path) -> Path:
        # A virtual environment: python.exe and the console scripts share one folder.
        folder = tmp_path / "env o'brien" / "Scripts"
        folder.mkdir(parents=True)
        monkeypatch.setattr(sys, "executable", str(folder / "python.exe"))
        _use_scripts_folder(monkeypatch, folder)
        return folder

    def test_windows_calls_the_script_by_path(self, scripts: Path) -> None:
        (scripts / "download-model.exe").touch()
        expected = "& " + _shell_quote(str(scripts / "download-model.exe"), windows=True)
        assert _command("download-model", windows=True) == expected

    def test_posix_names_the_script_by_path(self, scripts: Path) -> None:
        (scripts / "download-model").touch()
        expected = _shell_quote(str(scripts / "download-model"), windows=False)
        assert _command("download-model", windows=False) == expected

    def test_a_base_install_keeps_its_scripts_below_the_root(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        # A base Windows install: python.exe at the root, the console scripts in Scripts.
        root = tmp_path / "Python313"
        (root / "Scripts").mkdir(parents=True)
        (root / "Scripts" / "download-model.exe").touch()
        monkeypatch.setattr(sys, "executable", str(root / "python.exe"))
        _use_scripts_folder(monkeypatch, root / "Scripts")
        expected = "& " + _shell_quote(str(root / "Scripts" / "download-model.exe"), windows=True)
        assert _command("download-model", windows=True) == expected

    def test_bare_name_when_the_environment_has_no_such_script(self, scripts: Path) -> None:
        assert _command("hf", windows=True) == "hf"
        assert _command("hf", windows=False) == "hf"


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
