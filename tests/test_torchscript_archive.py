"""The CLIP weights load without ``torch.jit``, from the archive format OpenAI publishes."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import pytest
import torch
from make_tiny_clip_archive import ARCHIVE, MODEL_CONFIG, tiny_state_dict

from method import custom_clip
from method.torchscript_archive import is_torchscript_archive, read_torchscript_state_dict

pytestmark = pytest.mark.unit


def test_archive_holds_the_tensors_it_was_made_from() -> None:
    """Names, types, shapes and values, also of a tensor that is a slice of its storage."""
    tensors = read_torchscript_state_dict(ARCHIVE)
    expected = tiny_state_dict()
    assert tensors.keys() == expected.keys()
    for name, value in expected.items():
        assert tensors[name].dtype == value.dtype, name
        assert tensors[name].shape == value.shape, name
        assert torch.equal(tensors[name], value), name


def test_archive_with_another_class_is_refused(tmp_path: Path) -> None:
    """Unpickling must not run code: only tensors and module stand-ins are built."""
    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("evil/data.pkl", pickle.dumps(Path("x")))
        archive.writestr("evil/constants.pkl", b"")
    assert is_torchscript_archive(path)
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        read_torchscript_state_dict(path)


@pytest.fixture(params=["torchscript", "state_dict"])
def clip_file(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """The tiny CLIP weights as a TorchScript archive and as a plain checkpoint."""
    if request.param == "torchscript":
        return ARCHIVE
    path = tmp_path / "clip.pt"
    torch.save(tiny_state_dict(), path)
    return path


def test_create_model_loads_both_file_formats(
    clip_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The way the detector builds its backbone: CLIP in fp32 with the weights of the file."""
    monkeypatch.setitem(custom_clip._MODEL_CONFIGS, "ViT-tiny", MODEL_CONFIG)
    monkeypatch.setattr(custom_clip, "get_pretrained_cfg", lambda *_: {"url": "unused"})
    monkeypatch.setattr(custom_clip, "download_pretrained", lambda *_, **__: str(clip_file))

    model = custom_clip.create_model("ViT-tiny", img_size=4, pretrained="openai")

    weights = model.state_dict()
    for name, value in tiny_state_dict().items():
        if name not in ("input_resolution", "context_length", "vocab_size"):
            assert torch.equal(weights[name], value.float()), name
    image_features = model.encode_image(torch.zeros(1, 3, 4, 4), [1])[0]
    assert torch.isfinite(image_features).all()
