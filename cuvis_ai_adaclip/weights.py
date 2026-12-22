"""Pretrained AdaCLIP heads and the CLIP backbone, declared for cuvis-ai-core's registry.

``WEIGHTS`` is the plugin's weight declaration: the three prompt heads the AdaCLIP
authors released (mirrored unchanged under ``cubert-gmbh/adaclip``) and the OpenAI
CLIP ViT-L/14 at 336 px backbone every head was trained on (``cubert-gmbh/clip``).
``cuvis_ai_adaclip/__init__`` registers the tuple with ``ModelWeights`` at import. From
cuvis-ai 0.23.2 on, cuvis-ai's adaclip manifest leaves the ``weights:`` block out because
the mirrors are gated (see below), so CUVIS.NEXT and its installer do not provision these
files. The pins come from ``tools/mirror_weights.py`` in cuvis-ai-core.

``ADACLIP_WEIGHTS`` (the node's ``weight_name`` vocabulary, keyed by the upstream Drive
filenames) is derived from ``WEIGHTS``: every head row's alias is its ``weight_name``.
``download_weights`` returns the cached file. A weight that is neither cached nor
downloadable (the sandboxed runtime is offline; the mirrors are gated) raises the access
steps of :func:`explain_gated_weights`.

The upstream README's weights table labels ``pretrained_mvtec_colondb.pth`` as
"MVTec AD & ClinicDB" and ``pretrained_visa_clinicdb.pth`` as "VisA & ColonDB", while
its Train section pairs MVTec AD with ColonDB and VisA with ClinicDB, matching the
file names.

Licence and access: no licence statement covers the weights (the AdaCLIP and OpenAI
repositories publish only their code, under MIT), and the heads' training data includes
MVTec AD, which is licensed CC BY-NC-SA 4.0 (no commercial use). Every row is labelled
"experiments only". Both mirrors are gated on Hugging Face (manual approval); the
registry downloads anonymously and cannot fetch them, and from cuvis-ai 0.23.2 on its
plugin catalog leaves these rows out, so the CUVIS.NEXT weights download does too. After
access is granted on the mirror's Hub page, provision a file while logged in to Hugging Face with
``download-model download --repo-id <mirror> --filename <file> --revision <pin>``
(pins below); ``download_weights`` and the offline runtime then find it in the cache. A
node that finds neither the head nor the backbone raises these steps
(:func:`explain_gated_weights`).
"""

from __future__ import annotations

import os
import shlex
import sysconfig
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cuvis_ai_schemas.plugin import PluginWeightEntry
from loguru import logger

PLUGIN_NAME = "adaclip"
"""The manifest name of this plugin (what pipelines list under ``plugins:``)."""

CLIP_BACKBONE_NAME = "ViT-L-14-336"
"""The OpenCLIP model name of the backbone every shipped AdaCLIP head was trained on."""

_ADACLIP_REPO = "cubert-gmbh/adaclip"
_ADACLIP_REVISION = "16153b4ba74c2fe54a99679fc2e1b1e29993dc3f"
_HEAD_SIZE_BYTES = 42_673_907
# The upstream repos publish their code under MIT and state no licence for the weights.
_WEIGHTS_LICENSE = "unspecified (code: MIT); experiments only"
_MVTEC_NOTE = " MVTec AD in the training data is licensed CC BY-NC-SA 4.0 (no commercial use)."
_ACCESS_NOTE = (
    " Experiments only: no licence covers these weights. The mirror is gated on Hugging "
    "Face; after access is granted, provision it while logged in to Hugging Face with "
    "download-model download, passing this row's repo id, filename and revision as "
    "--repo-id, --filename and --revision."
)


def _head(
    name: str,
    weight_name: str,
    display_name: str,
    summary: str,
    *,
    sha256: str,
    default: bool = False,
    description: str,
) -> PluginWeightEntry:
    return PluginWeightEntry(
        name=name,
        display_name=display_name,
        summary=summary,
        used_for=["Anomaly detection", "Zero-shot"],
        repo_id=_ADACLIP_REPO,
        filename=f"{weight_name}.pth",
        revision=_ADACLIP_REVISION,
        sha256=sha256,
        size_bytes=_HEAD_SIZE_BYTES,
        license=_WEIGHTS_LICENSE,
        license_file=None,
        aliases=[weight_name],
        selected_by="weight_name",
        default=default,
        explicit_path_hparams=["checkpoint_path"],
        description=description + _ACCESS_NOTE,
    )


CLIP_BACKBONE = PluginWeightEntry(
    name="clip_vit_l_14_336",
    display_name="CLIP ViT-L/14 at 336 px",
    summary="Backbone every AdaCLIP head needs",
    used_for=["Backbone", "Anomaly detection"],
    repo_id="cubert-gmbh/clip",
    filename="ViT-L-14-336px.pt",
    revision="a223b3db0b7bd1b55cf8f6421629b30b46c995de",
    sha256="3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02",
    size_bytes=934_088_680,
    license=_WEIGHTS_LICENSE,
    license_file=None,
    description=(
        "OpenAI CLIP ViT-L/14 at 336 px, the frozen backbone every AdaCLIP head runs on; "
        "materialized into the OpenCLIP cache the vendored loader reads (mirror of the "
        "OpenAI release, unmodified). OpenAI states no licence for the weights, only for "
        "the code (MIT)." + _ACCESS_NOTE
    ),
)
"""The one CLIP backbone the plugin can provision; other backbones download from OpenAI."""

WEIGHTS: tuple[PluginWeightEntry, ...] = (
    _head(
        "adaclip_mvtec_colondb",
        "pretrained_mvtec_colondb",
        "AdaCLIP head (MVTec AD, ColonDB)",
        "Zero-shot anomaly detection, MVTec AD and ColonDB head",
        sha256="be51a42c052bd4cf060e54f503a1f5d0b2a3b899bc8dc2e243042f18b215427e",
        description=(
            "AdaCLIP prompt head trained on MVTec AD and ColonDB (the upstream weights "
            "table labels it MVTec AD & ClinicDB); weight_name: pretrained_mvtec_colondb."
            + _MVTEC_NOTE
        ),
    ),
    _head(
        "adaclip_visa_clinicdb",
        "pretrained_visa_clinicdb",
        "AdaCLIP head (VisA, ClinicDB)",
        "Zero-shot anomaly detection, VisA and ClinicDB head",
        sha256="3deabbbaf1e412cfdfcb42923a500b986f4b9ee96ccbc7a735d89dbc87df44c8",
        description=(
            "AdaCLIP prompt head trained on VisA and ClinicDB (the upstream weights table "
            "labels it VisA & ColonDB); weight_name: pretrained_visa_clinicdb."
        ),
    ),
    _head(
        "adaclip_all",
        "pretrained_all",
        "AdaCLIP head (all datasets)",
        "Zero-shot anomaly detection; the default AdaCLIP head",
        sha256="33e8d3db1cb4aab030866b8b70a46e10aa27ebf2c23b5463cb07f2574addd98c",
        default=True,
        description=(
            "AdaCLIP prompt head trained on all upstream datasets (MVTec AD, VisA, ColonDB, "
            "ClinicDB and more); the head an AdaCLIPDetector loads when weight_name is not set."
            + _MVTEC_NOTE
        ),
    ),
    CLIP_BACKBONE,
)
"""Every weight the adaclip nodes load: the three heads (picked by ``weight_name``) and the backbone."""


_POWERSHELL_QUOTES = "'\u2018\u2019\u201a\u201b"
"""The characters PowerShell reads as a single quote: the ASCII one and four typographic ones."""


def _shell_quote(text: str, *, windows: bool) -> str:
    """Quote ``text`` as one shell argument in which nothing expands.

    On Windows the steps are pasted into PowerShell, where single quotes keep every
    character and each quote character inside is written twice; elsewhere ``shlex.quote``
    quotes for sh.
    """
    if windows:
        for quote in _POWERSHELL_QUOTES:
            text = text.replace(quote, quote * 2)
        return f"'{text}'"
    return shlex.quote(text)


def _command(name: str, *, windows: bool) -> str:
    """``name`` as the console script of the Python environment running this process.

    ``sysconfig`` names that environment's scripts folder: beside python.exe in a virtual
    environment, ``Scripts`` below the root of a base Windows install. The full path runs
    without activating the environment (PowerShell runs a quoted path only behind the call
    operator ``&``); the bare name when the folder has no such script.
    """
    script = Path(sysconfig.get_path("scripts")) / (f"{name}.exe" if windows else name)
    if not script.is_file():
        return name
    quoted = _shell_quote(str(script), windows=windows)
    return f"& {quoted}" if windows else quoted


def _access_message(registry_name: str, *, missing: bool) -> str:
    """What to do when ``registry_name`` is neither cached nor downloadable anonymously.

    ``missing`` says the cache lacks the weight (offline); otherwise the gated mirror refused
    a download, which a forced refresh also meets while a healthy copy sits in the cache, so
    that message does not claim the cache is empty.

    A missing head comes with the backbone's command too, since every head runs on it. A
    missing backbone names the backbone alone: the node may use another head or a local
    ``checkpoint_path``, so which head it needs is not known here. The missing weight's
    command carries ``--force``: core also reports a cached file of the wrong size as
    missing, and a forced download replaces it in a cache of symlinks (Linux, macOS,
    Windows with Developer Mode). A cache of plain copies (Windows without Developer Mode)
    keeps the damaged snapshot file, which has to be deleted first.
    """
    from cuvis_ai_core.data.model_weights import ModelWeights

    windows = os.name == "nt"
    cache_dir = _shell_quote(str(ModelWeights.default_cache_dir()), windows=windows)
    download_model = _command("download-model", windows=windows)
    needed = next(entry for entry in WEIGHTS if entry.name == registry_name)
    entries = (needed,) if needed is CLIP_BACKBONE else (needed, CLIP_BACKBONE)
    commands = "\n".join(
        f"  {download_model} download --repo-id {entry.repo_id} --filename {entry.filename} "
        f"--revision {entry.revision} --cache-dir {cache_dir}"
        + (" --force" if entry is needed else "")
        for entry in entries
    )
    what = "the CLIP backbone" if needed is CLIP_BACKBONE else "the head and the CLIP backbone"
    problem = (
        "is not in the model cache and cannot be downloaded"
        if missing
        else "could not be downloaded"
    )
    return (
        f"AdaCLIP weight '{registry_name}' {problem}: "
        "the cubert-gmbh/adaclip and cubert-gmbh/clip mirrors are gated on Hugging Face "
        "because no licence covers these weights (experiments only), and the CUVIS.NEXT "
        "weights download leaves them out. Request access on the mirror's Hugging Face page, "
        f"log in ({_command('hf', windows=windows)} auth login, or set HF_TOKEN), then "
        f"provision {what} into this cache:\n"
        f"{commands}"
    )


def _caused_by_gated_mirror(exc: BaseException) -> bool:
    """Whether a ``GatedRepoError`` sits anywhere in ``exc``'s cause chain.

    A forced download puts huggingface_hub's own ``ValueError`` between core's error and
    the gate, so the direct cause is not enough.
    """
    from huggingface_hub.errors import GatedRepoError

    seen: set[int] = set()
    cause = exc.__cause__
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, GatedRepoError):
            return True
        seen.add(id(cause))
        cause = cause.__cause__
    return False


@contextmanager
def explain_gated_weights(registry_name: str) -> Generator[None, None, None]:
    """Replace a cache miss or a gated-mirror refusal for ``registry_name`` with the access steps.

    A ``ModelWeightsMissingError`` (not cached, downloading not allowed) and a
    ``ModelDownloadError`` caused by the hub's ``GatedRepoError`` are raised again as the
    same class with the message of :func:`_access_message`; any other error, and any error
    for a name this plugin does not declare, passes through unchanged.
    """
    from cuvis_ai_core.data.model_weights import ModelDownloadError, ModelWeightsMissingError

    try:
        yield
    except ModelDownloadError as exc:
        missing = isinstance(exc, ModelWeightsMissingError)
        declared = any(entry.name == registry_name for entry in WEIGHTS)
        if declared and (missing or _caused_by_gated_mirror(exc)):
            raise type(exc)(_access_message(registry_name, missing=missing)) from exc
        raise


ADACLIP_WEIGHTS: dict[str, dict[str, Any]] = {
    entry.aliases[0]: {
        "registry_name": entry.name,
        "description": entry.description,
        "filename": entry.filename,
    }
    for entry in WEIGHTS
    if entry.selected_by == "weight_name"
}
"""``weight_name`` -> registry name, description and upstream filename (derived from ``WEIGHTS``)."""


def get_weights_dir() -> Path:
    """Legacy AdaCLIP cache directory, kept for callers that place their own files.

    Honors ``$CUVIS_MODEL_CACHE_DIR`` (the shared model cache the cuvis-ai
    orchestrator injects into the child runtime), else ``~/.cache/cuvis_ai``.
    The registry weights themselves live in the Hugging Face cache managed by
    cuvis-ai-core; this directory is not consulted by :func:`download_weights`.
    """
    root = os.environ.get("CUVIS_MODEL_CACHE_DIR")
    base = Path(root) if root else Path.home() / ".cache" / "cuvis_ai"
    cache_dir = base / "adaclip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def list_available_weights() -> list[str]:
    """List available pretrained weight names."""
    return list(ADACLIP_WEIGHTS.keys())


def _config(weight_name: str) -> dict[str, Any]:
    if weight_name not in ADACLIP_WEIGHTS:
        available = list_available_weights()
        raise ValueError(f"Unknown weight: {weight_name}. Available: {available}")
    return ADACLIP_WEIGHTS[weight_name]


def download_weights(weight_name: str, force: bool = False) -> Path:
    """Return the local path of a pretrained AdaCLIP head, fetching it if allowed.

    Parameters
    ----------
    weight_name :
        Name of the pretrained weights. One of:
        - ``"pretrained_mvtec_colondb"``: MVTec AD & ColonDB.
        - ``"pretrained_visa_clinicdb"``: VisA & ClinicDB.
        - ``"pretrained_all"``: All datasets combined.
    force :
        If ``True``, re-download the file into the shared cache even if cached.

    Raises
    ------
    ValueError
        Unknown ``weight_name``.
    cuvis_ai_core.data.model_weights.ModelWeightsMissingError
        The weight is not cached and downloading is not allowed (offline child). The
        message holds the access steps of :func:`explain_gated_weights`.
    cuvis_ai_core.data.model_weights.ModelDownloadError
        The download failed. A refusal by the gated mirror carries the same access steps;
        any other failure passes through unchanged.
    """
    cfg = _config(weight_name)
    from cuvis_ai_core.data.model_weights import ModelWeights

    with explain_gated_weights(cfg["registry_name"]):
        if force:
            logger.info(f"Re-downloading AdaCLIP weights: {weight_name} ({cfg['description']})")
            return ModelWeights.download_model(cfg["registry_name"], force=True)
        return ModelWeights.resolve(cfg["registry_name"])


def get_local_weight_path(weight_name: str) -> Path | None:
    """Return the cached path of ``weight_name`` without downloading, or ``None``.

    ``None`` for an unknown name or a weight that is not in the shared cache yet.
    """
    if weight_name not in ADACLIP_WEIGHTS:
        return None
    from cuvis_ai_core.data.model_weights import ModelDownloadError, ModelWeights

    try:
        return ModelWeights.resolve(ADACLIP_WEIGHTS[weight_name]["registry_name"], download=False)
    except ModelDownloadError:
        return None
