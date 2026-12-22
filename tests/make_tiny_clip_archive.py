"""Make ``tiny_clip_torchscript.pt``, a TorchScript archive in the layout of OpenAI's CLIP files.

Run it with a torch below 2.16; later versions cannot write TorchScript::

    python tests/make_tiny_clip_archive.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import torch
from torch import nn

ARCHIVE = Path(__file__).with_name("tiny_clip_torchscript.pt")

# ViT config of the tiny model; 64 is the smallest width with one attention head.
MODEL_CONFIG = {
    "embed_dim": 8,
    "vision_cfg": {"image_size": 4, "layers": 1, "width": 64, "patch_size": 2},
    "text_cfg": {"context_length": 6, "vocab_size": 10, "width": 64, "heads": 1, "layers": 1},
}

_BLOCK = {
    "attn.in_proj_weight": (192, 64),
    "attn.in_proj_bias": (192,),
    "attn.out_proj.weight": (64, 64),
    "attn.out_proj.bias": (64,),
    "ln_1.weight": (64,),
    "ln_1.bias": (64,),
    "mlp.c_fc.weight": (256, 64),
    "mlp.c_fc.bias": (256,),
    "mlp.c_proj.weight": (64, 256),
    "mlp.c_proj.bias": (64,),
    "ln_2.weight": (64,),
    "ln_2.bias": (64,),
}
_SHAPES = {
    "positional_embedding": (6, 64),
    "text_projection": (64, 8),
    "logit_scale": (),
    "visual.class_embedding": (64,),
    "visual.positional_embedding": (5, 64),
    "visual.proj": (64, 8),
    "visual.conv1.weight": (64, 3, 2, 2),
    "visual.ln_pre.weight": (64,),
    "visual.ln_pre.bias": (64,),
    **{f"visual.transformer.resblocks.0.{name}": shape for name, shape in _BLOCK.items()},
    "visual.ln_post.weight": (64,),
    "visual.ln_post.bias": (64,),
    **{f"transformer.resblocks.0.{name}": shape for name, shape in _BLOCK.items()},
    "token_embedding.weight": (10, 64),
    "ln_final.weight": (64,),
    "ln_final.bias": (64,),
}
_SIZES = {"input_resolution": 4, "context_length": 6, "vocab_size": 10}
# OpenAI's files hold these in float32 and everything else in float16.
_FULL_PRECISION = ("ln_", "positional_embedding", "logit_scale", "class_embedding", "token_emb")


def tiny_state_dict() -> dict[str, torch.Tensor]:
    """The tensors of the archive: every one has its own values, built from its position."""
    tensors: dict[str, torch.Tensor] = {}
    for index, (name, shape) in enumerate(_SHAPES.items()):
        count = torch.Size(shape).numel()
        full = any(part in name for part in _FULL_PRECISION)
        values = (torch.arange(count) + index) % 89 / 128
        tensors[name] = values.reshape(shape).to(torch.float32 if full else torch.float16)
    tensors.update({name: torch.tensor(value) for name, value in _SIZES.items()})
    return tensors


def _module(tensors: dict[str, torch.Tensor]) -> nn.Module:
    """A module tree whose ``state_dict()`` has the given names."""
    root = nn.Module()
    for name, value in tensors.items():
        *path, leaf = name.split(".")
        module = root
        for part in path:
            if part not in module._modules:
                module.add_module(part, nn.Module())
            module = module._modules[part]
        if leaf == "in_proj_weight":  # a slice: not every tensor starts its storage or fills it
            value = torch.cat([value.new_ones(1, 64), value]).repeat(1, 2)[1:, :64]
        if leaf in _SIZES:
            module.register_buffer(leaf, value)
        else:
            module.register_parameter(leaf, nn.Parameter(value))
    return root


def main() -> None:
    """Write the archive and pack it, as OpenAI's files are packed."""
    plain = ARCHIVE.with_suffix(".tmp")
    torch.jit.script(_module(tiny_state_dict())).save(str(plain))
    with zipfile.ZipFile(plain) as source, zipfile.ZipFile(ARCHIVE, "w") as target:
        for name in source.namelist():
            target.writestr(name, source.read(name), zipfile.ZIP_DEFLATED, 9)
    plain.unlink()


if __name__ == "__main__":
    main()
