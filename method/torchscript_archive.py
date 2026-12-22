"""Read the weights of a TorchScript archive without ``torch.jit``.

OpenAI publishes CLIP as TorchScript archives. torch 2.16 has no ``torch.jit.load``, and its
``torch.load`` refuses these files. An archive is a zip file: ``<name>/data.pkl`` pickles the tree
of modules, ``<name>/data/<key>`` holds the bytes of one storage. The reader takes the tensors
only. It never touches the code in the archive, and its unpickler builds no class but its own
stand-in for a module.
"""

import pickle
import zipfile
from collections import OrderedDict

import torch

# The storage types of the CLIP archives.
_DTYPES = {
    "FloatStorage": torch.float32,
    "HalfStorage": torch.float16,
    "LongStorage": torch.int64,
}


class _Module:
    """Stand-in for every module class of the archive; its attributes are the pickled ones."""


def _rebuild_tensor(storage, offset, size, stride, requires_grad, backward_hooks):
    return storage.as_strided(size, stride, offset)


class _TensorUnpickler(pickle.Unpickler):
    def __init__(self, archive, root):
        super().__init__(archive.open(f"{root}/data.pkl"))
        self._archive = archive
        self._root = root
        self._storages = {}

    def find_class(self, module, name):
        if module.split(".")[0] == "__torch__":
            return _Module
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a weights archive")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        if key not in self._storages:
            data = bytearray(self._archive.read(f"{self._root}/data/{key}"))
            self._storages[key] = torch.frombuffer(data, dtype=dtype)
        return self._storages[key]


def _collect(module, prefix, state_dict):
    children = []
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor):
            state_dict[prefix + name] = value
        elif isinstance(value, _Module):
            children.append((name, value))
    for name, child in children:
        _collect(child, f"{prefix}{name}.", state_dict)


def is_torchscript_archive(path):
    """Whether the file is a TorchScript archive; a checkpoint of ``torch.save`` is not."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith("/constants.pkl") for name in archive.namelist())


def read_torchscript_state_dict(path):
    """Return every tensor of a TorchScript archive on the CPU, by its dotted name.

    For OpenAI's CLIP files these are the entries of ``state_dict()``, in the same order.
    """
    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/")[0]
        module = _TensorUnpickler(archive, root).load()
    state_dict = OrderedDict()
    _collect(module, "", state_dict)
    return state_dict
