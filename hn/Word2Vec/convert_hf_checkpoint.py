#!/usr/bin/env python3
"""Convert the Hugging Face model AbhishekBiswas12/word2vec-hindi to word2vec C binary format.

That model is not a word2vec file: Word2Vec_hindi.bin is a PyTorch checkpoint
(a zip with a pickled __main__.Word2Vec module) and vocab.txt holds one word per
line, row i of the embedding matrix = line i, in frequency order.

The checkpoint is read WITHOUT torch.load: a restricted unpickler maps every class
to an inert stub and never imports or runs code from the file, and tensor data is
read straight from the zip. Only the tensor layout (storage key, dtype, offset,
shape, stride) is taken from the pickle.

The model has two embedding matrices (centre/input and context/output). word2vec
convention is to use the input one; --tensor picks another, --average uses their mean.

Usage:
  python hn/Word2Vec/convert_hf_checkpoint.py                 # list tensors and convert the first embedding
  python hn/Word2Vec/convert_hf_checkpoint.py --list          # only list tensors
  python hn/Word2Vec/convert_hf_checkpoint.py --tensor <path> --out ...
"""

import argparse
import pickle
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

HN_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = HN_DIR / "Dataset" / "word2vec-hindi"
# Pinned to one revision so the published SHA-256 hashes below stay valid.
HF_URL = "https://huggingface.co/AbhishekBiswas12/word2vec-hindi/resolve/70230e310974d20a36ae0a06baa7bf64bdd2b41d"
SHA256 = {
    "Word2Vec_hindi.bin": "10c10684035c3cb04ffd67b6f3e7167d1e5f6ba98baed9a2fd4d102fcdaaaf1b",
    "vocab.txt": "4bfc2549f5b065e2cb25e5e7f677f40ba7999a6642d8c9e6ecf76034d5a7b656",
}

STORAGE_DTYPES = {
    "FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2",
    "LongStorage": "<i8", "IntStorage": "<i4", "ShortStorage": "<i2", "ByteStorage": "u1",
    "CharStorage": "i1", "BoolStorage": "?",
}
TORCH_DTYPES = {"float32": "<f4", "float": "<f4", "float64": "<f8", "double": "<f8", "float16": "<f2", "half": "<f2"}


class Marker:
    """Stands in for a torch storage class or dtype named in the pickle."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Marker({self.name})"


class TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


def make_stub(module, name):
    """An inert class for any object in the pickle: records constructor args and state, runs nothing."""
    def __init__(self, *args, **kwargs):
        self._args = args

    def __setstate__(self, state):
        self._state = state

    return type(f"Stub_{module}_{name}".replace(".", "_"), (), {"__init__": __init__, "__setstate__": __setstate__,
                                                                 "_qualname": f"{module}.{name}"})


def rebuild_tensor(storage, offset, size, stride, *rest):
    return TensorRef(storage, offset, size, stride)


def rebuild_parameter(data, *rest):
    return data


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return rebuild_tensor
        if module == "torch._utils" and name.startswith("_rebuild_parameter"):
            return rebuild_parameter
        if module == "torch" and (name.endswith("Storage") or name in TORCH_DTYPES):
            return Marker(name)
        if (module, name) in (("builtins", "set"), ("builtins", "frozenset")):
            return {"set": set, "frozenset": frozenset}[name]
        return make_stub(module, name)

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        _, storage_type, key, _location, _numel = pid
        return {"key": str(key), "type": getattr(storage_type, "name", str(storage_type))}


def find_tensors(obj, path="model", out=None, seen=None):
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, TensorRef):
        out[path] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            name = str(k)
            if name in ("_parameters", "_buffers", "_modules", "_state"):
                find_tensors(v, path, out, seen)
            else:
                find_tensors(v, f"{path}.{name}", out, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            find_tensors(v, f"{path}[{i}]", out, seen)
    elif hasattr(obj, "_state"):
        find_tensors(obj._state, path, out, seen)
    return out


def load_layout(checkpoint):
    with zipfile.ZipFile(checkpoint) as zf:
        names = zf.namelist()
        pkl = next(n for n in names if n.endswith("data.pkl"))
        root = pkl[: -len("data.pkl")]
        byteorder = zf.read(root + "byteorder").decode().strip() if root + "byteorder" in names else "little"
        obj = SafeUnpickler(zf.open(pkl)).load()
    if byteorder != "little":
        sys.exit(f"Unsupported byte order: {byteorder}")
    return find_tensors(obj), root


def read_tensor(checkpoint, root, ref):
    dtype = STORAGE_DTYPES.get(ref.storage["type"])
    if dtype is None:
        sys.exit(f"Unsupported storage type {ref.storage['type']}")
    with zipfile.ZipFile(checkpoint) as zf:
        raw = zf.read(f"{root}data/{ref.storage['key']}")
    flat = np.frombuffer(raw, dtype=dtype)
    item = np.dtype(dtype).itemsize
    arr = np.lib.stride_tricks.as_strided(flat[ref.offset:], shape=ref.size,
                                          strides=tuple(s * item for s in ref.stride))
    return np.array(arr, dtype=np.float32)


def write_word2vec_binary(path, words, matrix):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(f"{len(words)} {matrix.shape[1]}\n".encode())
        for w, v in zip(words, matrix.astype("<f4")):
            f.write(w.encode("utf-8") + b" " + v.tobytes() + b"\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=SRC_DIR / "Word2Vec_hindi.bin")
    p.add_argument("--vocab", type=Path, default=SRC_DIR / "vocab.txt")
    p.add_argument("--out", type=Path, default=SRC_DIR / "hi_word2vec_abhishek_300.bin")
    p.add_argument("--tensor", help="Tensor path to export (default: first matrix with one row per vocab word)")
    p.add_argument("--average", action="store_true", help="Export the mean of the two embedding matrices")
    p.add_argument("--list", action="store_true", help="Only list the tensors in the checkpoint")
    p.add_argument("--download", action="store_true",
                   help="Download Word2Vec_hindi.bin and vocab.txt from Hugging Face if they are missing")
    args = p.parse_args()

    if args.download:
        sys.path.insert(0, str(HN_DIR))
        from hindi_pipeline import download_vectors, sha256_of
        for path, name in ((args.vocab, "vocab.txt"), (args.checkpoint, "Word2Vec_hindi.bin")):
            if path.exists() and sha256_of(path) != SHA256[name]:
                print(f"{path.name} does not match the published SHA-256 (corrupted download); "
                      "downloading it again.")
                path.unlink()
            if not path.exists():
                download_vectors(f"{HF_URL}/{name}", path, sha256=SHA256[name])
    for path in (args.checkpoint, args.vocab):
        if not path.exists():
            sys.exit(f"{path} not found. Run with --download.")

    tensors, root = load_layout(args.checkpoint)
    with open(args.vocab, encoding="utf-8") as f:
        words = [line.rstrip("\r\n") for line in f]
    while words and words[-1] == "":
        words.pop()

    print(f"Vocabulary: {len(words):,} lines in {args.vocab.name}")
    print("Tensors in the checkpoint:")
    for name, ref in tensors.items():
        print(f"  {name:40s} shape {ref.size}  storage {ref.storage['type']}")
    if args.list:
        return

    matrices = [n for n, r in tensors.items() if len(r.size) == 2 and r.size[0] == len(words)]
    if not matrices:
        sys.exit("No tensor has one row per vocabulary line; check vocab.txt.")
    if args.average:
        if len(matrices) != 2:
            sys.exit(f"--average needs exactly two embedding matrices, found {matrices}")
        chosen = "mean(" + ", ".join(matrices) + ")"
        matrix = (read_tensor(args.checkpoint, root, tensors[matrices[0]])
                  + read_tensor(args.checkpoint, root, tensors[matrices[1]])) / 2
    else:
        chosen = args.tensor or matrices[0]
        if chosen not in tensors:
            sys.exit(f"Unknown tensor {chosen}")
        matrix = read_tensor(args.checkpoint, root, tensors[chosen])

    bad = [i for i, w in enumerate(words) if not w or " " in w]
    if bad:
        print(f"Warning: {len(bad)} vocabulary entries are empty or contain spaces (e.g. lines {bad[:5]}); "
              "they are written with spaces replaced by '_'.", file=sys.stderr)
        words = [w.replace(" ", "_") if w else f"<empty_{i}>" for i, w in enumerate(words)]

    print(f"Exporting {chosen}: {matrix.shape[0]:,} x {matrix.shape[1]}, "
          f"mean norm {np.linalg.norm(matrix, axis=1).mean():.3f}, finite: {bool(np.isfinite(matrix).all())}")
    write_word2vec_binary(args.out, words, matrix)
    print(f"Saved word2vec binary to: {args.out}")


if __name__ == "__main__":
    main()
