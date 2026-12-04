import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_CACHE = Path("data/cache")


@dataclass
class Embedding:
    name: str
    words: list
    matrix: np.ndarray
    meta: dict = field(default_factory=dict)
    counts: np.ndarray = None

    def __post_init__(self):
        self.index = {}
        for i, word in enumerate(self.words):
            self.index.setdefault(word, i)

    @property
    def dim(self):
        return int(self.matrix.shape[1])

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        return word in self.index

    def rows(self, words):
        return np.array([self.index[w] for w in words], dtype=np.int64)

    def vectors(self, words):
        return np.asarray(self.matrix[self.rows(words)], dtype=np.float64)

    def frequent_rows(self, n):
        n = min(int(n), len(self))
        if self.counts is not None:
            return np.sort(np.argsort(-np.asarray(self.counts), kind="stable")[:n])
        return np.arange(n)

    def frequent_matrix(self, n):
        return np.asarray(self.matrix[self.frequent_rows(n)], dtype=np.float64)


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    format: str
    path: str = None
    resource: str = None
    filename: str = None
    max_words: int = None
    lowercase: bool = False
    meta: tuple = ()
    reduce_dim: int = None  # PCA-reduce to this many dimensions after loading (see pca_reduce)

    def meta_dict(self):
        return dict(self.meta)


LOADERS = {}
MODELS = {}


def register_loader(name):
    def wrap(fn):
        LOADERS[name] = fn
        return fn
    return wrap


def register_model(spec):
    MODELS[spec.name] = spec
    return spec


def open_text(path):
    path = str(path)
    # newline="\n": only "\n" ends a line, so a stray "\r" inside a token cannot split a vector line in two
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="\n")
    return open(path, "r", encoding="utf-8", errors="replace", newline="\n")


def drop_unsafe_words(words, matrix, counts):
    # The word cache is one word per line, so a word with a line break would shift every later row.
    keep = [i for i, w in enumerate(words) if not any(ch in w for ch in "\r\n\x0b\x0c\x1c\x1d\x1e\x85  ")]
    if len(keep) == len(words):
        return words, matrix, counts
    print(f"  dropped {len(words) - len(keep)} tokens containing line-break characters")
    keep = np.asarray(keep)
    return [words[i] for i in keep], matrix[keep], (counts[keep] if counts is not None else None)


def read_text_vectors(path, has_header, max_words=None):
    words, rows = [], []
    dim = None
    with open_text(path) as handle:
        if has_header:
            header = handle.readline().split()
            dim = int(header[1])
        for line in handle:
            parts = line.rstrip().split(" ")
            if dim is None:
                dim = len(parts) - 1
            if len(parts) < dim + 1:
                continue
            word = " ".join(parts[:-dim])
            if not word:
                continue
            try:
                vector = np.asarray(parts[-dim:], dtype=np.float32)
            except ValueError:
                continue
            words.append(word)
            rows.append(vector)
            if len(words) % 500000 == 0:
                print(f"  read {len(words):,} vectors", flush=True)
            if max_words and len(words) >= max_words:
                break
    if not rows:
        raise ValueError(f"no vectors read from {path}")
    return words, np.vstack(rows), None


@register_loader("glove")
def load_glove(path, max_words=None):
    return read_text_vectors(path, has_header=False, max_words=max_words)


@register_loader("word2vec_text")
def load_word2vec_text(path, max_words=None):
    return read_text_vectors(path, has_header=True, max_words=max_words)


@register_loader("fasttext_vec")
def load_fasttext_vec(path, max_words=None):
    return read_text_vectors(path, has_header=True, max_words=max_words)


def read_word2vec_bin(path, max_words=None):
    """word2vec C binary ('count dim' line, then 'word ' + dim float32 per word) without gensim."""
    opener = gzip.open if str(path).endswith(".gz") else open
    words, rows = [], []
    with opener(path, "rb") as handle:
        count, dim = map(int, handle.readline().split())
        n = min(count, max_words) if max_words else count
        nbytes = 4 * dim
        for _ in range(n):
            chars = bytearray()
            while True:
                ch = handle.read(1)
                if not ch or ch == b" ":
                    break
                if ch != b"\n":
                    chars += ch
            raw = handle.read(nbytes)
            if len(raw) < nbytes:
                break
            words.append(chars.decode("utf-8", errors="replace"))
            rows.append(np.frombuffer(raw, dtype="<f4"))
    if not rows:
        raise ValueError(f"no vectors read from {path}")
    return words, np.vstack(rows).astype(np.float32), None


@register_loader("word2vec_bin")
def load_word2vec_bin(path, max_words=None):
    try:
        from gensim.models import KeyedVectors
    except ImportError:
        return read_word2vec_bin(path, max_words)
    kv = KeyedVectors.load_word2vec_format(str(path), binary=True, limit=max_words)
    return list(kv.index_to_key), np.asarray(kv.vectors, dtype=np.float32), None


def pca_reduce(matrix, dim, fit_rows=100000):
    """Reduce dimensions the way fastText's fasttext.util.reduce_model does: eigenvectors of the
    covariance of the first `fit_rows` (most frequent) words after centring, then project the
    original, uncentred vectors onto the top `dim` of them, so the mean direction is kept.
    Unlike fastText (np.linalg.eig, unsorted), eigenvectors are sorted by eigenvalue."""
    X = np.asarray(matrix, dtype=np.float64)
    fit = X[:fit_rows] - X[:fit_rows].mean(axis=0)
    cov = fit.T @ fit / (len(fit) - 1)
    eigval, eigvec = np.linalg.eigh(cov)
    top = eigvec[:, np.argsort(eigval)[::-1][:dim]]
    return (X @ top).astype(np.float32)


@register_loader("gensim")
def load_gensim(path, max_words=None):
    from gensim.models import KeyedVectors
    from gensim.utils import SaveLoad
    obj = SaveLoad.load(str(path))
    kv = obj.wv if hasattr(obj, "wv") else obj
    if not isinstance(kv, KeyedVectors):
        raise TypeError(f"{path} is not a gensim model or KeyedVectors")
    words = list(kv.index_to_key)
    counts = None
    if "count" in getattr(kv, "expandos", {}):
        counts = np.asarray([kv.get_vecattr(w, "count") for w in words], dtype=np.int64)
    matrix = np.asarray(kv.vectors, dtype=np.float32)
    if max_words:
        words, matrix = words[:max_words], matrix[:max_words]
        counts = counts[:max_words] if counts is not None else None
    return words, matrix, counts


@register_loader("npz")
def load_npz(path, max_words=None):
    data = np.load(path, allow_pickle=False)
    words = [str(w) for w in data["words"]]
    matrix = np.asarray(data["matrix"], dtype=np.float32)
    counts = np.asarray(data["counts"]) if "counts" in data.files else None
    if max_words:
        words, matrix = words[:max_words], matrix[:max_words]
        counts = counts[:max_words] if counts is not None else None
    return words, matrix, counts


def lowercase_merge(words, matrix, counts):
    keep, seen = [], set()
    for i, word in enumerate(words):
        low = word.lower()
        if low not in seen:
            seen.add(low)
            keep.append(i)
    keep = np.asarray(keep)
    new_counts = counts[keep] if counts is not None else None
    return [words[i].lower() for i in keep], matrix[keep], new_counts


def resolve_path(spec, data_root):
    if spec.path:
        return Path(spec.path)
    if spec.resource:
        from download_data import ensure_file
        return ensure_file(spec.resource, spec.filename, data_root)
    raise ValueError(f"model {spec.name} has neither path nor resource")


def fingerprint(spec, path):
    stat = Path(path).stat()
    payload = {
        "path": str(Path(path).resolve()),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "format": spec.format,
        "max_words": spec.max_words,
        "lowercase": spec.lowercase,
    }
    if spec.reduce_dim:
        payload["reduce_dim"] = spec.reduce_dim  # only added when set, so existing cache keys are unchanged
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_paths(cache_dir, name):
    base = Path(cache_dir) / name
    return {
        "matrix": base.with_suffix(".npy"),
        "words": base.with_suffix(".words.txt"),
        "counts": base.with_suffix(".counts.npy"),
        "info": base.with_suffix(".json"),
    }


def read_cache(cache_dir, name, key):
    paths = cache_paths(cache_dir, name)
    if not all(paths[k].exists() for k in ("matrix", "words", "info")):
        return None
    info = json.loads(paths["info"].read_text())
    if info.get("fingerprint") != key:
        return None
    words = paths["words"].read_text(encoding="utf-8").split("\n")
    matrix = np.load(paths["matrix"], mmap_mode="r")
    counts = np.load(paths["counts"]) if paths["counts"].exists() else None
    if len(words) != matrix.shape[0]:
        return None
    return words, matrix, counts


def write_cache(cache_dir, name, key, words, matrix, counts):
    paths = cache_paths(cache_dir, name)
    paths["matrix"].parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["matrix"], np.asarray(matrix, dtype=np.float32))
    paths["words"].write_text("\n".join(words), encoding="utf-8")
    if counts is not None:
        np.save(paths["counts"], np.asarray(counts))
    paths["info"].write_text(json.dumps({"fingerprint": key, "n": len(words)}))


def load_embedding(spec, data_root="data/raw", cache_dir=DEFAULT_CACHE, use_cache=True):
    if isinstance(spec, str):
        spec = MODELS[spec]
    path = resolve_path(spec, data_root)
    key = fingerprint(spec, path)
    cached = read_cache(cache_dir, spec.name, key) if use_cache else None
    if cached is not None:
        words, matrix, counts = cached
    else:
        print(f"[{spec.name}] reading {path}")
        words, matrix, counts = LOADERS[spec.format](path, spec.max_words)
        words, matrix, counts = drop_unsafe_words(words, matrix, counts)
        if spec.lowercase:
            words, matrix, counts = lowercase_merge(words, matrix, counts)
        print(f"[{spec.name}] {len(words):,} words x {matrix.shape[1]} dims")
        if spec.reduce_dim:
            print(f"[{spec.name}] PCA-reducing {matrix.shape[1]} -> {spec.reduce_dim} dimensions")
            matrix = pca_reduce(matrix, spec.reduce_dim)
        if use_cache:
            write_cache(cache_dir, spec.name, key, words, matrix, counts)
            cached = read_cache(cache_dir, spec.name, key)
            if cached is None:
                print(f"[{spec.name}] WARNING: cache did not read back cleanly; using the in-memory copy")
            else:
                words, matrix, counts = cached
    meta = {"family": spec.name, "dim": None}
    meta.update(spec.meta_dict())
    meta["dim"] = int(matrix.shape[1])
    return Embedding(spec.name, words, matrix, meta, counts)


def from_arrays(name, words, matrix, counts=None, **meta):
    meta.setdefault("family", name)
    meta["dim"] = int(np.asarray(matrix).shape[1])
    return Embedding(name, list(words), np.asarray(matrix, dtype=np.float32), meta, counts)


for _dim in (50, 100, 200, 300):
    register_model(
        EmbeddingSpec(
            name=f"glove6b_{_dim}d",
            format="glove",
            resource="glove6b",
            filename=f"glove.6B.{_dim}d.txt",
            meta=(("family", "glove6b"), ("corpus", "6B"), ("algorithm", "glove"), ("source", "pretrained")),
        )
    )


# Extra English models for the final submission. All 300d, all cased in the file, so lowercase=True
# merges "Apple"/"apple" by keeping the first (most frequent) form. Every file lists words from most
# to least frequent, so the row index is the frequency rank.
for _name, _format, _resource, _filename, _meta in (
    # same training recipe as hn's cc.hi.300: only the language differs
    ("fasttext_cc_en_300", "fasttext_vec", "cc_en_300", "cc.en.300.vec.gz",
     (("family", "fasttext_cc"), ("corpus", "CommonCrawl+Wikipedia"), ("algorithm", "fasttext_cbow"), ("subword", True))),
    # same algorithm as GloVe 6B, 140x larger corpus
    ("glove840b_300d", "glove", "glove840b", "glove.840B.300d.txt",
     (("family", "glove840b"), ("corpus", "CommonCrawl 840B"), ("algorithm", "glove"), ("subword", False))),
    # different algorithm (skip-gram with negative sampling)
    ("word2vec_gnews_300d", "word2vec_bin", "word2vec_gnews", "word2vec-google-news-300.gz",
     (("family", "word2vec_gnews"), ("corpus", "GoogleNews 100B"), ("algorithm", "word2vec_sgns"), ("subword", False))),
    # the wiki-news pair differs only in subword information
    ("fasttext_wiki_news_300d", "fasttext_vec", "fasttext_wiki_news", "wiki-news-300d-1M.vec",
     (("family", "fasttext_wiki_news"), ("corpus", "Wikipedia+UMBC+news 16B"), ("algorithm", "fasttext"), ("subword", False))),
    ("fasttext_wiki_news_sub_300d", "fasttext_vec", "fasttext_wiki_news_sub", "wiki-news-300d-1M-subword.vec",
     (("family", "fasttext_wiki_news_sub"), ("corpus", "Wikipedia+UMBC+news 16B"), ("algorithm", "fasttext"), ("subword", True))),
):
    register_model(
        EmbeddingSpec(
            name=_name,
            format=_format,
            resource=_resource,
            filename=_filename,
            lowercase=True,
            meta=_meta + (("source", "pretrained"),),
        )
    )

EXTRA_MODELS = (
    "fasttext_cc_en_300",
    "glove840b_300d",
    "word2vec_gnews_300d",
    "fasttext_wiki_news_300d",
    "fasttext_wiki_news_sub_300d",
)


# Hindi models (vectors live in hn/Dataset/, see README). Only 300d releases exist, so the
# 50/100/200d versions are PCA reductions of the 300d vectors (pca_reduce, fastText's
# reduce_model method), not separately trained models. max_words = 400000 matches the
# GloVe 6B vocabulary size; every Hindi dataset word is within the top 140K of both models.
HN_DATASET_DIR = Path(__file__).resolve().parent.parent / "hn" / "Dataset"
HINDI_MODELS = {
    "fasttext_hi": ("fasttext_vec", HN_DATASET_DIR / "cc.hi.300.vec.gz",
                    (("family", "fasttext_cc_hi"), ("corpus", "common_crawl+wikipedia"),
                     ("algorithm", "fasttext_cbow_subword"), ("language", "hi"))),
    "w2v_hi": ("word2vec_bin", HN_DATASET_DIR / "word2vec-hindi" / "hi_word2vec_abhishek_300.bin",
               (("family", "w2v_abhishek_hi"), ("corpus", "hi_wikipedia+iitb+kaggle+bible"),
                ("algorithm", "word2vec_sgns"), ("language", "hi"))),
}
for _prefix, (_fmt, _path, _meta) in HINDI_MODELS.items():
    for _dim in (50, 100, 200, 300):
        register_model(
            EmbeddingSpec(
                name=f"{_prefix}_{_dim}d",
                format=_fmt,
                path=str(_path),
                max_words=400000,
                reduce_dim=None if _dim == 300 else _dim,
                meta=_meta + (("source", "pretrained" if _dim == 300 else "pretrained_pca_reduced"),),
            )
        )
