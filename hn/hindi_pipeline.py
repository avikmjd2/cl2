"""Shared Hindi analysis pipeline, used by hn/FastText/main.py and hn/Word2Vec/main.py.

Measures, preprocessing (raw, l2, center, abtt), geometry statistics, the
removal curve (E3) and the bootstrap all come from the English modules in
eng/, so a number here means the same thing as in the English results, and
the two Hindi models are analysed by exactly the same code.

Two parts:

1. Dataset part (Hin-RG63 by default; --dataset hin_ws353 for Hindi WordSim-353): per-pair scores and a correlation table
   (Spearman rho with BCa 95% interval, Pearson r, gap to cosine) for every
   measure and preprocessing, plus the E3 removal curve on the pairs.

2. Space part (no dataset involved): geometry of the N most frequent words
   (top-PC share, effective rank, mean cosine of random pairs = shared offset)
   after each preprocessing and after each removal step.

KL and JS divergence (softmax of the vectors) are not used: on these vectors
they rank pairs the same way as Euclidean distance (rank correlation 0.999).

Outputs (in --out-dir):
  pair_scores.csv                    raw score of every measure for every pair (raw vectors)
  pair_scores_by_preprocessing.csv   the same for every preprocessing (used by compare_models.py)
  correlations.csv                   rho / r / gap-to-cosine per measure and preprocessing
  geometry.csv                       geometry of the space per preprocessing
  removal.csv                        E3: cosine rho, comparator rho and gap per removal step
  removal_geometry.csv               E3: geometry of the space per removal step
  config.json                        settings used

Vector formats (--format auto picks by extension and header):
  text     word2vec / fastText text (.vec, .txt, optionally .gz), with or without a "count dim" header
  binary   word2vec C binary (.bin, optionally .gz)
  gensim   gensim Word2Vec / KeyedVectors saved with .save() (.model, .kv, .wv; needs gensim)
All of these store words in frequency order, so the first N words are the N most frequent.
"""

import argparse
import gzip
import hashlib
import http.client
import json
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HN_DIR = Path(__file__).resolve().parent
ENG_DIR = HN_DIR.parent / "eng"
if str(ENG_DIR) not in sys.path:
    sys.path.insert(0, str(ENG_DIR))

from e3e5 import GeometryConfig, removal_specs  # noqa: E402
from embeddings import Embedding  # noqa: E402
from geometry import GEOMETRY_METRICS, geometry_stats  # noqa: E402
from measures import MEASURES  # noqa: E402
from metrics import RankCorrelation, Resampler, paired_difference, stable_seed, summarise  # noqa: E402
from preprocess import fit_preprocessor  # noqa: E402

# Word-similarity datasets, selected with --dataset <name> (or a file path plus --dataset-name).
#   hin_rg63   Hindi RG-65 (63 pairs, ratings 0-4)
#   hin_ws353  Hindi WordSim-353 subset (235 pairs, ratings 0-10), file Hindi-WS.txt from
#              github.com/syedsarfarazakhtar/Word-Similarity-Datasets-for-Indian-Languages (IIIT-H).
#              The repo's paper (Akhtar et al., 2017, LAW) covers six other languages, not Hindi,
#              so how this file was translated and rated is undocumented. Scores are multiples of
#              0.2 (an average of 5 ratings?), unlike the paper's 8 raters.
DATASETS = {
    "hin_rg63": HN_DIR / "Dataset" / "Hin-RG63.txt",
    "hin_ws353": HN_DIR / "Dataset" / "Hin-WS353.txt",
}
DEFAULT_DATASET = "hin_rg63"
DATASET_PATH = DATASETS[DEFAULT_DATASET]
DATASET_NAME = DEFAULT_DATASET

# Measures compared across languages. All definitions come from eng/measures.py.
DEFAULT_MEASURES = ("cosine", "dot", "euclidean", "manhattan", "spearman_vec")

NUKTA = "़"


# Text processing

def normalize(word):
    """Clean up Hindi words so their Unicode representation is consistent."""
    return unicodedata.normalize("NFC", word.strip())


def remove_nukta(word):
    """Return another spelling of the word without the Devanagari nukta."""
    word = unicodedata.normalize("NFD", word).replace(NUKTA, "")
    return unicodedata.normalize("NFC", word)


# Dataset

def load_dataset(file_path):
    """Read 'word1 word2 score' lines, separated by commas, tabs or spaces."""
    word_pairs = []
    with open(file_path, encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            parts = line.replace(",", " ").split()
            if not parts:
                continue
            if len(parts) != 3:
                print(f"Warning: line {line_number} does not have three fields. Skipping it.", file=sys.stderr)
                continue
            word1, word2, score = parts
            try:
                score = float(score)
            except ValueError:
                continue  # header row
            if "?" in word1 + word2:
                sys.exit(f"{file_path} line {line_number}: words stored as '?' (file is not UTF-8). "
                         "Use a UTF-8 copy of the dataset.")
            word_pairs.append((normalize(word1), normalize(word2), score))
    return word_pairs


def resolve_dataset(args, default_out):
    """Turn --dataset (a name from DATASETS or a path) into (path, name, out_dir)."""
    if args.dataset in DATASETS:
        path, name = DATASETS[args.dataset], args.dataset
    else:
        path = Path(args.dataset)
        name = path.stem.lower().replace("-", "_")
    if args.dataset_name:
        name = args.dataset_name
    # Hin-RG63 keeps the original results folder; every other dataset gets a subfolder.
    out_dir = args.out_dir or (default_out if name == DEFAULT_DATASET else default_out / name)
    return path, name, out_dir


# Vector readers. Each yields (word, get_vector) in file (= frequency) order.

def sha256_of(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def download_vectors(url, destination, retries=50, chunk=1 << 20, sha256=None):
    """Download url to destination, resuming from destination.part after network errors.

    Large downloads over an unstable connection (resets, DNS hiccups) continue where
    they stopped instead of starting over; rerunning the script also resumes.
    If sha256 is given, the finished file is checked and deleted when it does not match.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_file = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading:\n{url}\nSaving file to: {destination}")

    total = None
    for attempt in range(1, retries + 1):
        done = temp_file.stat().st_size if temp_file.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        if done:
            request.add_header("Range", f"bytes={done}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if done and response.status != 206:
                    done = 0  # server ignored the Range header: start again
                length = response.headers.get("Content-Length")
                if length is not None:
                    total = done + int(length)
                with open(temp_file, "ab" if done else "wb") as out:
                    while True:
                        data = response.read(chunk)
                        if not data:
                            break
                        out.write(data)
                        done += len(data)
                        if total:
                            print(f"\rDownloaded {done / 1e6:,.0f} MB of {total / 1e6:,.0f} MB "
                                  f"({done * 100 / total:.1f}%)", end="", flush=True)
            if total is None or done >= total:
                break
        except urllib.error.HTTPError as e:
            if e.code == 416 and temp_file.exists():  # already complete
                break
            if e.code < 500 and e.code != 429:
                raise
            error = e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            error = e
        else:
            continue  # connection closed early without an error: resume
        wait = min(60, 2 * attempt)
        print(f"\nNetwork error ({error}); retry {attempt}/{retries} in {wait}s, resuming at "
              f"{(temp_file.stat().st_size if temp_file.exists() else 0) / 1e6:,.0f} MB", file=sys.stderr)
        time.sleep(wait)
    else:
        sys.exit(f"\nDownload failed after {retries} attempts. Rerun the same command to resume from {temp_file}.")

    if sha256:
        print("\nChecking SHA-256...")
        actual = sha256_of(temp_file)
        if actual != sha256:
            temp_file.unlink()
            sys.exit(f"Downloaded file is corrupted (SHA-256 {actual}, expected {sha256}). "
                     "It was deleted; rerun the same command to download it again.")
    temp_file.replace(destination)
    print("\nDownload completed.")


def read_text(file_path):
    """word2vec / fastText text format."""
    opener = gzip.open if str(file_path).endswith(".gz") else open
    with opener(file_path, "rt", encoding="utf-8", errors="ignore") as file:
        dim = None
        for line in file:
            parts = line.rstrip().split(" ")
            if dim is None:
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    continue  # header: vocabulary size and dimension
                dim = len(parts) - 1
            if len(parts) < dim + 1:
                continue
            yield " ".join(parts[:-dim]), (lambda p=parts, d=dim: np.asarray(p[-d:], dtype=np.float64))


def read_binary(file_path):
    """word2vec C binary format: 'count dim\\n' then, per word, 'word ' + dim float32 values."""
    opener = gzip.open if str(file_path).endswith(".gz") else open
    with opener(file_path, "rb") as file:
        count, dim = map(int, file.readline().split())
        nbytes = 4 * dim
        for _ in range(count):
            chars = bytearray()
            while True:
                ch = file.read(1)
                if not ch:
                    return
                if ch == b" ":
                    break
                if ch != b"\n":  # some writers put a newline after each vector
                    chars += ch
            raw = file.read(nbytes)
            if len(raw) < nbytes:
                return
            word = chars.decode("utf-8", errors="ignore")
            yield word, (lambda r=raw: np.frombuffer(r, dtype="<f4").astype(np.float64))


def read_gensim(file_path):
    """gensim Word2Vec or KeyedVectors saved with .save(); index_to_key is in frequency order."""
    try:
        from gensim.models import KeyedVectors, Word2Vec
    except ImportError:
        sys.exit("This file needs gensim to load: pip install gensim")
    try:
        kv = Word2Vec.load(str(file_path)).wv
    except Exception:
        kv = KeyedVectors.load(str(file_path))
    vectors = kv.vectors
    for i, word in enumerate(kv.index_to_key):
        yield word, (lambda i=i: np.asarray(vectors[i], dtype=np.float64))


def detect_format(file_path):
    name = str(file_path).lower()
    stem = name[:-3] if name.endswith(".gz") else name
    if stem.endswith((".model", ".kv", ".wv")):
        return "gensim"
    if stem.endswith(".bin"):
        # C binary starts with an ASCII "count dim" line; a gensim pickle does not.
        opener = gzip.open if name.endswith(".gz") else open
        with opener(file_path, "rb") as f:
            head = f.readline(100).split()
        if len(head) == 2 and all(h.isdigit() for h in head):
            return "binary"
        return "gensim"
    return "text"


READERS = {"text": read_text, "binary": read_binary, "gensim": read_gensim}


def load_vectors(file_path, required_words, n_frequent, model_name, meta, fmt="auto", lowercase=False):
    """Load the first n_frequent words plus every required word into an eng Embedding.

    lowercase=True lowercases every word and keeps the first (most frequent) of the forms that
    collide, like lowercase_merge in eng/embeddings.py; use it for cased English vectors.

    The first rows are the frequent words, so frequent_matrix(n) gives the same
    sample the English code uses.
    """
    fmt = detect_format(file_path) if fmt == "auto" else fmt
    print(f"Vector format: {fmt}")
    required_words = set(required_words)
    words_to_find = required_words | {remove_nukta(w) for w in required_words}

    words, vectors, seen, found = [], [], set(), set()

    def all_found():
        return all(w in found or remove_nukta(w) in found for w in required_words)

    for line_number, (word, get_vector) in enumerate(READERS[fmt](file_path), 1):
        if line_number % 250000 == 0:
            print(f"\rScanned {line_number:,} words. Found {len(found)} dataset words.", end="", flush=True)
        word = normalize(word)
        if lowercase:
            word = word.lower()
        frequent = len(words) < n_frequent
        wanted = word in words_to_find and word not in found
        if not (frequent or wanted) or word in seen or not word:
            continue
        try:
            vec = get_vector()
        except ValueError:
            continue
        words.append(word)
        vectors.append(vec)
        seen.add(word)
        if word in words_to_find:
            found.add(word)
        if len(words) >= n_frequent and all_found():
            break
    print()

    if not words:
        sys.exit(f"No vectors read from {file_path} (format {fmt}). Try --format.")
    n_freq = min(n_frequent, len(words))
    matrix = np.vstack(vectors)
    emb = Embedding(
        name=model_name,
        words=words,
        matrix=matrix,
        meta=dict(meta, dim=int(matrix.shape[1]), language="hi", format=fmt, n_frequent_loaded=n_freq),
    )
    return emb, n_freq


def resolve(word, emb):
    """Word as stored in the embedding, trying the spelling without nukta; None if missing."""
    if word in emb:
        return word
    alt = remove_nukta(word)
    return alt if alt in emb else None


# Analysis

def pair_matrices(pre, emb, w1, w2):
    return pre.transform(emb.vectors(w1)), pre.transform(emb.vectors(w2))


def fit(spec, emb, n_stats, cfg, *extra):
    return fit_preprocessor(spec, emb, n_stats, seed=stable_seed(cfg.eval.seed, emb.name, spec, *extra))


def correlation_rows(emb, kept, w1, w2, human, measures, cfg, rc, use_bca, n_stats, dataset_name=DATASET_NAME):
    ev = cfg.eval
    rows, pair_rows = [], []
    for pre_spec in cfg.geometry_preprocessings:
        pre = fit(pre_spec, emb, n_stats, cfg)
        U, V = pair_matrices(pre, emb, w1, w2)
        scores = {m: MEASURES[m].score(U, V) for m in measures}
        rhos = {m: rc(s) for m, s in scores.items()}

        block = pd.DataFrame({"preprocessing": pre_spec, "word1": [k[0] for k in kept],
                              "word2": [k[1] for k in kept], "human": human})
        for m in measures:
            block[m] = MEASURES[m].raw(U, V)
        pair_rows.append(block)

        for m in measures:
            s = summarise(rhos[m], use_bca, ev.alpha)
            r, r_p = pearsonr(human, scores[m])
            row = {
                "model": emb.name, "dataset": dataset_name, "n_used": len(human),
                "preprocessing": pre_spec, "preprocess_param": pre.param_value(),
                "measure": m, "family": MEASURES[m].family,
                "rho": s["value"], "rho_lo": s["lo"], "rho_hi": s["hi"],
                "rho_p": spearmanr(human, scores[m]).pvalue,
                "pearson_r": r, "pearson_p": r_p, "ci_method": s["ci_method"],
            }
            if m != cfg.reference and cfg.reference in rhos:
                d = paired_difference(rhos[m], rhos[cfg.reference], use_bca, ev.alpha)
                row.update({"diff_vs_cosine": d["diff"], "diff_lo": d["lo"], "diff_hi": d["hi"],
                            "diff_p": d["p"], "verdict": d["verdict"]})
            rows.append(row)
    return rows, pd.concat(pair_rows, ignore_index=True)


def geometry_and_removal(emb, n_stats, cfg, pairs=None, dataset_name=DATASET_NAME):
    """Geometry per preprocessing and per removal step; if pairs are given, also the removal curve.

    Mirrors eng/e3e5.py run_e3e5 for one model.
    """
    ev = cfg.eval
    sample = emb.frequent_matrix(n_stats)
    geo_seed = stable_seed(ev.seed, "geometry")
    base = {"model": emb.name, "dim": emb.dim, "n_words": len(sample)}

    geometry_rows = []
    for pre_spec in cfg.geometry_preprocessings:
        pre = fit(pre_spec, emb, n_stats, cfg)
        row = dict(base, preprocessing=pre_spec, preprocess_param=pre.param_value())
        row.update(geometry_stats(pre.transform(sample), cfg.geometry_pairs, geo_seed))
        geometry_rows.append(row)

    fitted, geo_cache, removal_geo_rows = {}, {}, []
    for method, stage, d, spec, r in removal_specs(cfg):
        key = (spec, r)
        if key not in fitted:
            fitted[key] = fit(spec, emb, n_stats, cfg, r)
            geo_cache[key] = geometry_stats(fitted[key].transform(sample), cfg.geometry_pairs, geo_seed)
        row = dict(base, method=method, stage=stage, d=d, seed=r)
        row.update({k: geo_cache[key][k] for k in GEOMETRY_METRICS})
        removal_geo_rows.append(row)

    removal_rows = []
    if pairs is not None:
        w1, w2, rc, use_bca = pairs
        cache = {}
        for method, stage, d, spec, r in removal_specs(cfg):
            key = (spec, r)
            if key not in cache:
                U, V = pair_matrices(fitted[key], emb, w1, w2)
                ref = rc(MEASURES[cfg.reference].score(U, V))
                comp = rc(MEASURES[cfg.comparator].score(U, V))
                cache[key] = (ref, comp, paired_difference(comp, ref, use_bca, ev.alpha))
            ref, comp, diff = cache[key]
            removal_rows.append(dict(
                base, dataset=dataset_name, n_used=len(w1), method=method, stage=stage, d=d, seed=r,
                cosine_rho=ref["point"], comparator=cfg.comparator, comparator_rho=comp["point"],
                gap=diff["diff"], gap_lo=diff["lo"], gap_hi=diff["hi"],
            ))
    return geometry_rows, removal_geo_rows, removal_rows


def removal_summary(df, value_cols):
    """Average random-direction seeds so each (method, stage, d) is one row."""
    return df.groupby(["method", "stage", "d"], sort=False)[value_cols].mean().reset_index()


# Command line

def build_parser(description, default_vectors, default_out, download_url=None, vectors_required=False):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vectors", "--glove", dest="vectors",
                        default=None if vectors_required else str(default_vectors),
                        required=vectors_required, help="Path to the word vector file")
    parser.add_argument("--format", choices=["auto", *READERS], default="auto",
                        help="Vector file format (default: guess from extension and header)")
    if download_url:
        parser.add_argument("--download", action="store_true", help="Download the vectors if the file is missing")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help=f"Dataset name ({', '.join(DATASETS)}) or path to a 'word1 word2 score' file "
                             f"(default: {DEFAULT_DATASET})")
    parser.add_argument("--dataset-name", default=None, help="Label for a dataset given as a path")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help=f"Directory for the CSV outputs (default: {default_out} for {DEFAULT_DATASET}, "
                             f"{default_out}/<dataset> otherwise)")
    parser.set_defaults(default_out=Path(default_out))
    parser.add_argument("--measures", nargs="+", default=list(DEFAULT_MEASURES),
                        help=f"Measures from eng/measures.py (available: {', '.join(MEASURES)})")
    parser.add_argument("--n-stats", type=int, default=50000,
                        help="Number of most frequent words used for the mean, PCs and geometry (English: 50000)")
    parser.add_argument("--n-boot", type=int, default=None, help="Bootstrap resamples (English: 1000)")
    parser.add_argument("--geometry-only", action="store_true",
                        help="Only the space part (geometry and removal geometry); no dataset needed")
    parser.add_argument("--show-pairs", action="store_true", help="Print the score of every pair")
    parser.add_argument("--lowercase", action="store_true",
                        help="Lowercase vector and dataset words, keeping the most frequent form "
                             "(for cased English vectors such as cc.en.300; same as eng/embeddings.py)")
    return parser


def run(args, model_name, meta, download_url=None):
    unknown = [m for m in args.measures if m not in MEASURES]
    if unknown:
        sys.exit(f"Unknown measure(s): {', '.join(unknown)}. Available: {', '.join(MEASURES)}")

    cfg = GeometryConfig()
    cfg.eval.n_stats = args.n_stats
    if args.n_boot is not None:
        cfg.eval.n_boot = args.n_boot
    measures = list(dict.fromkeys([cfg.reference, *args.measures, cfg.comparator]))
    dataset_path, dataset_name, args.out_dir = resolve_dataset(args, args.default_out)

    word_pairs = []
    if not args.geometry_only:
        word_pairs = load_dataset(dataset_path)
        if getattr(args, "lowercase", False):
            word_pairs = [(a.lower(), b.lower(), h) for a, b, h in word_pairs]
        print(f"\nLoaded {len(word_pairs)} word pairs from {dataset_name} ({dataset_path}).")
    required = {w for w1, w2, _ in word_pairs for w in (w1, w2)}

    if not Path(args.vectors).exists():
        if download_url and getattr(args, "download", False):
            download_vectors(download_url, args.vectors)
        else:
            hint = "\nRun with --download to get the vectors." if download_url else ""
            sys.exit(f"Vector file not found: {args.vectors}{hint}")

    print(f"\nLoading the {args.n_stats:,} most frequent words and the dataset words...")
    emb, n_stats = load_vectors(args.vectors, required, args.n_stats, model_name, meta, args.format,
                                lowercase=getattr(args, "lowercase", False))
    print(f"Loaded {len(emb):,} vectors of dimension {emb.dim} ({n_stats:,} frequent words).")
    if n_stats < args.n_stats:
        print(f"Warning: the file has only {n_stats:,} words, fewer than --n-stats.", file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    # Dataset part
    pairs = None
    coverage = None
    if word_pairs:
        kept, missing = [], set()
        for w1, w2, h in word_pairs:
            r1, r2 = resolve(w1, emb), resolve(w2, emb)
            if r1 is None:
                missing.add(w1)
            if r2 is None:
                missing.add(w2)
            if r1 is not None and r2 is not None:
                kept.append((w1, w2, r1, r2, h))
        coverage = {"pairs_total": len(word_pairs), "pairs_covered": len(kept), "missing_words": sorted(missing)}
        print(f"\nPairs covered: {len(kept)} / {len(word_pairs)}")
        if missing:
            print(f"Words missing from the vocabulary ({len(missing)}): {', '.join(sorted(missing))}")

        if len(kept) < 6:
            print("Not enough covered pairs for correlations; running the space part only.")
        else:
            w1 = [k[2] for k in kept]
            w2 = [k[3] for k in kept]
            human = np.array([k[4] for k in kept])
            use_bca = len(kept) < cfg.eval.bca_below
            rs = Resampler(len(kept), cfg.eval.n_boot, stable_seed(cfg.eval.seed, dataset_name), jackknife=use_bca)
            rc = RankCorrelation(human, rs)
            pairs = (w1, w2, rc, use_bca)

            rows, pair_df = correlation_rows(emb, kept, w1, w2, human, measures, cfg, rc, use_bca, n_stats,
                                             dataset_name)
            corr = pd.DataFrame(rows)
            corr.to_csv(args.out_dir / "correlations.csv", index=False, encoding="utf-8-sig")
            pair_df.to_csv(args.out_dir / "pair_scores_by_preprocessing.csv", index=False,
                           encoding="utf-8-sig", float_format="%.6f")
            raw_pairs = pair_df[pair_df["preprocessing"] == "raw"].drop(columns="preprocessing")
            raw_pairs.to_csv(args.out_dir / "pair_scores.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
            if args.show_pairs:
                print("\n" + raw_pairs.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

            print(f"\nCorrelation with human judgments ({dataset_name}, n ={len(kept)}; "
                  f"{corr['ci_method'].iloc[0]} 95% CI; distances negated so higher = more similar)")
            show = corr[["preprocessing", "measure", "rho", "rho_lo", "rho_hi", "pearson_r",
                         "diff_vs_cosine", "diff_lo", "diff_hi", "verdict"]]
            print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Space part (and removal curve if pairs exist)
    print(f"\nGeometry and removal (E3) on the {n_stats:,} most frequent words...")
    geometry, removal_geo, removal = geometry_and_removal(emb, n_stats, cfg, pairs, dataset_name)
    geometry = pd.DataFrame(geometry)
    removal_geo = pd.DataFrame(removal_geo)
    geometry.to_csv(args.out_dir / "geometry.csv", index=False)
    removal_geo.to_csv(args.out_dir / "removal_geometry.csv", index=False)

    print("\nGeometry of the space (pc1_share_x_d, top10_share_x_d: 1 = even, larger = lopsided; "
          "eff_rank_ratio: 1 = even; mean_rand_cos: shared offset, 0 = none)")
    print(geometry[["preprocessing", "preprocess_param", "pc1_share_x_d", "top10_share_x_d", "eff_rank_ratio",
                    "mean_rand_cos", "pc1_share_uncentered", "mean_norm", "norm_cv"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nGeometry along the removal curve (random directions: mean over seeds)")
    print(removal_summary(removal_geo, ["pc1_share_x_d", "eff_rank_ratio", "mean_rand_cos"])
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if removal:
        removal = pd.DataFrame(removal)
        removal.to_csv(args.out_dir / "removal.csv", index=False)
        print(f"\nRemoval curve on {dataset_name}:cosine rho and gap ({cfg.comparator} - cosine)")
        print(removal_summary(removal, ["cosine_rho", "comparator_rho", "gap", "gap_lo", "gap_hi"])
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    config = {
        "model": emb.name, "meta": emb.meta, "vectors": str(args.vectors),
        "dataset": None if args.geometry_only else str(dataset_path),
        "dataset_name": None if args.geometry_only else dataset_name, "coverage": coverage,
        "lowercase": getattr(args, "lowercase", False), "measures": measures, "n_stats_requested": args.n_stats, "n_stats_used": n_stats,
        "geometry": {k: v for k, v in asdict(cfg).items() if k != "eval"}, "eval": asdict(cfg.eval),
    }
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str, ensure_ascii=False)
    print(f"\nResults saved to: {args.out_dir}")
