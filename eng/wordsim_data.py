import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SIMLEX_MIN_RATERS = 36
SIMLEX_RAW_SCALE = (0.0, 6.0)
TARGET_SCALE = (0.0, 10.0)


@dataclass
class WordSimDataset:
    name: str
    kind: str
    language: str
    word1: np.ndarray
    word2: np.ndarray
    score: np.ndarray
    se: np.ndarray = None
    se_alt: np.ndarray = None
    extra: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.score)

    def keys(self):
        return [pair_key(a, b) for a, b in zip(self.word1, self.word2)]

    def words(self):
        return set(self.word1) | set(self.word2)

    def subset(self, index):
        index = np.asarray(index, dtype=np.int64)
        pick = lambda a: None if a is None else a[index]
        return WordSimDataset(
            name=self.name,
            kind=self.kind,
            language=self.language,
            word1=self.word1[index],
            word2=self.word2[index],
            score=self.score[index],
            se=pick(self.se),
            se_alt=pick(self.se_alt),
            extra={k: v[index] for k, v in self.extra.items()},
            info=dict(self.info),
        )


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    kind: str
    language: str
    loader: object


DATASETS = {}


def register_dataset(name, kind, language="en"):
    def wrap(fn):
        DATASETS[name] = DatasetSpec(name, kind, language, fn)
        return fn
    return wrap


def normalise_word(word, lowercase=True):
    word = str(word).strip()
    if lowercase:
        word = word.lower()
    if not word or any(ch.isspace() for ch in word):
        return None
    return word


def pair_key(a, b):
    return tuple(sorted((a, b)))


def rescale(values, source, target=TARGET_SCALE):
    lo, hi = source
    tlo, thi = target
    return tlo + (np.asarray(values, dtype=np.float64) - lo) * (thi - tlo) / (hi - lo)


def rescale_spread(values, source, target=TARGET_SCALE):
    return np.asarray(values, dtype=np.float64) * (target[1] - target[0]) / (source[1] - source[0])


def build_dataset(spec, rows, scale, se=None, se_alt=None, extra=None, info=None, lowercase=True):
    extra = extra or {}
    keep, seen, dropped_words, duplicates = [], set(), 0, 0
    clean1, clean2 = [], []
    for i, (a, b, _) in enumerate(rows):
        na, nb = normalise_word(a, lowercase), normalise_word(b, lowercase)
        if na is None or nb is None:
            dropped_words += 1
            continue
        key = pair_key(na, nb)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        keep.append(i)
        clean1.append(na)
        clean2.append(nb)
    keep = np.asarray(keep, dtype=np.int64)
    scores = rescale([rows[i][2] for i in keep], scale)
    pick = lambda a: None if a is None else np.asarray(a, dtype=np.float64)[keep]
    meta = {
        "n_original": len(rows),
        "n_dropped_words": dropped_words,
        "n_duplicates": duplicates,
        "n_clean": len(keep),
        "source_scale": scale,
    }
    meta.update(info or {})
    return WordSimDataset(
        name=spec.name,
        kind=spec.kind,
        language=spec.language,
        word1=np.asarray(clean1, dtype=object),
        word2=np.asarray(clean2, dtype=object),
        score=scores,
        se=pick(se),
        se_alt=pick(se_alt),
        extra={k: np.asarray(v, dtype=object)[keep] for k, v in extra.items()},
        info=meta,
    )


def find_file(resource, filename, data_root):
    from download_data import ensure_file
    return ensure_file(resource, filename, data_root)


def read_table(path, delimiter, header):
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    if header:
        return [c.strip() for c in rows[0]], rows[1:]
    return None, rows


def to_float(text):
    try:
        return float(str(text).strip())
    except ValueError:
        return None


@register_dataset("simlex999", kind="similarity")
def load_simlex999(data_root="data/raw", n_raters=SIMLEX_MIN_RATERS, sd_scale=SIMLEX_RAW_SCALE):
    path = find_file("simlex999", "SimLex-999.txt", data_root)
    header, rows = read_table(path, "\t", header=True)
    col = {name: i for i, name in enumerate(header)}
    records, sds, pos = [], [], []
    for r in rows:
        score = to_float(r[col["SimLex999"]])
        if score is None:
            continue
        records.append((r[col["word1"]], r[col["word2"]], score))
        sds.append(to_float(r[col["SD(SimLex)"]]) if "SD(SimLex)" in col else np.nan)
        pos.append(r[col["POS"]] if "POS" in col else "")
    sds = np.asarray([np.nan if s is None else s for s in sds], dtype=np.float64)
    assumed_scale = tuple(sd_scale)
    note = f"SD assumed on {assumed_scale[0]:g}-{assumed_scale[1]:g} scale"
    max_possible = (assumed_scale[1] - assumed_scale[0]) / 2
    if np.nanmax(sds) > max_possible:
        assumed_scale = TARGET_SCALE
        note = f"SD exceeds {max_possible:g}, so it cannot be on the raw 0-6 scale; treated as 0-10"
        print(f"[simlex999] {note}")
    sd10 = rescale_spread(sds, assumed_scale)
    se = sd10 / np.sqrt(n_raters)
    se_alt = sd10 / np.sqrt(max(1, n_raters // 2))
    info = {
        "se_method": f"SD/sqrt({n_raters}) with SD rescaled to 0-10; {note}",
        "se_alt_method": f"SD/sqrt({max(1, n_raters // 2)})",
        "sd_max_raw": float(np.nanmax(sds)),
        "sd_median_raw": float(np.nanmedian(sds)),
    }
    spec = DATASETS["simlex999"]
    return build_dataset(spec, records, TARGET_SCALE, se=se, se_alt=se_alt, extra={"pos": pos}, info=info)


def ws353_rater_se(data_root):
    ratings = {}
    for filename in ("set1.csv", "set2.csv"):
        try:
            path = find_file("wordsim353", filename, data_root)
        except FileNotFoundError:
            continue
        _, rows = read_table(path, ",", header=True)
        for r in rows:
            a, b = normalise_word(r[0]), normalise_word(r[1])
            if a is None or b is None:
                continue
            values = [to_float(v) for v in r[3:]]
            values = [v for v in values if v is not None]
            if values:
                ratings.setdefault(pair_key(a, b), []).extend(values)
    se = {}
    for key, values in ratings.items():
        values = np.asarray(values, dtype=np.float64)
        if len(values) > 1:
            se[key] = float(values.std(ddof=1) / np.sqrt(len(values)))
    return se


def attach_ws_se(records, se_map):
    out = []
    for a, b, _ in records:
        na, nb = normalise_word(a), normalise_word(b)
        if na is None or nb is None:
            out.append(np.nan)
        else:
            out.append(se_map.get(pair_key(na, nb), np.nan))
    return np.asarray(out, dtype=np.float64)


def load_ws_file(spec_name, resource, filename, delimiter, header, data_root):
    path = find_file(resource, filename, data_root)
    _, rows = read_table(path, delimiter, header=header)
    records = []
    for r in rows:
        score = to_float(r[2]) if len(r) > 2 else None
        if score is not None:
            records.append((r[0], r[1], score))
    se_map = ws353_rater_se(data_root)
    se = attach_ws_se(records, se_map) if se_map else None
    info = {
        "se_method": "std(individual raters, ddof=1)/sqrt(k) from set1/set2" if se_map else "unavailable",
        "n_se_missing": int(np.isnan(se).sum()) if se is not None else len(records),
    }
    return build_dataset(DATASETS[spec_name], records, TARGET_SCALE, se=se, info=info)


@register_dataset("ws353", kind="mixed")
def load_ws353(data_root="data/raw"):
    return load_ws_file("ws353", "wordsim353", "combined.csv", ",", True, data_root)


@register_dataset("ws353_sim", kind="similarity")
def load_ws353_sim(data_root="data/raw"):
    return load_ws_file("ws353_sim", "wordsim353_simrel", "wordsim_similarity_goldstandard.txt", "\t", False, data_root)


@register_dataset("ws353_rel", kind="relatedness")
def load_ws353_rel(data_root="data/raw"):
    return load_ws_file("ws353_rel", "wordsim353_simrel", "wordsim_relatedness_goldstandard.txt", "\t", False, data_root)


RG65_SCALE = (0.0, 4.0)


@register_dataset("rg65", kind="similarity")
def load_rg65(data_root="data/raw"):
    """Rubenstein & Goodenough (1965): 65 noun pairs rated 0-4 (rescaled to 0-10).

    Hin-RG63 (hn/Dataset/) is the Hindi translation of these pairs, so this is the English
    side of the same-pairs comparison. No per-pair rater spread is published, so se is None.
    """
    path = find_file("rg65", "EN-RG-65.txt", data_root)
    _, rows = read_table(path, "\t", header=False)
    records = []
    for r in rows:
        score = to_float(r[2]) if len(r) > 2 else None
        if score is not None:
            records.append((r[0], r[1], score))
    info = {"se_method": "unavailable (no rater data)"}
    return build_dataset(DATASETS["rg65"], records, RG65_SCALE, info=info)


# Hindi datasets (files in hn/Dataset/). Words are NFC-normalised; scores rescaled to 0-10.
#   hin_rg63   Hindi RG-65 (63 pairs, 0-4)
#   hin_ws353  Hindi WordSim-353 subset (235 pairs, 0-10; one pair repeats in reverse order and is
#              dropped as a duplicate, as for English, leaving 234)
#   hin_ws353_sim / hin_ws353_rel  its pairs whose English source pair is in the WS-353 similarity /
#              relatedness subset (Agirre et al., 2009), via hn/Dataset/mappings/hin_ws353_to_ws353.csv
HN_DATASET_DIR = Path(__file__).resolve().parent.parent / "hn" / "Dataset"


def _hindi_rows(path, sep=None):
    import unicodedata
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.replace(",", " ").split() if sep == "," else line.split()
            if len(parts) == 3 and to_float(parts[2]) is not None:
                rows.append((unicodedata.normalize("NFC", parts[0]), unicodedata.normalize("NFC", parts[1]),
                             to_float(parts[2])))
    return rows


@register_dataset("hin_rg63", kind="similarity", language="hi")
def load_hin_rg63(data_root="data/raw"):
    rows = _hindi_rows(HN_DATASET_DIR / "Hin-RG63.txt")
    return build_dataset(DATASETS["hin_rg63"], rows, (0.0, 4.0), lowercase=False)


def _hin_ws353(spec_name, subset_file, data_root):
    rows = _hindi_rows(HN_DATASET_DIR / "Hin-WS353.txt", sep=",")
    if subset_file:
        with open(HN_DATASET_DIR / "mappings" / "hin_ws353_to_ws353.csv", encoding="utf-8") as f:
            mapping = list(csv.DictReader(f))
        assert len(mapping) == len(rows), "mapping and Hin-WS353 differ in length"
        path = find_file("wordsim353_simrel", subset_file, data_root)
        _, gold = read_table(path, "\t", header=False)
        members = {pair_key(r[0].lower(), r[1].lower()) for r in gold if len(r) >= 2}
        rows = [row for row, m in zip(rows, mapping)
                if pair_key(m["english_word1"].lower(), m["english_word2"].lower()) in members]
    return build_dataset(DATASETS[spec_name], rows, TARGET_SCALE, lowercase=False)


@register_dataset("hin_ws353", kind="mixed", language="hi")
def load_hin_ws353(data_root="data/raw"):
    return _hin_ws353("hin_ws353", None, data_root)


@register_dataset("hin_ws353_sim", kind="similarity", language="hi")
def load_hin_ws353_sim(data_root="data/raw"):
    return _hin_ws353("hin_ws353_sim", "wordsim_similarity_goldstandard.txt", data_root)


@register_dataset("hin_ws353_rel", kind="relatedness", language="hi")
def load_hin_ws353_rel(data_root="data/raw"):
    return _hin_ws353("hin_ws353_rel", "wordsim_relatedness_goldstandard.txt", data_root)


def load_dataset(name, data_root="data/raw", **kwargs):
    return DATASETS[name].loader(data_root=data_root, **kwargs)