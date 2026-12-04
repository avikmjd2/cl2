import argparse
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

CHUNK_SIZE = 1 << 20
USER_AGENT = "Mozilla/5.0 (compatible; embedding-similarity-project)"
DEFAULT_ROOT = Path("data/raw")


@dataclass(frozen=True)
class Resource:
    name: str
    urls: tuple
    archive: str
    expected: tuple
    members: tuple = ()
    extract: bool = True  # False: the download is the file itself (e.g. .vec.gz, .txt), kept as is


RESOURCES = {}
GROUPS = {}


def register(resource, groups=()):
    RESOURCES[resource.name] = resource
    for group in groups:
        GROUPS.setdefault(group, ())
        if resource.name not in GROUPS[group]:
            GROUPS[group] = GROUPS[group] + (resource.name,)
    GROUPS["all"] = tuple(RESOURCES)
    return resource


register(
    Resource(
        name="glove6b",
        urls=(
            "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
            "https://nlp.stanford.edu/data/glove.6B.zip",
            "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
        ),
        archive="glove.6B.zip",
        expected=(
            "glove.6B.50d.txt",
            "glove.6B.100d.txt",
            "glove.6B.200d.txt",
            "glove.6B.300d.txt",
        ),
    ),
    groups=("glove", "embeddings"),
)

register(
    Resource(
        name="simlex999",
        urls=("https://fh295.github.io/SimLex-999.zip",),
        archive="SimLex-999.zip",
        expected=("SimLex-999.txt",),
    ),
    groups=("simlex", "datasets"),
)

register(
    Resource(
        name="wordsim353",
        urls=(
            "https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip",
            "https://www.cs.technion.ac.il/~gabr/resources/data/wordsim353/wordsim353.zip",
        ),
        archive="wordsim353.zip",
        expected=("combined.csv",),
    ),
    groups=("wordsim", "datasets"),
)

register(
    Resource(
        name="wordsim353_simrel",
        urls=(
            "https://web.archive.org/web/20210413201825id_/http://alfonseca.org/pubs/ws353simrel.tar.gz",
            "https://alfonseca.org/pubs/ws353simrel.tar.gz",
        ),
        archive="ws353simrel.tar.gz",
        expected=(
            "wordsim_similarity_goldstandard.txt",
            "wordsim_relatedness_goldstandard.txt",
        ),
    ),
    groups=("wordsim", "datasets"),
)

# Extra English models (final submission). Single .gz files are read directly, without unpacking.
register(
    Resource(
        name="cc_en_300",
        urls=("https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.vec.gz",),
        archive="cc.en.300.vec.gz",
        expected=("cc.en.300.vec.gz",),
        extract=False,
    ),
    groups=("extra_models",),
)

register(
    Resource(
        name="glove840b",
        urls=(
            "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.840B.300d.zip",
            "https://nlp.stanford.edu/data/glove.840B.300d.zip",
        ),
        archive="glove.840B.300d.zip",
        expected=("glove.840B.300d.txt",),
    ),
    groups=("extra_models",),
)

register(
    Resource(
        name="word2vec_gnews",
        urls=("https://github.com/RaRe-Technologies/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz",),
        archive="word2vec-google-news-300.gz",
        expected=("word2vec-google-news-300.gz",),
        extract=False,
    ),
    groups=("extra_models",),
)

register(
    Resource(
        name="fasttext_wiki_news",
        urls=("https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip",),
        archive="wiki-news-300d-1M.vec.zip",
        expected=("wiki-news-300d-1M.vec",),
    ),
    groups=("extra_models",),
)

register(
    Resource(
        name="fasttext_wiki_news_sub",
        urls=("https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.vec.zip",),
        archive="wiki-news-300d-1M-subword.vec.zip",
        expected=("wiki-news-300d-1M-subword.vec",),
    ),
    groups=("extra_models",),
)

register(
    Resource(
        name="rg65",
        urls=("https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/master/data/word-sim/EN-RG-65.txt",),
        archive="EN-RG-65.txt",
        expected=("EN-RG-65.txt",),
        extract=False,
    ),
    groups=("rg", "datasets"),
)


def human_size(num_bytes):
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def report_progress(label, done, total):
    if total:
        percent = 100 * done / total
        line = f"\r  {label}: {human_size(done)} / {human_size(total)} ({percent:5.1f}%)"
    else:
        line = f"\r  {label}: {human_size(done)}"
    sys.stdout.write(line)
    sys.stdout.flush()


def download(url, dest, retries=3, timeout=60):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  found {dest}, skipping download")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if start and response.status != 206:
                    start = 0
                length = int(response.headers.get("Content-Length") or 0)
                total = start + length if length else 0
                done = start
                with open(partial, "ab" if start else "wb") as out:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        report_progress(dest.name, done, total)
            print()
            if total and done != total:
                raise IOError(f"incomplete download: {done} of {total} bytes")
            partial.replace(dest)
            return dest
        except Exception as exc:
            last_error = exc
            print(f"\n  attempt {attempt}/{retries} failed for {url}: {exc}", file=sys.stderr)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"{url}: {last_error}")


def is_valid_archive(path):
    path = Path(path)
    return zipfile.is_zipfile(path) or tarfile.is_tarfile(path)


def fetch_with_fallback(urls, dest):
    dest = Path(dest)
    errors = []
    for url in urls:
        try:
            path = download(url, dest)
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        if is_valid_archive(path):
            return path
        path.unlink(missing_ok=True)
        errors.append(f"{url}: downloaded file is not a valid archive")
    raise RuntimeError("all sources failed:\n  " + "\n  ".join(errors))


def is_valid_file(path):
    path = Path(path)
    if path.stat().st_size == 0:
        return False
    if path.name.endswith(".gz"):
        with open(path, "rb") as handle:
            return handle.read(2) == b"\x1f\x8b"
    return True


def fetch_file(urls, dest):
    dest = Path(dest)
    errors = []
    for url in urls:
        try:
            path = download(url, dest)
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        if is_valid_file(path):
            return path
        path.unlink(missing_ok=True)
        errors.append(f"{url}: downloaded file is empty or not gzip")
    raise RuntimeError("all sources failed:\n  " + "\n  ".join(errors))


def wanted(name, members):
    if name.startswith("__MACOSX") or Path(name).name.startswith("._"):
        return False
    return not members or Path(name).name in members


def extract(archive, target, members=()):
    archive, target = Path(archive), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if wanted(name, members):
                    zf.extract(name, target)
        return
    with tarfile.open(archive) as tf:
        items = [m for m in tf.getmembers() if wanted(m.name, members)]
        try:
            tf.extractall(target, members=items, filter="data")
        except TypeError:
            tf.extractall(target, members=items)


def locate(target, filenames):
    target = Path(target)
    found = {}
    if not target.exists():
        return found
    for name in filenames:
        hits = sorted(p for p in target.rglob(name) if "__MACOSX" not in p.parts)
        if hits:
            found[name] = hits[0]
    return found


def prepare(resource, root=DEFAULT_ROOT, keep_archive=True):
    if isinstance(resource, str):
        resource = RESOURCES[resource]
    root = Path(root)
    target = root / resource.name
    found = locate(target, resource.expected)
    if len(found) == len(resource.expected):
        print(f"[{resource.name}] already prepared")
        return found
    print(f"[{resource.name}] downloading")
    if not resource.extract:
        fetch_file(resource.urls, target / resource.archive)
        found = locate(target, resource.expected)
        missing = sorted(set(resource.expected) - set(found))
        if missing:
            raise RuntimeError(f"[{resource.name}] missing after download: {missing}")
        return found
    archive = fetch_with_fallback(resource.urls, root / "_archives" / resource.archive)
    print(f"[{resource.name}] extracting to {target}")
    extract(archive, target, resource.members)
    found = locate(target, resource.expected)
    missing = sorted(set(resource.expected) - set(found))
    if missing:
        raise RuntimeError(f"[{resource.name}] missing after extraction: {missing}")
    if not keep_archive:
        archive.unlink(missing_ok=True)
    return found


def ensure_file(resource, filename, root=DEFAULT_ROOT):
    if isinstance(resource, str):
        resource = RESOURCES[resource]
    found = locate(Path(root) / resource.name, (filename,))
    if filename in found:
        return found[filename]
    found = prepare(resource, root)
    if filename not in found:
        found.update(locate(Path(root) / resource.name, (filename,)))
    if filename not in found:
        raise FileNotFoundError(f"{filename} not found for resource {resource.name}")
    return found[filename]


def resolve(names):
    selected = []
    for name in names:
        if name in GROUPS:
            selected.extend(GROUPS[name])
        elif name in RESOURCES:
            selected.append(name)
        else:
            raise KeyError(f"unknown resource or group: {name}")
    return list(dict.fromkeys(selected))


def prepare_many(names, root=DEFAULT_ROOT, keep_archive=True):
    results, failures = {}, {}
    for name in resolve(names):
        try:
            results[name] = prepare(name, root, keep_archive)
        except Exception as exc:
            failures[name] = str(exc)
            print(f"[{name}] FAILED: {exc}", file=sys.stderr)
    return results, failures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Download embeddings and word-similarity datasets.")
    parser.add_argument(
        "targets",
        nargs="*",
        default=["glove", "datasets"],
        help=f"resources or groups: {', '.join(sorted(set(GROUPS) | set(RESOURCES)))}",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--delete-archives", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        for group, names in sorted(GROUPS.items()):
            print(f"{group}: {', '.join(names)}")
        return 0
    results, failures = prepare_many(args.targets, args.root, not args.delete_archives)
    print("\nSummary")
    for name, files in results.items():
        for filename, path in files.items():
            print(f"  {name:20s} {filename:40s} {path}")
    for name, error in failures.items():
        print(f"  {name:20s} FAILED", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())