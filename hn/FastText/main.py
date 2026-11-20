#!/usr/bin/env python3
"""Hindi fastText (cc.hi.300) on Hin-RG63. The analysis itself is in hn/hindi_pipeline.py."""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
HN_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(HN_DIR))

import hindi_pipeline  # noqa: E402

MODEL_NAME = "fasttext_cc_hi_300"
VECTOR_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.hi.300.vec.gz"
VECTOR_PATH = HN_DIR / "Dataset" / "cc.hi.300.vec.gz"
OUT_DIR = SCRIPT_DIR / "results"
META = {"family": "fasttext_cc", "algorithm": "fasttext_cbow_subword", "corpus": "common_crawl+wikipedia"}


def main():
    parser = hindi_pipeline.build_parser(__doc__ + "\n\n" + hindi_pipeline.__doc__, VECTOR_PATH, OUT_DIR, VECTOR_URL)
    hindi_pipeline.run(parser.parse_args(), MODEL_NAME, META, VECTOR_URL)


if __name__ == "__main__":
    main()
