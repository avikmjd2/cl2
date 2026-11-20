#!/usr/bin/env python3
"""Hindi word2vec on Hin-RG63. The analysis itself is in hn/hindi_pipeline.py.

Default vectors: Hugging Face AbhishekBiswas12/word2vec-hindi, 300d skip-gram
with negative sampling (window 10, min count 2, ~508K words), trained with a
custom PyTorch implementation on ~82M tokens from Hindi Wikipedia (172k articles),
the IITB English-Hindi parallel corpus, two Kaggle Hindi-English corpora and the
Hindi Bible. This is a community model, not a published one: keep that in mind
when comparing it with fastText cc.hi.300 (Common Crawl + Wikipedia, billions of tokens).

The release is a PyTorch checkpoint, so it is converted once to word2vec binary:
  python hn/Word2Vec/convert_hf_checkpoint.py
  python hn/Word2Vec/main.py

Any other Hindi word2vec file works too (text, C binary or gensim):
  python hn/Word2Vec/main.py --vectors <file> --model-name <label> --out-dir <dir>
"""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
HN_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(HN_DIR))

import hindi_pipeline  # noqa: E402

VECTOR_PATH = HN_DIR / "Dataset" / "word2vec-hindi" / "hi_word2vec_abhishek_300.bin"
OUT_DIR = SCRIPT_DIR / "results"
MODEL_NAME = "word2vec_sg_hf_abhishek_hi_300"
META = {"family": "word2vec_hf_abhishek", "algorithm": "word2vec_sgns_pytorch",
        "corpus": "hi_wikipedia172k+iitb_parallel+kaggle_hi_en+hindi_bible",
        "source": "huggingface.co/AbhishekBiswas12/word2vec-hindi"}


def main():
    parser = hindi_pipeline.build_parser(__doc__ + "\n\n" + hindi_pipeline.__doc__, VECTOR_PATH, OUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME, help="Label for the results")
    args = parser.parse_args()
    if not Path(args.vectors).exists() and Path(args.vectors) == VECTOR_PATH:
        sys.exit(f"{VECTOR_PATH} not found. Convert the Hugging Face checkpoint first:\n"
                 "  python hn/Word2Vec/convert_hf_checkpoint.py")
    meta = META if args.model_name == MODEL_NAME else {"family": "word2vec"}
    hindi_pipeline.run(args, args.model_name, meta)


if __name__ == "__main__":
    main()
