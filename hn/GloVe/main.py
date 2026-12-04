#!/usr/bin/env python3
"""Hindi GloVe on Hin-RG63 or Hindi WordSim-353. The analysis itself is in hn/hindi_pipeline.py.

Default vectors: IIT Bombay CFILT "A Passage to India" GloVe for Hindi (Kumar et al., 2020,
SLTU-CCURL, https://aclanthology.org/2020.sltu-1.49), 300d, words with frequency >= 2.
Download page: http://www.cfilt.iitb.ac.in/~diptesh/embeddings/ (refuses scripted downloads:
download the Hindi GloVe ZIP in a browser, unzip it, and put the 300d text file at
hn/Dataset/glove-hindi/hi-glove-300d.txt, or pass --vectors).

GloVe text files have no header line and list words in frequency order, which is what the
pipeline needs (the first N words are the N most frequent).

  python GloVe/main.py                       # Hin-RG63
  python GloVe/main.py --dataset hin_ws353   # Hindi WordSim-353
  python GloVe/main.py --vectors <file> --model-name <label>
"""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
HN_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(HN_DIR))

import hindi_pipeline  # noqa: E402

VECTOR_PATH = HN_DIR / "Dataset" / "glove-hindi" / "hi-glove-300d.txt"
OUT_DIR = SCRIPT_DIR / "results"
MODEL_NAME = "glove_cfilt_hi_300"
META = {"family": "glove_cfilt", "algorithm": "glove",
        "corpus": "cfilt_passage_to_india (see Kumar et al., 2020)",
        "source": "cfilt.iitb.ac.in/~diptesh/embeddings (Kumar et al., 2020)"}


def main():
    parser = hindi_pipeline.build_parser(__doc__ + "\n\n" + hindi_pipeline.__doc__, VECTOR_PATH, OUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME, help="Label for the results")
    args = parser.parse_args()
    if not Path(args.vectors).exists():
        sys.exit(f"{args.vectors} not found. Download the CFILT Hindi GloVe vectors in a browser from\n"
                 "  http://www.cfilt.iitb.ac.in/~diptesh/embeddings/\n"
                 f"and save the 300d text file as {VECTOR_PATH} (or pass --vectors <file>).")
    meta = META if args.model_name == MODEL_NAME else {"family": "glove"}
    hindi_pipeline.run(args, args.model_name, meta)


if __name__ == "__main__":
    main()
