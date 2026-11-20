# When Does the Similarity Measure Matter?

Computational Linguistics 2 course project (Avik, Rushil Sharma).

We compare similarity and distance measures on word embeddings by how well they match human similarity ratings, in English and Hindi, and test whether the geometry of the embedding space explains when cosine stops being the best measure. The progress report is in `report/main.pdf`; open work is in `TODO.md`.

## Repository layout

| Path | Contents |
|---|---|
| `eng/` | English pipeline and the shared code (measures, preprocessing, geometry, bootstrap, plots) |
| `eng/results/glove/` | E1 and E2 results: every measure, preprocessing and dataset |
| `eng/results/e3e5/` | E3 and E5 results: geometry, removal experiment, norm sweep |
| `hn/` | Hindi pipeline (`hindi_pipeline.py`, which imports the code in `eng/`) |
| `hn/FastText/`, `hn/Word2Vec/` | Hindi model scripts and their results |
| `hn/comparison/` | Side-by-side comparison of the Hindi models |
| `report/` | LaTeX report, its figures, and `scripts/hindi_from_csv.py` |
| `TODO.md` | What is left for the final submission |

## Setup

Python 3.11 was used. Install the dependencies:

    pip install numpy scipy pandas matplotlib

`gensim` is only needed to load gensim-format vector files (`pip install gensim`). Building the report needs a LaTeX distribution with `pdflatex` (MiKTeX or TeX Live).

## Replicating the English experiments

Run from `eng/`. GloVe 6B and the English datasets (SimLex-999, WordSim-353 and its similarity and relatedness subsets) are downloaded to `eng/data/raw/` on the first run. To download them in advance:

    cd eng
    python download_data.py            # all resources; --list shows the names

**E1 and E2 (all measures, all preprocessings, equivalence check):**

    python run_eval.py --n-stats 50000

Writes `results/glove/`: `results.csv`, `diff_vs_cosine.csv`, `equivalence_check.txt`, `coverage.csv` and `figures/`. The last line should read `Equivalence check: PASS`.

**E3 and E5 (geometry, removal experiment, norm sweep):**

    python run_e3e5.py --n-stats 50000

Writes `results/e3e5/`: `summary.txt`, `geometry.csv`, `gap.csv`, `removal.csv`, `gap_decomposition.csv`, `norm_sweep.csv` and `figures/`.

**The 10K word-sample run** (Section 5.4 of the report; its output was overwritten and is not in the repo):

    python run_e3e5.py --n-stats 10000 --out results/e3e5_10k

**Redraw figures without rerunning the experiments:**

    python -c "from plots import make_e3e5; make_e3e5('results/e3e5')"
    python -c "from plots import make_all; make_all('results/glove')"

Useful options for both scripts: `--models`, `--datasets`, `--boot` (default 1000), `--seed` (default 2025), `--quiet`, `--no-plots`. `python run_eval.py --list` shows the available models, datasets, measures and preprocessings.

## Replicating the Hindi experiments

Run from `hn/`. Hin-RG63 is already in `hn/Dataset/`.

**fastText `cc.hi.300`** (downloads about 1 GB on the first run):

    python FastText/main.py --download

**Hindi word2vec** (Hugging Face `AbhishekBiswas12/word2vec-hindi`). The release is a PyTorch checkpoint, so it is converted once to word2vec binary:

    python Word2Vec/convert_hf_checkpoint.py --download
    python Word2Vec/main.py

**Compare the two models** (run after both):

    python compare_models.py

Each model writes `results/` in its folder (`correlations.csv`, `geometry.csv`, `removal.csv`, `pair_scores.csv` and more), and the comparison writes `hn/comparison/`. Both scripts use the same settings as English by default (`--n-stats 50000`, 1000 bootstrap resamples). Any other Hindi vector file can be evaluated with `python Word2Vec/main.py --vectors <file> --model-name <label> --out-dir <dir>`.

**Hindi Kendall tau and norm sweep** (used in the report; run from the repository root after the two models):

    python report/scripts/hindi_from_csv.py

## Building the report

    cd report
    pdflatex main.tex
    pdflatex main.tex

Run it twice so that the cross-references resolve. The figures in `report/figures/` are copies of the PDFs in `eng/results/*/figures/`; copy them again after rerunning the English experiments. Red `[verify]` markers flag claims that depend on outside sources; set `\showverifyfalse` in `main.tex` to hide them.

## Datasets

| Dataset | Language | Pairs | Source |
|---|---|---|---|
| SimLex-999 | English | 999 | https://fh295.github.io/simlex.html |
| WordSim-353, with similarity and relatedness subsets | English | 353 (203, 252) | https://gabrilovich.com/resources/data/wordsim353/wordsim353.html |
| Hin-RG63 | Hindi | 63 | https://github.com/ashwinivd/similarity_hindi/ (paper: https://aclanthology.org/2021.vardial-1.7.pdf) |
| Hindi WordSim-353 | Hindi | about 200 | https://github.com/ruvimals/Dataset-Hindi-WordSim353 (the copy in `hn/Dataset/` is broken and must be downloaded again, see `TODO.md`) |
| IIT Bombay in-house dataset | Hindi | | https://www.cse.iitb.ac.in/~sudha/publications/ICON/icon15-multi-word.pdf (not used yet) |

## Measures

All measures are defined in `eng/measures.py` and used by both languages. Distances are negated so that a higher score always means more similar.

| Group | Measures |
|---|---|
| Angle and inner product | cosine, cosine distance, angular distance, dot product, Pearson correlation between coordinates |
| Minkowski | Euclidean, Manhattan, Chebyshev |
| Rank-based and robust | vector Spearman (Spearman correlation between the coordinates of the two vectors), vector Kendall, Canberra, Bray-Curtis |

Each is run on raw, L2-normalised, centred and all-but-the-top (ABTT) vectors. KL and Jensen-Shannon divergence on the softmax of the vectors are not used: on these embeddings they rank word pairs the same way as Euclidean distance (rank correlation 0.999).
