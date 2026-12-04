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
| `hn/comparison/` | Side-by-side comparison of the Hindi models (`hin_ws353/` for Hindi WordSim-353) |
| `hn/Dataset/mappings/`, `hn/dataset_checks.py` | Hindi-to-English pair mappings and the checks that use them (output in `hn/dataset_checks/`) |
| `report/` | LaTeX report, its figures, and `scripts/hindi_from_csv.py` |
| `TODO.md` | What is left for the final submission |

## Setup

Python 3.11 was used. Install the dependencies:

    pip install numpy scipy pandas matplotlib

`gensim` is only needed to load gensim-format vector files (`pip install gensim`). Building the report needs a LaTeX distribution with `pdflatex` (MiKTeX or TeX Live).

## Replicating the English experiments

Run from `eng/`. GloVe 6B and the English datasets (SimLex-999, WordSim-353 and its similarity and relatedness subsets) are downloaded to `eng/data/raw/` on the first run. To download them in advance:

    cd eng
    python download_data.py            # GloVe 6B and the datasets; --list shows the names
    python download_data.py extra_models   # the five extra English models below (about 6.5 GB)

**E1 and E2 (all measures, all preprocessings, equivalence check):**

    python run_eval.py --n-stats 50000

Writes `results/glove/`: `results.csv`, `diff_vs_cosine.csv`, `equivalence_check.txt`, `coverage.csv` and `figures/`. The last line should read `Equivalence check: PASS`.

**E3 and E5 (geometry, removal experiment, norm sweep):**

    python run_e3e5.py --n-stats 50000

Writes `results/e3e5/`: `summary.txt`, `geometry.csv`, `gap.csv`, `removal.csv`, `gap_decomposition.csv`, `norm_sweep.csv` and `figures/`.

**The 10K word-sample run** (Section 5.4 of the report; its output was overwritten and is not in the repo):

    python run_e3e5.py --n-stats 10000 --out results/e3e5_10k

**More English models (final submission).** Five extra 300d models, all lowercased: fastText `cc.en.300` (same recipe as the Hindi `cc.hi.300`), GloVe 840B (same algorithm as GloVe 6B, larger corpus), word2vec GoogleNews (different algorithm), and fastText wiki-news with and without subwords. RG-65 is the English side of Hin-RG63. The first load of each model parses the text file (several minutes each) and caches it in `data/cache/` (about 2.5 GB per model).

    python run_eval.py --models glove6b_300d fasttext_cc_en_300 glove840b_300d word2vec_gnews_300d fasttext_wiki_news_300d fasttext_wiki_news_sub_300d --datasets simlex999 ws353 ws353_sim ws353_rel rg65 --n-stats 50000 --out results/models
    python run_e3e5.py --models glove6b_50d glove6b_100d glove6b_200d glove6b_300d fasttext_cc_en_300 glove840b_300d word2vec_gnews_300d fasttext_wiki_news_300d fasttext_wiki_news_sub_300d --datasets simlex999 ws353 ws353_sim ws353_rel rg65 --n-stats 50000 --out results/e3e5_models

**Does the dominant direction encode frequency?** Correlates each model's top principal components with frequency rank:

    python frequency_direction.py

Writes `results/frequency/`: `summary.txt`, `frequency_direction.csv`, `frequency_by_pc.csv` and `figures/frequency_pc1.*`.

**Redraw figures without rerunning the experiments:**

    python -c "from plots import make_e3e5; make_e3e5('results/e3e5')"
    python -c "from plots import make_all; make_all('results/glove')"

Useful options for both scripts: `--models`, `--datasets`, `--boot` (default 1000), `--seed` (default 2025), `--quiet`, `--no-plots`. `python run_eval.py --list` shows the available models, datasets, measures and preprocessings.

## Replicating the Hindi experiments

Run from `hn/`. Both Hindi datasets are in `hn/Dataset/`: Hin-RG63 (`Hin-RG63.txt`, the default) and Hindi WordSim-353 (`Hin-WS353.txt`). Pick one with `--dataset hin_rg63` or `--dataset hin_ws353`. Hin-RG63 results go to `results/`, and every other dataset goes to `results/<dataset>/` (and `comparison/<dataset>/`).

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

**Hindi WordSim-353** (same models, 235 pairs):

    python FastText/main.py --dataset hin_ws353
    python Word2Vec/main.py --dataset hin_ws353
    python compare_models.py --dataset hin_ws353

**Hindi datasets vs their English originals** (score agreement and dropped pairs; needs `eng/data/raw/wordsim353*`, see `eng/download_data.py`):

    python dataset_checks.py

## Hindi dataset work (December 2026)

What was done, and what it showed.

**1. Hindi WordSim-353 replaced.** The old `hn/Dataset/Dataset-Hindi-WordSim353.csv` (from github.com/ruvimals/Dataset-Hindi-WordSim353) had every word stored as `?????`, and the upstream file is broken the same way, so it was deleted. It was replaced by `Hindi-WS.txt` from https://github.com/syedsarfarazakhtar/Word-Similarity-Datasets-for-Indian-Languages (IIIT Hyderabad), unchanged, as `hn/Dataset/Hin-WS353.txt` (SHA-256 `2fc53d79343779c1ccaa4724553047037a14e77ddefe3925afec11aeadfe65e5`).

- **Provenance caveat:** the repo's paper (Akhtar et al., 2017, https://aclanthology.org/W17-0811/) covers Urdu, Telugu, Marathi, Punjabi, Tamil and Gujarati, not Hindi. How the Hindi file was translated and rated is undocumented.
- Its scores are all multiples of 0.2, which fits an average of 5 ratings. The paper used 8 raters.
- Treat results on it as supporting evidence until the authors confirm its origin.

**2. Pipeline changes.**
- `hindi_pipeline.py` takes `--dataset` (a name or a file path) and reads comma-, tab- or space-separated files.
- It refuses files whose words were stored as `?`.
- `compare_models.py` takes the same `--dataset`.
- The Hin-RG63 defaults and output folders are unchanged. A rerun reproduced the committed Hin-RG63 `correlations.csv` exactly.

**3. Results on Hin-WS353** (`*/results/hin_ws353/`, `comparison/hin_ws353/`; n = 235, both models cover every pair):

| | fastText `cc.hi.300` | word2vec (Abhishek) |
|---|---|---|
| Cosine rho, raw vectors | 0.551 | 0.416 |
| Vector Spearman − cosine, raw | +0.045 [0.010, 0.080] | +0.022 [0.006, 0.038] |
| Gap after removing the top PC | −0.006 (closed) | +0.012 (closed) |
| Gap after removing 1 random direction | +0.028 (stays) | +0.017 (stays) |

- **The English E3 result reproduces in Hindi.** Vector Spearman beats cosine on raw vectors, and removing the top direction (not a random one) closes the gap. Hin-RG63 (63 pairs) was too small to show this.
- **fastText beats word2vec** by 0.135 [0.04, 0.23] on cosine.
- **The models disagree on vector length.** The dot product hurts fastText (−0.20) but not word2vec (+0.07, a tie).
- **Euclidean and Manhattan fail in both models**, with rho 0.09 to 0.18.

**4. Pair mappings to English** (`hn/Dataset/mappings/`).
- `hin_rg63_to_rg65.csv` and `hin_ws353_to_ws353.csv` link every Hindi pair to its English source pair, with both scores and a note on doubtful translations.
- Both files keep the English order, which is how each pair was aligned. Every alignment was checked by reading the Hindi.
- Hin-RG63 is RG-65 without *midday–noon* and *cock–rooster*. Both words of each pair have a single Hindi translation (दोपहर, मुर्गा).
- English RG-65 scores come from https://github.com/vecto-ai/word-benchmarks (`word-similarity/monolingual/en/rg-65.csv`).

Flagged translations:
- *wizard* → डायन ("witch") and *asylum* → अस्पताल ("hospital") in Hin-RG63.
- *recovery* → वसूली (debt recovery), *article* → लेख (a written article) and *seven–series* → सात–समुद्र ("seven seas") in Hin-WS353.

**5. Can English scores be reused for translated pairs?** (`python dataset_checks.py`, output in `hn/dataset_checks/`)

| Hindi re-rated scores vs English scores of the same pairs | Spearman rho [95% CI] |
|---|---|
| Hin-RG63 vs RG-65 (n = 63) | 0.868 [0.767, 0.925] |
| Hin-WS353 vs WS-353 (n = 235) | 0.766 [0.685, 0.831] |
| Hin-WS353, without the 3 mistranslations | 0.784 [0.711, 0.843] |
| Hin-WS353, similarity pairs (n = 127) | 0.785 |
| Hin-WS353, relatedness pairs (n = 179) | 0.741 |

- Copying English scores onto translated pairs does not reproduce what Hindi speakers rate: the rank agreement is only 0.77 to 0.87.
- The loss is larger for relatedness than for similarity.
- So silver Hindi data (translated pairs with English scores) would add noise of about the same size as the measure differences we test (0.02 to 0.05 rho). Re-rating by native speakers is needed.

**6. Which WordSim-353 pairs Hin-WS353 drops** (118 of 353, listed in `hn/dataset_checks/ws353_dropped.csv`):
- **The drops don't bias the scores.** The English scores of kept and dropped pairs do not differ (mean 5.85 vs 5.86, Mann-Whitney p = 0.43).
- **Similarity pairs are dropped more often.** The dropped pairs are more often in the similarity subset (65% vs 54% of kept).
- **Most of the MC-30/RG block is dropped.** 22 of its 30 pairs are missing, possibly because they already exist as Hin-RG63.
- **Our reading of the rest** (not documented by the authors):
  - polysemous English words (*stock* ×8, *precedent* ×7)
  - WordNet hypernym chains (tiger–feline/mammal/organism/fauna, cup–tableware/artifact/entity)
  - near-synonyms that become one Hindi word (money–cash, type–kind, dollar–buck)
  - culture-specific pairs (vodka–gin, baseball, lobster, soap opera)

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
| RG-65 | English | 65 | Rubenstein & Goodenough (1965); file from https://github.com/mfaruqui/eval-word-vectors |
| Hin-RG63 | Hindi | 63 | https://github.com/ashwinivd/similarity_hindi/ (paper: https://aclanthology.org/2021.vardial-1.7.pdf) |
| Hindi WordSim-353 subset | Hindi | 235 | `Hindi-WS.txt` from https://github.com/syedsarfarazakhtar/Word-Similarity-Datasets-for-Indian-Languages, saved as `hn/Dataset/Hin-WS353.txt`. The repo's paper (Akhtar et al., 2017) does not cover Hindi, so the file's construction is undocumented. The ruvimals/Dataset-Hindi-WordSim353 copy is unusable: its words are stored as `?????` upstream. |
| IIT Bombay in-house dataset | Hindi | | https://www.cse.iitb.ac.in/~sudha/publications/ICON/icon15-multi-word.pdf (not used yet) |

## Measures

All measures are defined in `eng/measures.py` and used by both languages. Distances are negated so that a higher score always means more similar.

| Group | Measures |
|---|---|
| Angle and inner product | cosine, cosine distance, angular distance, dot product, Pearson correlation between coordinates |
| Minkowski | Euclidean, Manhattan, Chebyshev |
| Rank-based and robust | vector Spearman (Spearman correlation between the coordinates of the two vectors), vector Kendall, Canberra, Bray-Curtis |

Each is run on raw, L2-normalised, centred and all-but-the-top (ABTT) vectors. KL and Jensen-Shannon divergence on the softmax of the vectors are not used: on these embeddings they rank word pairs the same way as Euclidean distance (rank correlation 0.999).
