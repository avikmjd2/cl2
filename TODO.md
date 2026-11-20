# TODO for the final submission

Ordered by priority. Matches Section 9 (Future work) of `report/main.tex`.
EN = Avik, HI = Rushil.

## Priority 1: before we make any English vs Hindi claim

- [ ] **EN: English RG-65 with `cc.en.300` (E10).** Right now English and Hindi differ in language, dataset (SimLex/WordSim vs RG pairs) and model (GloVe vs fastText) at once, so we cannot say any Hindi difference is caused by Hindi. RG-65 has the same pairs as Hin-RG63, and `cc.en.300` is trained like `cc.hi.300`, so this leaves only language different.
  - [ ] Add an RG-65 loader to `eng/wordsim_data.py`
  - [ ] Add a `cc.en.300` entry to `eng/embeddings.py` (use `lowercase=True`, the vectors are cased)
  - [ ] Run E1 to E3 on it and compare with `hn/FastText/results/`
  - If English RG-65 shows no gap: the Hindi difference comes from dataset or model, and our English finding may be GloVe- or dataset-specific.
  - If it shows a GloVe-like gap: the difference is about language.
- [ ] **HI (optional): mapping from Hin-RG63 pairs to the English RG-65 pairs** (`hindi_word1, hindi_word2, english_word1, english_word2`). Only needed for the pair-by-pair comparison.
- [ ] **EN: more English pretrained models** (word2vec GoogleNews, GloVe 840B, fastText wiki-news with and without subwords, `cc.en.300`). Repeat the removal experiment on each. Needed before claiming the "few dominant directions" result beyond GloVe.
- [ ] **EN: does the dominant direction encode frequency?** Cosine between the 10K mean vector and the 50K top PC; correlation of each word's projection with frequency rank. Also rerun the overwritten 10K setting: `python run_e3e5.py --n-stats 10000 --out results/e3e5_10k`.
- [ ] **HI: replace or back up the community word2vec model** with published models: AI4Bharat IndicFastText (Hindi) and/or fastText `wiki.hi.vec` (same algorithm as `cc.hi.300`, Wikipedia only).
- [ ] **HI: re-download Hindi WordSim-353 as UTF-8** from github.com/ruvimals/Dataset-Hindi-WordSim353. The file in `hn/Dataset/` has every word stored as `?????`.

## Priority 2: remaining planned experiments

- [ ] EN: datasets SimVerb-3500, MEN, Stanford Rare Words
- [ ] EN: association vs similarity (E6a): SimAssoc333 and USF association columns already in the SimLex file
- [ ] EN: breakdowns (E6): part of speech, frequency bins, WordNet measures; HI: IndoWordNet measures
- [ ] EN + HI: transformer word vectors (E11), input embedding layer first

## Priority 3: if time allows

- [ ] Error analysis (E8)
- [ ] Training our own models (E4, E7): not planned for now
- [ ] Silver Hindi data (E12), only if it passes validation

## Method and code

- [ ] Holm-corrected p-values next to the better / tie / worse verdicts
- [ ] Same word sample size N for every model
- [ ] HI: move Kendall tau and the norm sweep into `hn/hindi_pipeline.py` (now in `report/scripts/hindi_from_csv.py`)
- [ ] Save the scipy checks of each measure as tests

## Housekeeping

- [ ] HI: fix the docstring in `hn/compare_models.py` (says "CFILT word2vec"; the model is AbhishekBiswas12/word2vec-hindi)
- [ ] HI: delete `hn/FastText/hin_rg63_fasttext_results.csv` (output of the old script)
- [ ] Untrack files that should not be in git: `git rm -r --cached eng/__pycache__` and `git rm --cached report/main.aux report/main.log report/main.out`, then add `report/*.aux`, `report/*.log`, `report/*.out` to `.gitignore`
- [ ] EN: redraw the removal figures (legend label changed) and copy them into `report/figures/`: `python -c "from plots import make_e3e5; make_e3e5('results/e3e5')"` from `eng/`

## Before submitting the report

- [ ] Check every red `[verify]` marker, then set `\showverifyfalse` in `report/main.tex`
