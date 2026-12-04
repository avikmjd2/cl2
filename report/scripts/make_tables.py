"""LaTeX tables for the final report, generated from finished results so no number is typed by hand.

Writes report/tables/*.tex. Run from the repository root after final_analysis.py:
    python report/scripts/make_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "eng" / "results"
HN = ROOT / "hn"
AN = ROOT / "report" / "analysis"
OUT = ROOT / "report" / "tables"

ORDER = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d", "glove840b_300d",
         "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
SIX = ["glove6b_300d", "glove840b_300d", "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
NAME = {"glove6b_50d": "GloVe 6B 50d", "glove6b_100d": "GloVe 6B 100d", "glove6b_200d": "GloVe 6B 200d",
        "glove6b_300d": "GloVe 6B 300d", "glove840b_300d": "GloVe 840B", "fasttext_wiki_news_300d": "fT wiki-news",
        "fasttext_wiki_news_sub_300d": "fT wiki-news+sub", "fasttext_cc_en_300": "fT cc.en.300",
        "word2vec_gnews_300d": "w2v GoogleNews"}
COLNAME = {"glove6b_300d": "G6B-300", "glove840b_300d": "G840B", "fasttext_wiki_news_300d": "wiki",
           "fasttext_wiki_news_sub_300d": "wiki+sub", "fasttext_cc_en_300": "cc.en", "word2vec_gnews_300d": "w2v-GN"}
DATASETS = ["simlex999", "ws353", "ws353_sim", "ws353_rel", "rg65"]
DS = {"simlex999": "SimLex-999", "ws353": "WS-353", "ws353_sim": "WS-353 sim", "ws353_rel": "WS-353 rel", "rg65": "RG-65"}
MEASURES = ["cosine", "pearson", "dot", "euclidean", "manhattan", "chebyshev", "spearman_vec", "kendall_vec", "canberra", "braycurtis"]
MNAME = {"cosine": "cosine", "pearson": "Pearson", "dot": "dot", "euclidean": "Euclidean", "manhattan": "Manhattan",
         "chebyshev": "Chebyshev", "spearman_vec": "vec.\\ Spearman", "kendall_vec": "vec.\\ Kendall",
         "canberra": "Canberra", "braycurtis": "Bray-Curtis"}
MARK = {"better": "$^{+}$", "worse": "$^{-}$", "tie": ""}


def f3(x, sign=False):
    if pd.isna(x):
        return "n/a"
    if abs(x) < 0.0005:
        x = 0.0
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    s = s.replace("0.", ".", 1)
    return s.replace("-", "$-$")


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")


def models_table():
    geo = pd.read_csv(ENG / "e3e5_models" / "geometry.csv")
    geo = geo[geo.preprocessing == "raw"].set_index("model")
    info = {
        "glove6b_50d": ("GloVe", "Wiki+Gigaword 6B", "no"), "glove6b_100d": ("GloVe", "Wiki+Gigaword 6B", "no"),
        "glove6b_200d": ("GloVe", "Wiki+Gigaword 6B", "no"), "glove6b_300d": ("GloVe", "Wiki+Gigaword 6B", "no"),
        "glove840b_300d": ("GloVe", "Common Crawl 840B", "no"),
        "fasttext_wiki_news_300d": ("fastText", "Wiki+UMBC+news 16B", "no"),
        "fasttext_wiki_news_sub_300d": ("fastText", "Wiki+UMBC+news 16B", "yes"),
        "fasttext_cc_en_300": ("fastText CBOW", "Common Crawl+Wiki", "yes"),
        "word2vec_gnews_300d": ("word2vec SGNS", "Google News 100B", "no"),
    }
    rows = []
    for m in ORDER:
        alg, corpus, sub = info[m]
        rows.append(f"{NAME[m]} & {int(geo.loc[m, 'dim'])} & {alg} & {corpus} & {sub} & {geo.loc[m, 'norm_cv']:.2f} \\\\")
    for folder, name, alg, corpus in (("FastText", "fT cc.hi.300", "fastText CBOW", "Common Crawl+Wiki"),
                                      ("Word2Vec", "w2v Hindi (HF)", "word2vec SG", "about 82M tokens")):
        g = pd.read_csv(HN / folder / "results" / "geometry.csv", encoding="utf-8-sig")
        g = g[g.preprocessing == "raw"].iloc[0]
        sub = "yes" if folder == "FastText" else "no"
        rows.append(f"{name} & 300 & {alg} & {corpus} & {sub} & {g.norm_cv:.2f} \\\\")
    body = "\n".join(rows[:9]) + "\n\\midrule\n" + "\n".join(rows[9:])
    write("models", "\\begin{tabular}{lrlllr}\n\\toprule\nModel & $d$ & Algorithm & Corpus & Subw. & CV$_{\\|v\\|}$ \\\\\n\\midrule\n"
          + body + "\n\\bottomrule\n\\end{tabular}\n")


def ranking_table():
    r = pd.read_csv(AN / "measure_ranking.csv")
    v = pd.read_csv(ENG / "models" / "diff_vs_cosine.csv")
    v = v[v.stat == "rho"]
    rows = []
    for m in MEASURES:
        cells = []
        for pre in ("raw", "abtt"):
            s = r[(r.preprocessing == pre) & (r.measure == m)].iloc[0]
            if m == "cosine":
                verdict = "ref."
            else:
                vv = v[(v.preprocessing == pre) & (v.measure == m)].verdict.value_counts()
                verdict = f"{vv.get('better', 0)}/{vv.get('tie', 0)}/{vv.get('worse', 0)}"
            cells += [f"{s.mean_rank:.1f}", f3(s.mean_rho), verdict]
        rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
    write("ranking", "\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{raw} & \\multicolumn{3}{c}{ABTT} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMeasure & rank & $\\bar\\rho$ & B/T/W & rank & $\\bar\\rho$ & B/T/W \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def gap_full_table():
    g = pd.read_csv(AN / "gap_holm.csv").set_index(["model", "dataset"])
    rows = []
    for m in ORDER:
        cells = []
        for ds in DATASETS:
            r = g.loc[(m, ds)]
            star = "$^{\\ast}$" if r.holm_verdict == "better" else ("$^{\\dagger}$" if r.gap_fixed_verdict == "better" else "")
            cells.append(f"{f3(r.gap_fixed, True)}{star} [{f3(r.gap_fixed_lo, True)}, {f3(r.gap_fixed_hi, True)}]")
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    write("gap_full", "\\begin{tabular}{l" + "c" * 5 + "}\n\\toprule\nModel & " + " & ".join(DS[d] for d in DATASETS)
          + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def split_table():
    g = pd.read_csv(AN / "gap_holm.csv").set_index(["model", "dataset"])
    rows = []
    for m in ORDER:
        cells = []
        for ds in DATASETS:
            r = g.loc[(m, ds)]
            cells.append(f"{f3(r.naive_best_gap, True)} / {f3(r.gap_split, True)}")
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    write("gap_split", "\\begin{tabular}{l" + "c" * 5 + "}\n\\toprule\nModel & " + " & ".join(DS[d] for d in DATASETS)
          + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def rho_tables():
    res = pd.read_csv(ENG / "models" / "results.csv")
    d = pd.read_csv(ENG / "models" / "diff_vs_cosine.csv")
    d = d[d.stat == "rho"].set_index(["model", "dataset", "preprocessing", "measure"]).verdict
    for ds in DATASETS:
        rows = []
        for m in MEASURES:
            cells = []
            for pre in ("raw", "abtt"):
                for model in SIX:
                    s = res[(res.model == model) & (res.dataset == ds) & (res.preprocessing == pre) & (res.measure == m)].iloc[0]
                    mark = "" if m == "cosine" else MARK[d.get((model, ds, pre, m), "tie")]
                    cells.append(f3(s.rho) + mark)
            rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
        head = " & ".join(COLNAME[m] for m in SIX)
        write(f"rho_{ds}", "\\begin{tabular}{l" + "c" * 12 + "}\n\\toprule\n& \\multicolumn{6}{c}{raw} & \\multicolumn{6}{c}{ABTT} \\\\\n"
              "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\nMeasure & " + head + " & " + head + " \\\\\n\\midrule\n"
              + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def removal_table():
    t = pd.read_csv(AN / "removal_summary.csv")
    rows = []
    for ds in DATASETS:
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\")
        for m in ORDER:
            r = t[(t.dataset == ds) & (t.model == m)].iloc[0]
            vals = [r.gap_raw, r.gap_centred, r.top_d1, r.top_d3, r.top_d10, r.rand_d1, r.rand_d3, r.rand_d10]
            rows.append(f"\\quad {NAME[m]} & " + " & ".join(f3(v, True) for v in vals) + " \\\\")
    write("removal_full", "\\begin{tabular}{lcccccccc}\n\\toprule\n& & & \\multicolumn{3}{c}{top PCs removed} & \\multicolumn{3}{c}{random directions removed} \\\\\n"
          "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nModel & raw & centred & 1 & 3 & 10 & 1 & 3 & 10 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def removal_main():
    t = pd.read_csv(AN / "removal_summary.csv")
    rows = []
    for m in ORDER:
        s = t[t.model == m]
        big = s[s.dataset.isin(["simlex999", "ws353"])]
        rows.append(f"{NAME[m]} & {f3(big.gap_raw.mean(), True)} & {f3(big.gap_centred.mean(), True)} & {f3(big.top_d10.mean(), True)} & "
                    f"{f3(big.rand_d10.mean(), True)} & {f3((s.cos_top10 - s.cos_raw).mean(), True)} & {f3((s.spv_top10 - s.spv_raw).mean(), True)} \\\\")
    write("removal_main", "\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{4}{c}{gap, mean of SimLex and WS-353} & \\multicolumn{2}{c}{$\\Delta\\rho$, top 10 removed} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\nModel & raw & centred & top 10 & rand.\\ 10 & cosine & vec.\\ Sp. \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def geometry_table():
    geo = pd.read_csv(AN / "geometry_english.csv").set_index("model")
    cols = [("pc1_share_x_d", "PC1$\\times d$", 1), ("top10_share_x_d", "top10$\\times d/10$", 1), ("eff_rank_ratio", "eff.\\ rank$/d$", 3),
            ("mean_rand_cos", "mean cos", 3), ("norm_cv", "CV$_{\\|v\\|}$", 2), ("rogue_cc_top1", "max CC$_i$", 3),
            ("coord_share_x_d", "coord.$\\times d$", 1), ("pc1_ipr_x_d", "IPR$\\times d$", 1)]
    rows = []
    for m in ORDER:
        rows.append(f"{NAME[m]} & " + " & ".join(f"{geo.loc[m, c]:.{p}f}" for c, _, p in cols) + " \\\\")
    # Hindi: the 300d models from the same pipeline as English (hn/analysis/e3e5). The PCA-reduced
    # sizes are left out: reduction puts each top component on one coordinate, so their IPR is ~d.
    hgeo = pd.read_csv(HN / "analysis" / "e3e5" / "geometry.csv")
    hgeo = hgeo[hgeo.preprocessing == "raw"].set_index("model")
    for model, name in (("fasttext_hi_300d", "fT cc.hi.300"), ("w2v_hi_300d", "w2v Hindi (HF)")):
        g = hgeo.loc[model]
        rows.append(f"{name} & " + " & ".join(f"{g[c]:.{p}f}" for c, _, p in cols) + " \\\\")
    body = "\n".join(rows[:9]) + "\n\\midrule\n" + "\n".join(rows[9:])
    write("geometry", "\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\nModel & " + " & ".join(h for _, h, _ in cols)
          + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def perm_table():
    p = pd.read_csv(AN / "geometry_vs_gap_perm.csv")
    metrics = [("pc1_share_x_d", "PC1$\\times d$ (primary)"), ("top10_share_x_d", "top10$\\times d/10$"), ("eff_rank_ratio", "eff.\\ rank$/d$"),
               ("mean_rand_cos", "mean cos"), ("norm_cv", "CV$_{\\|v\\|}$"), ("rogue_cc_top1", "max CC$_i$ (expl.)"),
               ("coord_share_x_d", "coord.$\\times d$ (expl.)"), ("pc1_ipr_x_d", "IPR$\\times d$ (expl.)")]
    blocks = []
    for label in ("9 models", "6 families"):
        rows = [f"\\multicolumn{{6}}{{l}}{{\\textit{{{label}}}}} \\\\"]
        for metric, name in metrics:
            cells = []
            for ds in DATASETS:
                r = p[(p.set == label) & (p.metric == metric) & (p.dataset == ds)].iloc[0]
                cells.append(f"{f3(r.r, True)} ({r.perm_p:.2f})")
            rows.append(f"\\quad {name} & " + " & ".join(cells) + " \\\\")
        blocks.append("\n".join(rows))
    write("perm", "\\begin{tabular}{l" + "c" * 5 + "}\n\\toprule\nGeometry number & " + " & ".join(DS[d] for d in DATASETS)
          + " \\\\\n\\midrule\n" + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n")


def frequency_table():
    f = pd.read_csv(AN / "frequency.csv", index_col=0)
    name_by_long = {"GloVe 6B 50d": "GloVe 6B 50d", "GloVe 6B 100d": "GloVe 6B 100d", "GloVe 6B 200d": "GloVe 6B 200d",
                    "GloVe 6B 300d": "GloVe 6B 300d", "GloVe 840B": "GloVe 840B", "fastText wiki-news": "fT wiki-news",
                    "fastText wiki-news+sub": "fT wiki-news+sub", "fastText cc.en.300": "fT cc.en.300", "word2vec GoogleNews": "w2v GoogleNews"}
    rows = []
    for idx, r in f.iterrows():
        vals = [r["|rho| PC1-freq"], r["max |rho| PC2-5"], r["R2 top1"], r["R2 top d"], r["R2 top10"], r["R2 all"],
                r["cos(mean10K, PC1 50K)"], r["cos(mean50K, PC1 50K)"]]
        rows.append(f"{name_by_long[idx]} & " + " & ".join(f3(v) for v in vals) + " \\\\")
    write("frequency", "\\begin{tabular}{lcccccccc}\n\\toprule\n& \\multicolumn{2}{c}{$|\\rho|$ with freq.\\ rank} & \\multicolumn{4}{c}{$R^2$ of log rank from top $k$ PCs}"
          " & \\multicolumn{2}{c}{cos with 50K PC1} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\n"
          "Model & PC1 & PC2 to 5 & $k{=}1$ & $k{=}d/100$ & $k{=}10$ & all & 10K mean & 50K mean \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def sample_table():
    t = pd.read_csv(AN / "sample_size.csv")
    rows = []
    for model in ["GloVe 6B 50d", "GloVe 6B 100d", "GloVe 6B 200d", "GloVe 6B 300d"]:
        for ds in ["SimLex", "WS-353", "WS-sim", "WS-rel"]:
            a = t[(t.N == "10K") & (t.model == model) & (t.dataset == ds)].iloc[0]
            b = t[(t.N == "50K") & (t.model == model) & (t.dataset == ds)].iloc[0]
            rows.append(f"{model} & {ds} & {f3(a.gap_raw, True)} & {f3(a.gap_centred, True)} & {f3(a.gap_centred_topd, True)} & "
                        f"{f3(b.gap_centred, True)} & {f3(b.gap_centred_topd, True)} \\\\")
    mc = t.groupby(["N", "model"]).mean_rand_cos.first().unstack(0)
    note = "; ".join(f"{m}: {mc.loc[m, '10K']:.3f} vs {mc.loc[m, '50K']:.3f}" for m in mc.index)
    write("sample", "\\begin{tabular}{llccccc}\n\\toprule\n& & & \\multicolumn{2}{c}{$N = 10$K} & \\multicolumn{2}{c}{$N = 50$K} \\\\\n"
          "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nModel & Data & raw gap & centred & + top PCs & centred & + top PCs \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("sample_note", f"Mean cosine of random word pairs, 10K vs 50K sample: {note}.")


def hindi_main():
    t = pd.read_csv(AN / "hindi_summary.csv")
    rows = []
    for r in t.itertuples():
        rows.append(f"{r.model.replace('fastText', 'fT').replace('word2vec (HF)', 'w2v (HF)')} & {r.dataset} & {r.n} & {f3(r.cosine)} & "
                    f"{f3(r.gap, True)} [{f3(r.gap_lo, True)}, {f3(r.gap_hi, True)}] & {f3(r.centred, True)} & {f3(r.top_d1, True)} & {f3(r.random_d1, True)} \\\\")
    write("hindi", "\\begin{tabular}{llrcccccc}\n\\toprule\nModel & Data & $n$ & cos $\\rho$ & gap, raw [95\\% CI] & centred & top 1 & rand.\\ 1 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def hindi_full():
    blocks = []
    for folder, name in (("FastText", "fastText cc.hi.300"), ("Word2Vec", "word2vec (HF)")):
        for sub, ds in (("", "Hin-RG63"), ("hin_ws353/", "Hin-WS353")):
            c = pd.read_csv(HN / folder / "results" / f"{sub}correlations.csv", encoding="utf-8-sig")
            rows = [f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}, {ds}}}}} \\\\"]
            for m in ["cosine", "dot", "euclidean", "manhattan", "spearman_vec"]:
                cells = []
                for pre in ("raw", "l2", "center", "abtt"):
                    r = c[(c.preprocessing == pre) & (c.measure == m)].iloc[0]
                    mark = "" if m == "cosine" else MARK.get(r.verdict, "")
                    cells.append(f"{f3(r.rho)}{mark}")
                rows.append(f"\\quad {MNAME[m]} & " + " & ".join(cells) + " \\\\")
            blocks.append("\n".join(rows))
    write("hindi_full", "\\begin{tabular}{lcccc}\n\\toprule\nMeasure & raw & L2 & centred & ABTT \\\\\n\\midrule\n"
          + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n")


def comparisons_table():
    t = pd.read_csv(AN / "model_comparisons.csv")
    label = {"subword fastText vs word-level word2vec (English; H4)": "fT cc.en.300 $-$ w2v GoogleNews",
             "same model with vs without subwords (English)": "fT wiki-news: with $-$ without subwords",
             "fastText cc.en.300 vs GloVe 6B 300d": "fT cc.en.300 $-$ GloVe 6B 300d",
             "same algorithm, 840B vs 6B tokens": "GloVe 840B $-$ GloVe 6B 300d"}
    rows = []
    for comp, s in t.groupby("comparison", sort=False):
        s = s.set_index("dataset")
        cells = [f"{f3(s.loc[d, 'diff'], True)} [{f3(s.loc[d, 'lo'], True)}, {f3(s.loc[d, 'hi'], True)}]"
                 for d in ["SimLex", "WS-353", "WS-sim", "WS-rel", "RG-65"]]
        rows.append(f"{label[comp]} & " + " & ".join(cells) + " \\\\")
    write("comparisons", "\\begin{tabular}{lccccc}\n\\toprule\nCosine $\\rho$ difference & SimLex-999 & WS-353 & WS-353 sim & WS-353 rel & RG-65 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def equivalence_table():
    e = pd.read_csv(ENG / "models" / "equivalence_check.csv")
    g = e.groupby(["a", "b", "expected"]).max_abs_diff.max().reset_index()
    def nice(x):
        m, p = x.split("@")
        return f"{MNAME.get(m, m.replace('_', ' '))} ({p})"
    rows = [f"{nice(r.a)} & {nice(r.b)} & {r.expected.split(' ')[0]} & {r.max_abs_diff:.2e} \\\\" for r in g.itertuples()]
    write("equivalence", "\\begin{tabular}{llll}\n\\toprule\nA & B & expected & max $|\\rho_A - \\rho_B|$ \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


HMODELS = [f"{f}_{d}d" for f in ("fasttext_hi", "w2v_hi") for d in (50, 100, 200, 300)]
HNAME = {m: ("fT cc.hi" if m.startswith("fasttext") else "w2v (HF)") + f" {m.rsplit('_', 1)[1]}" for m in HMODELS}
HDS = ["hin_rg63", "hin_ws353", "hin_ws353_sim", "hin_ws353_rel"]
HDSN = {"hin_rg63": "Hin-RG63", "hin_ws353": "Hin-WS353", "hin_ws353_sim": "Hin-WS sim", "hin_ws353_rel": "Hin-WS rel"}


def hindi_2x2():
    t = pd.read_csv(HN / "comparison" / "ws235_2x2.csv")
    rows = [f"{r.vectors} & {r.scores} & {f3(r.cosine_rho)} & {f3(r.gap, True)} [{f3(r.gap_lo, True)}, {f3(r.gap_hi, True)}] & "
            f"{f3(r.gap_centred, True)} & {f3(r.gap_top1_removed, True)} & {f3(r.gap_random1_removed, True)} \\\\" for r in t.itertuples()]
    write("hindi_2x2", "\\begin{tabular}{llccccc}\n\\toprule\nVectors & Ratings & cos $\\rho$ & gap [95\\% CI] & centred & top 1 & rand.\\ 1 \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def hindi_dims():
    g = pd.read_csv(AN / "hindi_gap_holm.csv").set_index(["model", "dataset"])
    rows = []
    for m in HMODELS:
        cells = []
        for ds in HDS:
            r = g.loc[(m, ds)]
            mark = "$^{*}$" if r.gap_fixed_verdict == "better" else ""
            cells.append(f"{f3(r.cosine_rho)} / {f3(r.gap_fixed, True)}{mark}")
        rows.append(f"{HNAME[m]} & " + " & ".join(cells) + " \\\\")
    write("hindi_dims", "\\begin{tabular}{l" + "c" * 4 + "}\n\\toprule\nModel & " + " & ".join(HDSN[d] for d in HDS)
          + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def hindi_removal():
    r = pd.read_csv(AN / "hindi_removal.csv")
    for d in (1, 10):
        r[f"dtop{d}"] = r[f"top{d}"] - r.centred
        r[f"drand{d}"] = r[f"rand{d}"] - r.centred
    m = r.groupby("model")[["raw", "centred", "dtop1", "drand1", "dtop10", "drand10"]].mean().reindex(HMODELS)
    rows = [f"{HNAME[k]} & " + " & ".join(f3(v, True) for v in row) + " \\\\" for k, row in m.iterrows()]
    write("hindi_removal", "\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{2}{c}{gap} & \\multicolumn{2}{c}{change, 1 removed} & \\multicolumn{2}{c}{change, 10 removed} \\\\\n"
          "Model & raw & centred & top & random & top & random \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def hindi_normsweep():
    s = pd.read_csv(AN / "hindi_norm_sweep.csv").set_index(["model", "dataset"])
    rows = []
    for m in HMODELS:
        cells = []
        for ds in HDS:
            r = s.loc[(m, ds)]
            cells.append(f"{r.best_alpha:.1f} / {f3(r.gain, True)} / {f3(r.dot_minus_cos, True)}")
        rows.append(f"{HNAME[m]} & " + " & ".join(cells) + " \\\\")
    write("hindi_normsweep", "\\begin{tabular}{l" + "c" * 4 + "}\n\\toprule\nModel & " + " & ".join(HDSN[d] for d in HDS)
          + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def hindi_calibration():
    c = pd.read_csv(AN / "hindi_calibration.csv")
    rows = [f"{MNAME[r.measure]} & {f3(r.hindi_pipeline_rho)} & {f3(r.english_pipeline_rho)} & {r.abs_diff:.4f} \\\\" for r in c.itertuples()]
    write("hindi_calibration", "\\begin{tabular}{lccc}\n\\toprule\nMeasure & Hindi pipeline ($n$=353) & English pipeline ($n$=351) & $|$diff$|$ \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def mechanism_rotation():
    t = pd.read_csv(AN / "mechanism_rotation.csv")
    rows = []
    for m in ORDER:
        cells = []
        for ds in ("simlex999", "ws353"):
            r = t[(t.model == m) & (t.dataset == ds)].iloc[0]
            cells += [f3(r.gap_before, True), f3(r.gap_after_mean, True), f"[{f3(r.change_lo, True)}, {f3(r.change_hi, True)}]"]
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    write("mech_rotation", "\\begin{tabular}{lcccccc}\n\\toprule\n& \\multicolumn{3}{c}{SimLex-999} & \\multicolumn{3}{c}{WS-353} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nModel & before & after & change & before & after & change \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def mechanism_injection():
    t = pd.read_csv(AN / "mechanism_injection.csv")
    ks = [1, 3, 10, 30, 100, 300]
    base_name = {"word2vec_gnews_300d raw": "w2v GoogleNews", "glove6b_300d abtt:10": "GloVe 6B 300d, top 10 removed"}
    blocks = []
    for (base, ds), s in t.groupby(["base", "dataset"], sort=False):
        b = s[s.c == 0].iloc[0]
        rows = [f"\\multicolumn{{8}}{{l}}{{\\textit{{{base_name[base]}, {DS[ds]}}} (no direction added: cosine {f3(b.cosine)}, "
                f"vec.\\ Sp.\\ {f3(b.spv)})}} \\\\"]
        for c in (0.5, 1.0, 2.0):
            r = s[s.c == c].set_index("k")
            rows.append(f"\\quad $c = {c:g}$ & cosine & " + " & ".join(f3(r.loc[k, 'cosine']) for k in ks) + " \\\\")
            rows.append(f" & vec.\\ Sp. & " + " & ".join(f3(r.loc[k, 'spv']) for k in ks) + " \\\\")
        blocks.append("\n".join(rows))
    write("mech_injection", "\\begin{tabular}{ll" + "c" * len(ks) + "}\n\\toprule\n& & \\multicolumn{6}{c}{$k$ = coordinates the added direction is spread over} \\\\\n"
          "\\cmidrule(lr){3-8}\n& & " + " & ".join(str(k) for k in ks) + " \\\\\n\\midrule\n"
          + "\n\\midrule\n".join(blocks) + "\n\\bottomrule\n\\end{tabular}\n")


def length_relatedness():
    t = pd.read_csv(AN / "length_relatedness.csv")
    sw = pd.read_csv(ROOT / "eng" / "results" / "e3e5_models" / "norm_sweep.csv")
    sw = sw[sw.dataset == "ws353_rel"].pivot_table(index="model", columns="alpha", values="rho")
    rows = []
    for m in ORDER:
        s = t[t.model == m].set_index("dataset")
        dot = sw.loc[m, 1.0] - sw.loc[m, 0.0]
        r = s.loc["ws353_rel"]
        ci = f" [{f3(r.dot_lo, True)}, {f3(r.dot_hi, True)}]" if pd.notna(r.get("dot_lo")) else ""
        rows.append(f"{NAME[m]} & {f3(s.len_freq.iloc[0], True)} & {f3(s.loc['ws353_rel', 'human_len'], True)} & "
                    f"{f3(s.loc['ws353_sim', 'human_len'], True)} & {f3(s.loc['simlex999', 'human_len'], True)} & {f3(dot, True)}{ci} \\\\")
    write("length_relatedness", "\\begin{tabular}{lccccl}\n\\toprule\n& length vs & \\multicolumn{3}{c}{ratings vs $\\|u\\|\\|v\\|$} & dot $-$ cosine \\\\\n"
          "\\cmidrule(lr){3-5}\nModel & frequency & WS-rel & WS-sim & SimLex & on WS-rel \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    if (AN / "length_relatedness.csv").exists():
        length_relatedness()
    if (AN / "mechanism_rotation.csv").exists():
        mechanism_rotation()
        mechanism_injection()
    hindi_2x2()
    hindi_dims()
    hindi_removal()
    hindi_normsweep()
    hindi_calibration()
    models_table()
    ranking_table()
    gap_full_table()
    split_table()
    rho_tables()
    removal_table()
    removal_main()
    geometry_table()
    perm_table()
    frequency_table()
    sample_table()
    hindi_main()
    hindi_full()
    comparisons_table()
    equivalence_table()
    print(f"-> {OUT}: " + ", ".join(sorted(p.stem for p in OUT.glob('*.tex'))))


if __name__ == "__main__":
    main()
