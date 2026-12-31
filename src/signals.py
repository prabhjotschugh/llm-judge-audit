"""Which cheap signal tells you that a given judge verdict is wrong? All signals scored on the same verdicts.

    python src/signals.py            # writes results/<dataset>/analysis/signals_*.csv

Target of every signal: the judge's majority verdict is wrong (ties excluded). Higher score = riskier.
Each AUROC is reported for a scope (all verdicts, accepted only, rejected only) and a weighting (natural outcome mix,
or the balanced sample). The paper's headline is scope=accept, weighting=natural: pooled over both verdicts, an AUROC
largely rewards knowing which way the judge leans.
  sampling_entropy   disagreement among the judge's own samples
  low_confidence     minus the judge's verbalized confidence
  peer_disagreement  share of the OTHER judges' majority verdicts that differ from this verdict
  strong_judge       1 - share of the newer judge's samples that agree with this verdict
  text_baseline      1 - probability that a TF-IDF classifier (out-of-fold, no LLM) gives this verdict
Dataset 2 combines two renderings: the four small judges saw the original truncation (openhands),
the six API judges saw the re-ordered patch (openhands_fixed; four of them with one sample each). `fix_visible` marks verdicts where they saw the fix.
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from analyze import build_units, cluster_bootstrap, load_inputs, mechanism_tables
from common import ROOT, Case, load_config, render, source_first

STRONG = "deepseek-v4.1-flash-hf"
N_BOOT = 1000
_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


def text_baseline(sample, prompt_cfg):
    """Out-of-fold P(resolved) from word frequencies of the same text the judge reads (no LLM)."""
    texts = [render(Case(r.row_id, tuple((t["role"], t["text"]) for t in json.loads(r.trajectory_json)),
                         r.generated_patch or ""), prompt_cfg) for r in sample.itertuples()]
    texts, y, fold = np.array(texts, dtype=object), sample.target.astype(int).to_numpy(), sample.fold.to_numpy()
    p = np.zeros(len(sample))
    for f in np.unique(fold):
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True),
                              LogisticRegression(C=1.0, max_iter=2000))
        model.fit(texts[fold != f], y[fold != f])
        p[fold == f] = model.predict_proba(texts[fold == f])[:, 1]
    return pd.Series(p, index=sample.row_id)


def add_signals(units, base_p):
    u = units.copy()
    u["vote"] = np.where(u.p_resolved > 0.5, 1.0, np.where(u.p_resolved < 0.5, 0.0, np.nan))
    wide = u.pivot(index="row_id", columns="judge", values="vote")
    peer = []
    for r in u.itertuples():
        others = wide.loc[r.row_id].drop(r.judge).dropna()
        peer.append(np.nan if np.isnan(r.vote) or others.empty else float((others != r.vote).mean()))
    u["peer_disagreement"] = peer
    # a judge that answered once per trajectory has no disagreement with itself to measure
    u["sampling_entropy"] = u.entropy.where(u.groupby("judge").n_valid.transform("max") > 1)
    u["low_confidence"] = -u.conf_mean
    strong = u[u.judge == STRONG].set_index("row_id").p_resolved
    s = u.row_id.map(strong)
    u["strong_judge"] = np.where(u.judge == STRONG, np.nan, np.where(u.vote == 1, 1 - s, s))
    b = u.row_id.map(base_p)
    u["text_baseline"] = np.where(u.vote == 1, 1 - b, b)
    return u


SIGNALS = ["sampling_entropy", "low_confidence", "peer_disagreement", "strong_judge", "text_baseline"]


SCOPES = {"all": lambda d: d, "accept": lambda d: d[d.p_resolved > 0.5], "reject": lambda d: d[d.p_resolved < 0.5]}
VARIANTS = [("accept", "natural"), ("all", "natural"), ("all", "sample"), ("reject", "natural")]


BUDGETS = [0.05, 0.1, 0.2, 0.3]


def caught(score, wrong, weight, budget):
    """Share of wrong acceptances among the `budget` of accepted attempts with the highest score (ties at random)."""
    room, found = budget * weight.sum(), 0.0
    for value in np.unique(score)[::-1]:
        group = score == value
        size = weight[group].sum()
        found += min(1.0, room / size) * weight[group & wrong].sum()
        room -= size
        if room <= 0:
            break
    return float(found / weight[wrong].sum())


def budget_table(u):
    rows = []
    for judge, d in u[~u.tie & (u.p_resolved > 0.5)].groupby("judge"):
        wrong, weight = d.maj_wrong.to_numpy(bool), d.weight.to_numpy(float)
        share = weight[wrong].sum() / weight.sum()
        for b in BUDGETS:
            rows.append({"judge": judge, "budget": b, "signal": "perfect", "caught": min(1.0, b / share)})
            rows.append({"judge": judge, "budget": b, "signal": "random", "caught": b})
            for s in SIGNALS:
                ok = d[s].notna().to_numpy()      # a few trajectories lack a score where the second judge was unparsed
                if ok.mean() > 0.95:
                    rows.append({"judge": judge, "budget": b, "signal": s,
                                 "caught": caught(d[s].to_numpy(float)[ok], wrong[ok], weight[ok], b)})
    return pd.DataFrame(rows)


def error_auroc(d, signal, weighting="natural"):
    d = d[~d.tie].dropna(subset=[signal])
    y = d.maj_wrong.astype(int)
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, d[signal], sample_weight=d.weight if weighting == "natural" else None))


def auroc_ci(part, signal, weighting, n_boot):
    """Same estimate and stratified trajectory bootstrap as cluster_bootstrap(part, error_auroc), vectorized."""
    n = len(part)
    strata = [np.sort(idx) for _, idx in sorted(part.groupby("stratum").indices.items())]
    strata = [idx[np.argsort(part.row_id.to_numpy()[idx])] for idx in strata]
    rng = np.random.default_rng(0)
    counts = np.stack([np.bincount(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in strata]), minlength=n)
                       for _ in range(n_boot)])
    counts = np.vstack([np.ones(n), counts])                    # first row: the point estimate
    score = part[signal].to_numpy(dtype=float)
    keep = ~np.isnan(score)
    y = part.maj_wrong.to_numpy(dtype=bool)[keep]
    w = part.weight.to_numpy()[keep] if weighting == "natural" else np.ones(keep.sum())
    values, code = np.unique(score[keep], return_inverse=True)
    onehot = np.zeros((keep.sum(), len(values)))
    onehot[np.arange(keep.sum()), code] = 1
    total = counts[:, keep] * w
    pos, neg = (total * y) @ onehot, (total * ~y) @ onehot
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
    draws = auc[1:][np.isfinite(auc[1:])]
    lo, hi = np.quantile(draws, [0.025, 0.975]) if draws.size else (np.nan, np.nan)
    return float(auc[0]), float(lo), float(hi)


def validity(d):
    y = d.target.astype(int)
    return float("nan") if y.nunique() < 2 else float(roc_auc_score(y, d.p_resolved, sample_weight=d.weight))


def natural_acc_minus_trivial(d):
    r = np.average(d.target, weights=d.weight)
    return float(np.average(d.p_correct, weights=d.weight) - max(r, 1 - r))


def tables(u, base_p, sample, tag_extra=None):
    signal_rows, judge_rows = [], []
    for judge, d in u.groupby("judge"):
        d = d.reset_index(drop=True)
        truth = d.target.astype(bool)
        j = {"judge": judge, "n": len(d), "samples": float(d.n_valid.mean()), "wrong_share": float(d[~d.tie].maj_wrong.mean()),
             "accuracy": float(d.p_correct.mean()), "sensitivity": float(d.p_correct[truth].mean()),
             "specificity": float(d.p_correct[~truth].mean()), "says_resolved": float(d.p_resolved.mean()),
             "parse_fail": float(d.parse_fail_rate.mean())}
        for name, stat in (("validity_auroc", validity), ("minus_trivial", natural_acc_minus_trivial)):
            j[name], j[name + "_lo"], j[name + "_hi"] = cluster_bootstrap(d, stat, N_BOOT)
        judge_rows.append(j)
        for scope, weighting in VARIANTS:
            part = SCOPES[scope](d[~d.tie]).reset_index(drop=True)
            for s in SIGNALS:
                if part[s].notna().sum() < 20:
                    continue
                est, lo, hi = auroc_ci(part, s, weighting, N_BOOT)
                signal_rows.append({"judge": judge, "scope": scope, "weighting": weighting, "signal": s,
                                    "n": len(part), "n_wrong": int(part.maj_wrong.sum()), "auroc": est, "lo": lo, "hi": hi})
    base = pd.DataFrame({"row_id": sample.row_id}).assign(p_resolved=base_p.loc[sample.row_id].to_numpy())
    base = base.merge(sample[["row_id", "target", "weight", "stratum"]], on="row_id")
    est, lo, hi = cluster_bootstrap(base, validity, N_BOOT)
    judge_rows.append({"judge": "tfidf-text-baseline", "n": len(base), "validity_auroc": est,
                       "validity_auroc_lo": lo, "validity_auroc_hi": hi})
    return pd.DataFrame(signal_rows), pd.DataFrame(judge_rows)


def fix_visibility(sample, patch_fn, cap):
    """Per trajectory: did the rendered patch include any hunk of a file the correct fix touches?"""
    out = {}
    for r in sample.itertuples():
        gold = {m.group(2) for m in _FILE.finditer(r.gold_patch or "")}
        starts = [m.start() for m in _FILE.finditer(patch_fn((r.generated_patch or "").strip())) if m.group(2) in gold]
        out[r.row_id] = "no_gold_file" if not starts else ("fix_cut_off" if min(starts) >= cap else "fix_visible")
    return pd.Series(out)


def units_for(cfg, judges):
    sample, results = load_inputs(cfg, judges)
    return sample, build_units(results, sample)


def main():
    cfg1 = load_config(ROOT / "configs" / "config.yaml")
    cfg2 = load_config(ROOT / "configs" / "openhands.yaml")
    cfg2f = load_config(ROOT / "configs" / "openhands_fixed.yaml")
    main_judges = [n for n in cfg1["judges"] if not n.startswith("abl-")]
    small = ["gemma-3-12b-local", "gemma-3-27b-local", "qwen3-14b-local", "qwen3-14b-think-local"]

    s1, u1 = units_for(cfg1, main_judges)
    s2, u2_small = units_for(cfg2, small)
    _, u2_new = units_for(cfg2f, [n for n in main_judges if n not in small and n != STRONG] + [STRONG])
    for name, cfg, sample, units in (("swe_agent", cfg1, s1, u1),
                                     ("openhands", cfg2f, s2, pd.concat([u2_small, u2_new], ignore_index=True))):
        out = ROOT / "results" / name / "analysis"
        base_p = text_baseline(sample, cfg["prompt"])
        u = add_signals(units, base_p)
        sig, judges = tables(u, base_p, sample)
        sig.to_csv(out / "signals_error_auroc.csv", index=False)
        judges.to_csv(out / "signals_judges.csv", index=False)
        budget_table(u).to_csv(out / "signals_budget.csv", index=False)
        print(f"\n===== {name}: judges\n{judges.round(3).to_string(index=False)}")
        print(f"\n===== {name}: AUROC for detecting the judge's own errors\n"
              f"{sig.pivot(index=['scope', 'weighting', 'judge'], columns='signal', values='auroc').round(3).to_string()}")
        mech = mechanism_tables(u[u.judge == STRONG], sample)[0]
        mech.to_csv(out / "signals_mechanism_strong.csv", index=False)
        print(mech.to_string(index=False))

    # Dataset 2: does anything change when the fix is visible?
    new = fix_visibility(s2, source_first, 30000)
    old = fix_visibility(s2, lambda p: p, 6000)
    rows = []
    for judge, d in pd.concat([u2_small, u2_new]).groupby("judge"):
        vis = old if judge in small else new
        for group, g in d.groupby(d.row_id.map(vis)):
            truth = g.target.astype(bool)
            rows.append({"judge": judge, "group": group, "n": len(g), "specificity": float(g.p_correct[~truth].mean()),
                         "sensitivity": float(g.p_correct[truth].mean()), "validity_auroc": validity(g)})
    vis_table = pd.DataFrame(rows)
    vis_table.to_csv(ROOT / "results" / "openhands" / "analysis" / "signals_fix_visibility.csv", index=False)
    print(f"\n===== openhands: by whether the judge saw the fix\n{vis_table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
