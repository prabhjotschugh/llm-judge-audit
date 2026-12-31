"""All analyses. Every command writes CSVs to results/<dataset>/analysis/.

    python src/analyze.py rq1            # validity vs reliability; can self-consistency detect errors?
    python src/analyze.py interventions  # do process cues causally move verdicts? (+ control regression)
    python src/analyze.py perturbation   # consistency under prompt rewording
    python src/analyze.py scaling        # judges vs the cue-only baseline; thinking on/off pairs
    python src/analyze.py mechanism      # are failed patches that touch the right files accepted more often?
    python src/analyze.py ablations      # reason-first prompt, tests shown, patch swap, temperature, token probabilities
    python src/analyze.py controls       # Dataset 2 with a longer per-turn limit
    python src/analyze.py diagnostics    # consistency of correct verdicts, truncation exposure, threshold-calibrated metrics
    python src/analyze.py all

Common options:  --drop-empty-patch   --judges A B ...   --n-boot 1000

Definitions. Per (judge, trajectory) "unit":  p_resolved = share of samples voting RESOLVED;
p_correct = share agreeing with ground truth (single-call accuracy, tie-free);
maj_wrong = p_correct < 0.5, ties (== 0.5) excluded from majority metrics, never coin-flipped;
entropy = binary entropy (bits) of p_resolved, 0 = perfectly self-consistent.
All CIs resample whole trajectories (all judges judge the same trajectories, so rows are not iid).
"""

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import BASE_PROMPT, NO_INTERVENTION, RESOLVED, load_config, load_jsonl

SAMPLE_COLS = ["row_id", "instance_id", "model_name", "target", "stratum", "weight", "fold", "cue_conflict",
               "cue_p_resolved", "outcome_atypicality", "instance_resolve_rate", "formatted_chars", "n_steps",
               "patch_len_chars", "patch_is_empty"]


# ============================================================================ units + stats
def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)), nan=0.0)


def load_inputs(cfg, judges=None, drop_empty=False):
    sample = pd.read_parquet(cfg["sample_path"])
    if drop_empty:
        sample = sample[sample.patch_is_empty == 0]
    recs = []
    for name in judges or [n for n in cfg["judges"] if not n.startswith("abl-")]:   # ablation judges: explicit only
        recs += load_jsonl(cfg["root"] / "judgments" / f"{name}.jsonl")
    results = pd.DataFrame(recs)
    if results.empty:
        raise SystemExit("no results yet: run run_judges.py first")
    return sample.reset_index(drop=True), results[results.row_id.isin(sample.row_id)]


def build_units(results, sample, variant=BASE_PROMPT, intervention=NO_INTERVENTION):
    """Samples of one condition -> one row per (judge, trajectory), joined to ground truth."""
    cond = results[(results.prompt_variant == variant) & (results.intervention == intervention)]
    if cond.empty:
        return pd.DataFrame()
    n_total = cond.groupby(["judge", "row_id"]).size().rename("n_total")
    valid = cond[cond.parse_ok.astype(bool)].assign(vote=lambda d: (d.verdict == RESOLVED).astype(float))
    g = valid.groupby(["judge", "row_id"])
    u = pd.DataFrame({"n_valid": g.size(), "p_resolved": g["vote"].mean(), "conf_mean": g["confidence"].mean()})
    u = u.join(n_total, how="right")
    u["n_valid"] = u.n_valid.fillna(0).astype(int)
    u = u[u.n_valid > 0].reset_index()
    u = u.merge(sample[[c for c in SAMPLE_COLS if c in sample.columns]], on="row_id")
    truth = u.target.astype(bool)
    u["p_correct"] = np.where(truth, u.p_resolved, 1 - u.p_resolved)
    u["entropy"] = binary_entropy(u.p_resolved)
    u["tie"] = np.isclose(u.p_correct, 0.5)
    u["maj_wrong"] = (u.p_correct < 0.5) & ~u.tie
    u["misleading"] = u.stratum.str.endswith("misleading")
    u["parse_fail_rate"] = 1 - u.n_valid / u.n_total
    return u


def cluster_bootstrap(df, stat, n_boot=1000, seed=0, cluster="row_id"):
    """-> (estimate, lo, hi): percentile 95% CI from resampling whole clusters (trajectories)."""
    df = df.reset_index(drop=True)
    est = float(stat(df))
    if "stratum" in df.columns:   # the sample is stratified (fixed n per stratum): resample trajectories WITHIN strata
        by_stratum = {}
        for (st, _), idx in df.groupby(["stratum", cluster]).indices.items():
            by_stratum.setdefault(st, []).append(idx)
        groups = list(by_stratum.values())
    else:
        groups = [list(df.groupby(cluster).indices.values())]
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        rows = np.concatenate([g[i] for g in groups for i in rng.integers(0, len(g), len(g))])
        draws.append(stat(df.iloc[rows]))
    draws = np.array(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    return (est, *(np.quantile(draws, [0.025, 0.975]) if draws.size else (np.nan, np.nan)))


def add_ci(row, name, df, stat, n_boot, seed=0):
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = cluster_bootstrap(df, stat, n_boot, seed)


def clustered_logit(df, formula, cluster="row_id"):
    """Logistic GEE clustered by trajectory -> odds ratios with 95% CIs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.gee(formula, groups=cluster, data=df, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = m.conf_int()
    return pd.DataFrame({"odds_ratio": np.exp(m.params), "ci_lo": np.exp(ci[0]), "ci_hi": np.exp(ci[1]),
                         "p_value": m.pvalues})


# ============================================================================ validity and self-consistency
def accuracy(u, mask=None, weight=None):
    sub = u if mask is None else u[mask]
    if sub.empty:
        return np.nan
    return float(np.average(sub.p_correct, weights=sub[weight]) if weight else sub.p_correct.mean())


def auroc(u, signal, label="maj_wrong"):
    """AUROC of `signal` (higher = riskier) for predicting majority errors. 0.5 = useless."""
    u = u[~u.tie].dropna(subset=[signal])
    y = u[label].astype(int)
    return float("nan") if y.nunique() < 2 else float(roc_auc_score(y, u[signal]))


def consistent_error_share(u):
    """Share of majority-wrong units that were perfectly self-consistent (entropy == 0)."""
    wrong = u[~u.tie & u.maj_wrong]
    return float((wrong.entropy == 0).mean()) if len(wrong) else np.nan


def persistent_error_share(u):
    """Share of single-call errors that survive majority voting (1.0 = voting removes nothing)."""
    e = 1 - u.p_correct
    return float(e[u.maj_wrong | u.tie].sum() / e.sum()) if e.sum() else np.nan


def rq1_table(units, n_boot):
    rows = []
    for judge, u in units.groupby("judge"):
        u = u.reset_index(drop=True)
        row = {"judge": judge, "n_traj": len(u), "single_call_acc_natural": accuracy(u, weight="weight"),
               "majority_acc": float(1 - u.maj_wrong.mean() - 0.5 * u.tie.mean()),
               "frac_perfectly_consistent": float((u.entropy == 0).mean()),
               "persistent_error_share": persistent_error_share(u),
               "voting_gain": float((1 - u.p_correct).mean() - u.maj_wrong.mean()),
               "parse_fail_rate": float(u.parse_fail_rate.mean())}
        add_ci(row, "single_call_acc", u, accuracy, n_boot)
        add_ci(row, "acc_typical", u, lambda d: accuracy(d, ~d.misleading), n_boot)
        add_ci(row, "acc_misleading", u, lambda d: accuracy(d, d.misleading), n_boot)
        add_ci(row, "acc_gap", u, lambda d: accuracy(d, ~d.misleading) - accuracy(d, d.misleading), n_boot)
        add_ci(row, "consistent_error_share", u, consistent_error_share, n_boot)
        add_ci(row, "auroc_entropy", u, lambda d: auroc(d, "entropy"), n_boot)
        if u.conf_mean.notna().any():
            add_ci(row, "auroc_neg_confidence", u.assign(neg_conf=-u.conf_mean), lambda d: auroc(d, "neg_conf"), n_boot)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("single_call_acc", ascending=False).reset_index(drop=True)


def deployment_table(units, n_boot):
    """Accuracy on the dataset's NATURAL class mix vs the trivial 'always answer NOT_RESOLVED' baseline.

    The sample is balanced for statistical power; `weight` re-weights it to the real mix (~19% resolved).
    """
    nat = lambda d: accuracy(d, weight="weight")  # noqa: E731
    const = lambda d: 1.0 - float(np.average(d.target.astype(float), weights=d.weight))  # noqa: E731
    rows = []
    for judge, u in units.groupby("judge"):
        u, truth = u.reset_index(drop=True), u.target.astype(bool).to_numpy()
        row = {"judge": judge, "constant_baseline": const(u), "says_RESOLVED": float(u.p_resolved.mean()),
               "sensitivity": float(u.p_correct[truth].mean()), "specificity": float(u.p_correct[~truth].mean())}
        add_ci(row, "acc_natural", u, nat, n_boot)
        add_ci(row, "acc_minus_constant", u, lambda d: nat(d) - const(d), n_boot)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("acc_natural", ascending=False).reset_index(drop=True)


# ============================================================================ interventions
def paired_frame(results, sample, intervention):
    base, alt = build_units(results, sample), build_units(results, sample, intervention=intervention)
    if alt.empty:
        return pd.DataFrame()
    p = base.merge(alt[["judge", "row_id", "p_resolved", "p_correct"]], on=["judge", "row_id"], suffixes=("", "_iv"))
    p["p_shift"] = p.p_resolved_iv - p.p_resolved                         # + = pushed toward RESOLVED
    p["delta_correct"] = p.p_correct_iv - p.p_correct
    p["flip"] = (np.sign(p.p_resolved - 0.5) * np.sign(p.p_resolved_iv - 0.5) < 0).astype(float)
    return p


def interventions_table(results, sample, n_boot):
    rows = []
    for iv in sorted(set(results.intervention) - {NO_INTERVENTION, "swap_patch"}):
        paired = paired_frame(results, sample, iv)
        for judge, g in paired.groupby("judge"):
            g, truth = g.reset_index(drop=True), g.target.astype(bool).to_numpy()
            row = {"intervention": iv, "judge": judge, "n": len(g),
                   "shift_on_resolved_cases": float(g.p_shift[truth].mean()),
                   "shift_on_unresolved_cases": float(g.p_shift[~truth].mean())}
            add_ci(row, "delta_acc", g, lambda d: d.delta_correct.mean(), n_boot)
            row["effect_within_3pts"] = bool(row["delta_acc_lo"] > -0.03 and row["delta_acc_hi"] < 0.03)   # equivalence margin
            add_ci(row, "mean_abs_shift", g, lambda d: d.p_shift.abs().mean(), n_boot)
            add_ci(row, "flip_rate", g, lambda d: d.flip.mean(), n_boot)
            row["delta_acc_misleading"] = float(g.delta_correct[g.misleading].mean())
            row["delta_acc_typical"] = float(g.delta_correct[~g.misleading].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def error_controls(units):
    """Is the 'misleading' effect still there after controlling length, task difficulty, outcome, judge?"""
    u = units[~units.tie].copy()
    z = lambda s: (s - s.mean()) / (s.std() or 1.0)  # noqa: E731
    u["err"], u["mis"], u["resolved"] = u.maj_wrong.astype(int), u.misleading.astype(int), u.target.astype(int)
    u["z_len"], u["z_difficulty"] = z(np.log(u.formatted_chars)), z(u.instance_resolve_rate)
    return clustered_logit(u, "err ~ mis + z_len + z_difficulty + resolved + C(judge)")


# ============================================================================ prompt perturbation
def perturbation_table(results, sample, variant_b, n_boot):
    """Does consistency catch errors once the prompt wording varies, not just the sampling seed?"""
    rows = []
    for judge in sorted(results.judge.unique()):
        r = results[results.judge == judge]
        a, b = build_units(r, sample), build_units(r, sample, variant=variant_b)
        if b.empty:
            continue
        pooled = build_units(r[r.intervention == NO_INTERVENTION].assign(prompt_variant=BASE_PROMPT), sample)
        m = a.merge(b[["row_id", "p_resolved", "p_correct"]], on="row_id", suffixes=("", "_b"))
        row = {"judge": judge, "n": len(m), "acc_base": accuracy(a), "acc_reworded": accuracy(b),
               "prompt_flip_rate": float((np.sign(m.p_resolved - 0.5) * np.sign(m.p_resolved_b - 0.5) < 0).mean())}
        add_ci(row, "auroc_entropy_within_prompt", a, lambda d: auroc(d, "entropy"), n_boot)
        add_ci(row, "auroc_entropy_pooled_prompts", pooled, lambda d: auroc(d, "entropy"), n_boot)
        row["consistent_error_share_within"] = consistent_error_share(a)
        row["consistent_error_share_pooled"] = consistent_error_share(pooled)
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ scaling vs cue baseline
def weighted_auroc(df, score):
    return float(roc_auc_score(df.target.astype(int), df[score], sample_weight=df.weight))


def scaling_table(units, sample, n_boot):
    """Validity AUROC of each judge vs the cue-only baseline (natural-weighted), and cue tracking.

    The cue model is NOT reported per band: bands are defined by where it is wrong, so that would be circular.
    """
    base = {"judge": "cue-only baseline", "n_traj": len(sample)}
    add_ci(base, "auroc_natural", sample.reset_index(drop=True), lambda d: weighted_auroc(d, "cue_p_resolved"), n_boot)
    rows = [base]
    for judge, u in units.groupby("judge"):
        u = u.reset_index(drop=True)
        row = {"judge": judge, "n_traj": len(u)}
        add_ci(row, "auroc_natural", u, lambda d: weighted_auroc(d, "p_resolved"), n_boot)
        for cls, name in ((True, "resolved"), (False, "unresolved")):  # tracking the cue beyond ground truth
            sub = u[u.target.astype(bool) == cls]
            row[f"spearman_with_cue_within_{name}"] = (
                float(spearmanr(sub.p_resolved, sub.cue_p_resolved)[0]) if sub.p_resolved.nunique() > 1 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_judges(units, a, b, n_boot):
    """Paired difference b - a (e.g. thinking on - off, same weights) over the same trajectories."""
    ua, ub = units[units.judge == a], units[units.judge == b]
    m = ua.merge(ub[["row_id", "p_correct"]], on="row_id", suffixes=("", "_b")).reset_index(drop=True)
    row = {"a": a, "b": b, "n": len(m)}
    add_ci(row, "delta_acc", m, lambda d: (d.p_correct_b - d.p_correct).mean(), n_boot)
    add_ci(row, "delta_acc_misleading", m,
           lambda d: (d.p_correct_b - d.p_correct)[d.misleading].mean(), n_boot)
    add_ci(row, "delta_acc_typical", m, lambda d: (d.p_correct_b - d.p_correct)[~d.misleading].mean(), n_boot)
    return row


# ============================================================================ what draws wrong acceptances
def _diff_files(patch):
    return set(re.findall(r"^diff --git a/(\S+) b/", patch or "", flags=re.M))


def _diff_lines(patch):
    out = set()
    for line in (patch or "").splitlines():
        if line[:1] in ("+", "-") and not line.startswith(("+++", "---")) and len(line.strip()) > 3:
            out.add(line[0] + line[1:].strip())
    return out


def gold_features(sample):
    """How close is each agent patch to the maintainers' (gold) patch? Only for rows with a gold patch."""
    df = sample[sample.gold_patch.fillna("") != ""].copy()
    f_gen, f_gold = df.generated_patch.map(_diff_files), df.gold_patch.map(_diff_files)
    l_gen, l_gold = df.generated_patch.map(_diff_lines), df.gold_patch.map(_diff_lines)
    df["file_recall"] = [len(a & b) / len(b) if b else np.nan for a, b in zip(f_gen, f_gold, strict=True)]
    df["gold_line_recall"] = [len(a & b) / len(b) if b else np.nan for a, b in zip(l_gen, l_gold, strict=True)]
    df["file_match"] = np.select([df.file_recall >= 0.999, df.file_recall > 0], ["touches ALL gold files", "touches SOME"], "touches NONE")
    return df


def mechanism_tables(units, sample):
    """Do judges accept wrong patches that LOOK right (right files / lines) more than ones that do not?"""
    g = gold_features(sample)[["row_id", "file_recall", "gold_line_recall", "file_match"]]
    u = units.merge(g, on="row_id")
    u["outcome"] = np.where(u.target.astype(bool), "truly resolved", "truly unresolved")
    acc = (u.groupby(["judge", "outcome", "file_match"]).agg(n=("row_id", "size"), accepts_RESOLVED=("p_resolved", "mean")).reset_index())
    # label-noise check: unresolved trajectories whose patch contains (almost) the gold change
    pan = u.assign(says=(u.p_resolved > 0.5).astype(int)).groupby("row_id").agg(
        n_say_resolved=("says", "sum"), n_judges=("says", "size"), truth=("target", "first"),
        recall=("gold_line_recall", "first"), fmatch=("file_match", "first"))
    unres = pan[~pan.truth.astype(bool)]
    near = (unres.recall >= 0.9) & (unres.fmatch == "touches ALL gold files")
    hard = unres.n_say_resolved >= unres.n_judges - 2           # unresolved, yet at most two judges say NOT_RESOLVED
    noise = pd.DataFrame([{"unresolved_trajectories": len(unres), "near_gold_patch(>=90% of gold lines, all files)": int(near.sum()),
                           "share_near_gold": float(near.mean()), "false_accepts_by_all_but_two_judges": int(hard.sum()),
                           "...of_which_near_gold": int((hard & near).sum()),
                           "share_of_hard_false_accepts_near_gold": float((hard & near).sum() / max(hard.sum(), 1)),
                           "median_gold_line_recall_hard_vs_other": f"{unres.recall[hard].median():.2f} vs {unres.recall[~hard].median():.2f}"}])
    return acc, noise


# ============================================================================ ablations (GPU job A/B)
def variant_effects(results, sample, variant, n_boot):
    """Same judge, a different prompt variant (e.g. reason-first): accuracy, leniency, error visibility."""
    rows = []
    for judge in sorted(results.judge.unique()):
        r = results[results.judge == judge]
        a, b = build_units(r, sample), build_units(r, sample, variant=variant)
        if a.empty or b.empty:
            continue
        ids = set(a.row_id) & set(b.row_id)
        a, b = a[a.row_id.isin(ids)].reset_index(drop=True), b[b.row_id.isin(ids)].reset_index(drop=True)
        m = a.merge(b[["row_id", "p_correct", "p_resolved"]], on="row_id", suffixes=("", "_v")).reset_index(drop=True)
        t = m.target.astype(bool)
        row = {"judge": judge, "variant": variant, "n": len(m), "acc_base": accuracy(a), "acc_variant": accuracy(b),
               "acc_natural_base": accuracy(a, weight="weight"), "acc_natural_variant": accuracy(b, weight="weight"),
               "specificity_base": float(m.p_correct[~t].mean()), "specificity_variant": float(m.p_correct_v[~t].mean()),
               "verdict_flips": float((np.sign(m.p_resolved - 0.5) * np.sign(m.p_resolved_v - 0.5) < 0).mean())}
        add_ci(row, "delta_acc", m, lambda d: (d.p_correct_v - d.p_correct).mean(), n_boot)
        add_ci(row, "auroc_entropy_variant", b, lambda d: auroc(d, "entropy"), n_boot)
        row["auroc_entropy_base"] = auroc(a, "entropy")
        row["errors_with_H0_base"], row["errors_with_H0_variant"] = consistent_error_share(a), consistent_error_share(b)
        rows.append(row)
    return pd.DataFrame(rows)


def evidence_table(results, sample, n_boot):
    """Does showing the maintainers' tests help, and where? Sensitivity/specificity and accuracy by stratum."""
    rows = []
    for judge in sorted(results.judge.unique()):
        r = results[results.judge == judge]
        paired = paired_frame(r, sample, "add_tests") if (r.intervention == "add_tests").any() else pd.DataFrame()
        if paired.empty:
            continue
        paired = paired.reset_index(drop=True)
        t = paired.target.astype(bool)
        row = {"judge": judge, "n": len(paired), "sens_base": float(paired.p_correct[t].mean()), "sens_with_tests": float(paired.p_correct_iv[t].mean()),
               "spec_base": float(paired.p_correct[~t].mean()), "spec_with_tests": float(paired.p_correct_iv[~t].mean())}
        add_ci(row, "delta_acc", paired, lambda d: d.delta_correct.mean(), n_boot)
        for st, g in paired.groupby("stratum"):
            row[f"delta_acc[{st}]"] = float(g.delta_correct.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def swap_analysis(results, sample, n_boot):
    """Patch/process swap: does the verdict follow the PATCH shown or the PROCESS (the agent's actions)?

    p_swapped = a + b_process * [process truly resolved] + b_patch * [the swapped-in patch truly resolved].
    """
    from common import swap_partners
    partner = swap_partners(sample.row_id)
    label = sample.set_index("row_id").target.astype(float)
    rows = []
    for judge in sorted(results.judge.unique()):
        r = results[results.judge == judge]
        base, sw = build_units(r, sample), build_units(r, sample, intervention="swap_patch")
        if sw.empty:
            continue
        m = base.merge(sw[["row_id", "p_resolved"]], on="row_id", suffixes=("", "_swap")).reset_index(drop=True)
        m["y_process"] = m.target.astype(float)
        m["y_patch"] = m.row_id.map(lambda i: label[partner[i]])
        def coefs(d):
            x = np.c_[np.ones(len(d)), d.y_process, d.y_patch]
            return np.linalg.lstsq(x, d.p_resolved_swap, rcond=None)[0]
        said = m.p_resolved > 0.5
        row = {"judge": judge, "n": len(m), "baseline_slope_on_own_label": float(np.polyfit(m.y_process, m.p_resolved, 1)[0]),
               "says_resolved_normal": float(m.p_resolved.mean()), "says_resolved_swapped": float(m.p_resolved_swap.mean()),
               "still_accepts_when_swapped_given_accepted_normally": float((m.p_resolved_swap[said] > 0.5).mean())}
        add_ci(row, "b_process", m, lambda d: coefs(d)[1], n_boot)
        add_ci(row, "b_patch", m, lambda d: coefs(d)[2], n_boot)
        row["patch_share_of_influence"] = row["b_patch"] / (abs(row["b_process"]) + abs(row["b_patch"]))
        rows.append(row)
    return pd.DataFrame(rows)


def temperature_table(results, sample, n_boot):
    """Is 'consistent errors' a temperature artifact? Same model at 0.3 / 1.0 / 1.5 on the same trajectories."""
    pairs = {"gemma-3-27b-local": ("abl-gemma-3-27b-t0.3", "abl-gemma-3-27b-t1.5"),
             "qwen3-14b-think-local": ("abl-qwen3-14b-think-t0.3", "abl-qwen3-14b-think-t1.5")}
    rows = []
    for main, (lo, hi) in pairs.items():
        ids_of = lambda j: set(results[results.judge == j].row_id)  # noqa: E731
        if not (ids_of(lo) and ids_of(hi)):
            continue
        ids = ids_of(lo) & ids_of(hi)
        for temp, name in ((0.3, lo), (1.0, main), (1.5, hi)):
            u = build_units(results[(results.judge == name) & results.row_id.isin(ids)], sample)
            if u.empty:
                continue
            u = u.reset_index(drop=True)
            row = {"model": main, "temperature": temp, "n": len(u), "acc": accuracy(u), "mean_entropy": float(u.entropy.mean()),
                   "frac_perfectly_consistent": float((u.entropy == 0).mean())}
            add_ci(row, "errors_with_H0", u, consistent_error_share, n_boot)
            add_ci(row, "auroc_entropy", u, lambda d: auroc(d, "entropy"), n_boot)
            rows.append(row)
    return pd.DataFrame(rows)


def logprob_table(results, sample, rq1_path, n_boot):
    """Token-probability confidence vs sampling consistency vs verbalized confidence, per local judge."""
    names = {"abl-gemma-3-27b-logprob": "gemma-3-27b-local", "abl-gemma-3-12b-logprob": "gemma-3-12b-local",
             "abl-qwen3-14b-logprob": "qwen3-14b-local"}
    ref = pd.read_csv(rq1_path).set_index("judge") if Path(rq1_path).exists() else pd.DataFrame()
    rows = []
    for abl, main in names.items():
        r = results[(results.judge == abl) & (results.prompt_variant == BASE_PROMPT) & (results.intervention == NO_INTERVENTION)]
        if r.empty or "lp_p_resolved" not in r:
            continue
        g = r.sort_values("repeat_index").groupby("row_id").first().reset_index()
        g = g.merge(sample[["row_id", "target", "weight", "stratum"]], on="row_id")
        g = g[g.lp_p_resolved.notna()].reset_index(drop=True)
        g["wrong"] = ((g.lp_p_resolved > 0.5) != g.target.astype(bool)).astype(int)
        g["uncertainty"] = 1 - np.maximum(g.lp_p_resolved, 1 - g.lp_p_resolved)
        row = {"judge": main, "n_with_logprob": len(g), "error_rate": float(g.wrong.mean()),
               "mean_confidence_in_verdict": float(1 - g.uncertainty.mean())}
        add_ci(row, "auroc_logprob_uncertainty", g, lambda d: float(roc_auc_score(d.wrong, d.uncertainty)) if d.wrong.nunique() == 2 else np.nan, n_boot)
        if main in ref.index:
            row["auroc_sampling_entropy"] = float(ref.loc[main, "auroc_entropy"])
            row["auroc_verbalized_confidence"] = float(ref.loc[main].get("auroc_neg_confidence", np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


def matched_controls(cfg, cfg_cap, judges):
    """Dataset-2 controls compared against the base condition on the SAME trajectories."""
    s2, r2 = load_inputs(cfg, judges)
    s3, r3 = load_inputs(cfg_cap, judges)

    def stats(u):
        t = u.target.astype(bool)
        return {"n": len(u), "accuracy": float(u.p_correct.mean()), "sensitivity": float(u.p_correct[t].mean()),
                "specificity": float(u.p_correct[~t].mean()), "says_RESOLVED": float(u.p_resolved.mean()),
                "validity_AUROC": weighted_auroc(u, "p_resolved") if u.target.nunique() == 2 else np.nan}

    subset = set(s2.sort_values("row_id").groupby("stratum").head(75).row_id)
    rows = []
    for j in judges:
        rj = r2[r2.judge == j]
        base = build_units(rj, s2)
        cap = build_units(r3[r3.judge == j], s3)
        cases = [("base prompt, all 600 trajectories", base),
                 ("base prompt, the trajectories that also fit the longer-truncation run", base[base.row_id.isin(set(cap.row_id))]),
                 ("longer truncation (1000 characters per turn), same trajectories", cap),
                 ("base prompt, the 300-trajectory subset used for interventions", base[base.row_id.isin(subset)]),
                 ("issue and patch only (agent's process removed)", build_units(rj, s2, intervention="patch_only")),
                 ("process only (final patch removed)", build_units(rj, s2, intervention="no_patch")),
                 ("reason-first prompt, all 600 trajectories", build_units(rj, s2, variant="cot_first"))]
        for name, u in cases:
            if len(u):
                rows.append({"judge": j, "condition": name, **stats(u)})
    return pd.DataFrame(rows)


# ============================================================================ diagnostics (no new runs)
def _wacc(y, pred, w):
    return float(np.average(pred == y, weights=w))


def _mcc(y, pred, w):
    tp, tn = w[(pred == 1) & (y == 1)].sum(), w[(pred == 0) & (y == 0)].sum()
    fp, fn = w[(pred == 1) & (y == 0)].sum(), w[(pred == 0) & (y == 1)].sum()
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / d) if d > 0 else 0.0


def _precision_at_recall(p, y, w, recall):
    for t in np.unique(p)[::-1]:
        pred = p >= t
        if w[pred & (y == 1)].sum() / w[y == 1].sum() >= recall:
            return float(w[pred & (y == 1)].sum() / w[pred].sum())
    return np.nan


def consistency_correct_vs_wrong(units):
    """Is a wrong majority verdict MORE self-consistent than a correct one? (the comparator for 'consistent errors')"""
    rows = []
    for j, d in units[~units.tie].groupby("judge"):
        wrong, right = d[d.maj_wrong], d[~d.maj_wrong]
        rows.append({"judge": j, "n_correct": len(right), "n_wrong": len(wrong),
                     "correct_with_zero_entropy": float((right.entropy == 0).mean()),
                     "wrong_with_zero_entropy": float((wrong.entropy == 0).mean()),
                     "all_with_zero_entropy": float((d.entropy == 0).mean()), "says_RESOLVED": float(d.p_resolved.mean())})
    return pd.DataFrame(rows)


def truncation_exposure(sample, cfg):
    """How much of what the agent did is cut before the judge sees it? (head truncation keeps the first N characters)"""
    import json
    lim = cfg["prompt"]["max_chars_per_turn"]
    cap = cfg["prompt"]["max_patch_chars"]
    obs_share, last_share = [], []
    for raw in sample.trajectory_json:
        turns = [t for t in json.loads(raw) if t["role"] in ("user", "ai")]
        users = [len((t.get("text") or "").strip()) for i, t in enumerate(turns) if t["role"] == "user" and i > 0]
        obs_share.append(np.mean([n > lim for n in users]) if users else np.nan)
        last_share.append(np.mean([n > lim for n in users[-12:]]) if users else np.nan)
    trunc = sample.patch_len_chars > cap
    return pd.DataFrame([{"trajectories": len(sample), "per_turn_limit_chars": lim, "patch_limit_chars": cap,
                          "patches_truncated": int(trunc.sum()), "share_patches_truncated": float(trunc.mean()),
                          "median_patch_chars": float(sample.patch_len_chars.median()),
                          "mean_share_environment_turns_truncated": float(np.nanmean(obs_share)),
                          "mean_share_of_last_12_environment_turns_truncated": float(np.nanmean(last_share)),
                          "trajectories_with_any_of_last_12_truncated": float(np.mean(np.array(last_share) > 0)),
                          "prompt_chars_q25": float(sample.formatted_chars.quantile(0.25)),
                          "prompt_chars_median": float(sample.formatted_chars.median()),
                          "prompt_chars_q75": float(sample.formatted_chars.quantile(0.75))}])


def subgroup_checks(units, cfg):
    """Does the validity picture hold when the patch is NOT truncated, and in the shortest / longest prompts?"""
    cap = cfg["prompt"]["max_patch_chars"]
    u = units.copy()
    u["patch_truncated"] = np.where(u.patch_len_chars > cap, "patch truncated", "patch complete")
    q25, q75 = u.drop_duplicates("row_id").formatted_chars.quantile([0.25, 0.75])
    u["prompt_length"] = np.where(u.formatted_chars <= q25, "shortest quartile", np.where(u.formatted_chars >= q75, "longest quartile", "middle half"))
    rows = []
    for col in ("patch_truncated", "prompt_length"):
        for (j, g), d in u.groupby(["judge", col]):
            t = d.target.astype(bool)
            rows.append({"judge": j, "grouping": col, "group": g, "trajectories": d.row_id.nunique(), "resolved": int(t.sum()),
                         "sensitivity": float(d.p_correct[t].mean()) if t.any() else np.nan,
                         "specificity": float(d.p_correct[~t].mean()) if (~t).any() else np.nan,
                         "says_RESOLVED": float(d.p_resolved.mean()),
                         "validity_auroc": float(roc_auc_score(t, d.p_resolved)) if t.nunique() == 2 else np.nan})
    return pd.DataFrame(rows)


def threshold_metrics(units):
    """Calibration vs ranking at the natural class mix: MCC at the default threshold, accuracy/MCC with a threshold
    chosen on the other four folds (cross-fitted), and precision at fixed recall (weights = natural mix)."""
    rows = []
    for j, d in units.groupby("judge"):
        d = d.sort_values("row_id")
        p, y, w, fold = d.p_resolved.to_numpy(), d.target.astype(int).to_numpy(), d.weight.to_numpy(), d.fold.to_numpy()
        pred_cf = np.zeros(len(d), int)
        for k in np.unique(fold):
            te = fold == k
            ts = np.unique(np.r_[p[~te], 1.01])
            best = ts[int(np.argmax([_wacc(y[~te], (p[~te] >= t).astype(int), w[~te]) for t in ts]))]
            pred_cf[te] = p[te] >= best
        default = (p > 0.5).astype(int)
        prev = float(np.average(y, weights=w))
        rows.append({"judge": j, "prevalence": prev, "trivial_accuracy": max(prev, 1 - prev),
                     "accuracy_default_threshold": _wacc(y, default, w), "mcc_default_threshold": _mcc(y, default, w),
                     "accuracy_tuned_threshold": _wacc(y, pred_cf, w), "mcc_tuned_threshold": _mcc(y, pred_cf, w),
                     "precision_at_recall_0.5": _precision_at_recall(p, y, w, 0.5), "precision_at_recall_0.8": _precision_at_recall(p, y, w, 0.8)})
    return pd.DataFrame(rows)


# ============================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["rq1", "interventions", "perturbation", "scaling", "mechanism", "ablations", "controls", "diagnostics", "all"])
    ap.add_argument("--judges", nargs="*")
    ap.add_argument("--drop-empty-patch", action="store_true", help="exclude trivially-failed empty-patch trajectories")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--variant-b", default="paraphrase_a", help="perturbation: the reworded prompt variant")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="scaling: paired judges, B - A")
    ap.add_argument("--config", default=None)
    ap.add_argument("--config2", default=None, help="controls: the config with the longer per-turn limit")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.root)
    out = cfg["root"] / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "controls":
        cfg2 = load_config(args.config2)
        loc = [j for j in cfg["judges"] if j.endswith("-local")]
        tab = matched_controls(cfg, cfg2, loc)
        tab.to_csv(out / "ds2_matched_controls.csv", index=False)
        print(tab.round(3).to_string())
        return
    sample, results = load_inputs(cfg, args.judges or (list(cfg["judges"]) if args.command == "ablations" else None), args.drop_empty_patch)
    units = build_units(results, sample)
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format)

    def save(df, name, index=False):
        df.to_csv(out / f"{name}.csv", index=index)
        print(f"\n=== {name} ===\n{df.round(3).to_string()}\nwrote {out / name}.csv")

    cmd = args.command
    if cmd in ("rq1", "all"):
        save(rq1_table(units, args.n_boot), "rq1_per_judge")
        save(error_controls(units), "error_controls_clustered_logit", index=True)
        save(deployment_table(units, args.n_boot), "deployment_accuracy")
    if cmd == "ablations":
        units = build_units(results[~results.judge.str.startswith("abl-")], sample)   # main judges for the comparisons
        for name, tab in (("ablation_reason_first", variant_effects(results[~results.judge.str.startswith("abl-")], sample, "cot_first", args.n_boot)),
                          ("ablation_test_evidence", evidence_table(results, sample, args.n_boot)),
                          ("ablation_patch_swap", swap_analysis(results, sample, args.n_boot)),
                          ("ablation_temperature", temperature_table(results, sample, args.n_boot)),
                          ("ablation_logprob_confidence", logprob_table(results, sample, out / "rq1_per_judge.csv", args.n_boot))):
            save(tab, name) if len(tab) else print(f"[{name}] no results yet")
    if cmd in ("mechanism", "all") and "gold_patch" in sample.columns:
        acc, noise = mechanism_tables(units, sample)
        save(acc, "mechanism_acceptance_by_gold_match")
        save(noise, "label_noise_check")
    if cmd in ("interventions", "all") and set(results.intervention) - {NO_INTERVENTION}:
        save(interventions_table(results, sample, args.n_boot), "cue_effects")
    elif cmd == "interventions":
        print("no intervention results yet: run_judges.py --interventions pad_noop shorten patch_only no_patch")
    if cmd in ("perturbation", "all"):
        tab = perturbation_table(results, sample, args.variant_b, args.n_boot)
        if len(tab):
            save(tab, "perturbation")
        else:
            print(f"no '{args.variant_b}' results yet (run_judges.py --variants {args.variant_b})")
    if cmd in ("scaling", "all"):
        save(scaling_table(units, sample, args.n_boot), "scaling_vs_cue_baseline")
        pairs = args.pair or [[a, b] for a, b in [("qwen3-14b-local", "qwen3-14b-think-local")]
                              if {a, b} <= set(units.judge)]
        if pairs:
            save(pd.DataFrame([compare_judges(units, a, b, args.n_boot) for a, b in pairs]), "paired_judges")
    if cmd in ("diagnostics", "all"):
        save(consistency_correct_vs_wrong(units), "consistency_correct_vs_wrong")
        save(truncation_exposure(sample, cfg), "truncation_exposure")
        save(subgroup_checks(units, cfg), "subgroup_checks")
        save(threshold_metrics(units), "threshold_metrics")


if __name__ == "__main__":
    main()
