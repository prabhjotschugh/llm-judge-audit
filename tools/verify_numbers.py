"""Independent re-computation of the headline numbers from the RAW judge outputs.

Deliberately does NOT import analyze.py: plain pandas/numpy/sklearn only. Point estimates must equal the values in
the analysis CSVs (confidence intervals come from the bootstrap and are not re-derived here).
Run:  python tools/verify_numbers.py   -> prints PASS/FAIL per check and a final tally.
"""
import json, glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1] / "results"
DATASETS = {"dataset 1 (SWE-agent)": REPO / "swe_agent", "dataset 2 (OpenHands)": REPO / "openhands"}
TOL, passed, failed = 1e-9, [0], []


def check(name, got, want, tol=TOL):
    ok = (np.isnan(got) and np.isnan(want)) or abs(float(got) - float(want)) <= tol
    passed[0] += ok
    if not ok:
        failed.append((name, got, want))


def load(root, sample_root=None):
    sample = pd.read_parquet((sample_root or root) / "sample.parquet")
    recs = []
    for f in sorted(glob.glob(str(root / "judgments" / "*.jsonl"))):
        if f.endswith(".errors.jsonl"): continue
        recs += [json.loads(l) for l in open(f) if l.strip()]
    return sample, pd.DataFrame(recs)


def units(res, sample, variant="base", interv="none"):
    r = res[(res.prompt_variant == variant) & (res.intervention == interv) & res.parse_ok]
    r = r.assign(vote=(r.verdict == "RESOLVED").astype(float))
    u = r.groupby(["judge", "row_id"]).vote.mean().rename("p").reset_index()
    u = u.merge(sample[["row_id", "target", "weight", "stratum"]], on="row_id")
    u["pc"] = np.where(u.target.astype(bool), u.p, 1 - u.p)
    pp = np.clip(u.p, 0, 1)
    with np.errstate(all="ignore"):
        u["H"] = np.nan_to_num(-(pp * np.log2(pp) + (1 - pp) * np.log2(1 - pp)))
    u["tie"] = np.isclose(u.pc, 0.5); u["wrong"] = (u.pc < 0.5) & ~u.tie
    return u


for label, root in DATASETS.items():
    sample, res = load(root)
    ana = root / "analysis"
    rq1 = pd.read_csv(ana / "rq1_per_judge.csv").set_index("judge")
    dep = pd.read_csv(ana / "deployment_accuracy.csv").set_index("judge")
    sca = pd.read_csv(ana / "scaling_vs_cue_baseline.csv").set_index("judge")
    main = [j for j in rq1.index]
    u_all = units(res, sample)
    for j in main:
        u = u_all[u_all.judge == j]; t = u.target.astype(bool)
        check(f"{label} | {j} | single-call accuracy", u.pc.mean(), rq1.loc[j, "single_call_acc"])
        check(f"{label} | {j} | natural-mix accuracy", np.average(u.pc, weights=u.weight), dep.loc[j, "acc_natural"])
        check(f"{label} | {j} | sensitivity", u.pc[t].mean(), dep.loc[j, "sensitivity"])
        check(f"{label} | {j} | specificity", u.pc[~t].mean(), dep.loc[j, "specificity"])
        check(f"{label} | {j} | says RESOLVED", u.p.mean(), dep.loc[j, "says_RESOLVED"])
        nat = np.average(u.target.astype(float), weights=u.weight)
        check(f"{label} | {j} | trivial baseline", 1 - nat, dep.loc[j, "constant_baseline"])
        w = u[u.wrong]
        check(f"{label} | {j} | errors that are perfectly self-consistent", (w.H == 0).mean(), rq1.loc[j, "consistent_error_share"])
        e = 1 - u.pc
        check(f"{label} | {j} | persistent error share", e[u.wrong | u.tie].sum() / e.sum(), rq1.loc[j, "persistent_error_share"])
        uu = u[~u.tie]
        check(f"{label} | {j} | AUROC of entropy for errors", roc_auc_score(uu.wrong.astype(int), uu.H), rq1.loc[j, "auroc_entropy"])
        check(f"{label} | {j} | validity AUROC (natural weights)", roc_auc_score(u.target.astype(int), u.p, sample_weight=u.weight), sca.loc[j, "auroc_natural"])
        mis = u.stratum.str.endswith("misleading")
        check(f"{label} | {j} | accuracy gap typical-misleading", u.pc[~mis].mean() - u.pc[mis].mean(), rq1.loc[j, "acc_gap"])
    # ---- diagnostics (consistency of correct verdicts, truncation exposure, subgroup checks, threshold metrics)
    cc = pd.read_csv(ana / "consistency_correct_vs_wrong.csv").set_index("judge")
    sub = pd.read_csv(ana / "subgroup_checks.csv")
    thr = pd.read_csv(ana / "threshold_metrics.csv").set_index("judge")
    cap = 6000
    for j in cc.index:
        u = u_all[(u_all.judge == j) & ~u_all.tie]
        check(f"{label} | {j} | correct verdicts with zero entropy", (u[~u.wrong].H == 0).mean(), cc.loc[j, "correct_with_zero_entropy"])
        check(f"{label} | {j} | wrong verdicts with zero entropy", (u[u.wrong].H == 0).mean(), cc.loc[j, "wrong_with_zero_entropy"])
        check(f"{label} | {j} | n correct", (~u.wrong).sum(), cc.loc[j, "n_correct"])
        uj = u_all[u_all.judge == j].merge(sample[["row_id", "patch_len_chars", "formatted_chars"]], on="row_id"); tj = uj.target.astype(bool)
        for g, m in (("patch truncated", uj.patch_len_chars > cap), ("patch complete", uj.patch_len_chars <= cap)):
            r = sub[(sub.judge == j) & (sub.group == g)]
            if len(r) and (~tj[m]).any():
                check(f"{label} | {j} | {g} | specificity", uj.pc[m & ~tj].mean(), r.specificity.iloc[0])
                check(f"{label} | {j} | {g} | trajectories", m.sum(), r.trajectories.iloc[0])
        q25, q75 = sample.formatted_chars.quantile([0.25, 0.75])
        for g, m in (("shortest quartile", uj.formatted_chars <= q25), ("longest quartile", uj.formatted_chars >= q75)):
            r = sub[(sub.judge == j) & (sub.group == g)].iloc[0]
            check(f"{label} | {j} | {g} | validity AUROC", roc_auc_score(tj[m].astype(int), uj.p[m]), r.validity_auroc)
        # threshold metrics: MCC at the default threshold, precision at recall 0.5 (natural weights)
        p_, y_, w_ = uj.p.to_numpy(), tj.astype(int).to_numpy(), uj.weight.to_numpy()
        pred = (p_ > 0.5).astype(int)
        tp, tn = w_[(pred == 1) & (y_ == 1)].sum(), w_[(pred == 0) & (y_ == 0)].sum()
        fp, fn = w_[(pred == 1) & (y_ == 0)].sum(), w_[(pred == 0) & (y_ == 1)].sum()
        check(f"{label} | {j} | MCC at default threshold", (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), thr.loc[j, "mcc_default_threshold"])
        for t_ in sorted(set(p_), reverse=True):
            sel = p_ >= t_
            if w_[sel & (y_ == 1)].sum() / w_[y_ == 1].sum() >= 0.5:
                check(f"{label} | {j} | precision at recall 0.5", w_[sel & (y_ == 1)].sum() / w_[sel].sum(), thr.loc[j, "precision_at_recall_0.5"]); break
    te = pd.read_csv(ana / "truncation_exposure.csv").iloc[0]
    check(f"{label} | patches longer than {cap} characters", int((sample.patch_len_chars > cap).sum()), te.patches_truncated)
    for j in thr.index:   # over the trajectories for which this judge gave a parsable verdict
        uj = u_all[u_all.judge == j]
        nat_ = np.average(uj.target.astype(float), weights=uj.weight)
        check(f"{label} | {j} | trivial accuracy in threshold table", max(nat_, 1 - nat_), thr.loc[j, "trivial_accuracy"])
    # sampling weights = population share / sample share, recomputed from the all-trajectory metadata
    meta = pd.read_parquet(root / "metadata.parquet")
    elig = meta[meta.formatted_chars <= 80000]
    cut = elig.groupby("target").cue_conflict.transform(lambda s: s.quantile(0.75))
    strat = np.where(elig.target, "resolved", "unresolved") + "|" + np.where(elig.cue_conflict >= cut, "misleading", "typical")
    pop = pd.Series(strat).value_counts(normalize=True); smp = sample.stratum.value_counts(normalize=True)
    for s_, wv in (pop / smp).items():
        check(f"{label} | stratum weight {s_}", wv, sample.loc[sample.stratum == s_, "weight"].iloc[0])

# ---- interventions / ablations on dataset 1 and controls on dataset 2 --------------------------------------------
s1, r1 = load(REPO / "swe_agent"); base1 = units(r1, s1)
cue = pd.read_csv(REPO / "swe_agent/analysis/cue_effects.csv")
for _, row in cue.iterrows():
    iv = units(r1[r1.judge == row.judge], s1, interv=row.intervention); b = base1[base1.judge == row.judge]
    m = b.merge(iv[["row_id", "pc"]], on="row_id", suffixes=("", "_iv"))
    check(f"dataset 1 | intervention {row.intervention} | {row.judge} | change in accuracy", (m.pc_iv - m.pc).mean(), row.delta_acc)
    check(f"dataset 1 | intervention {row.intervention} | {row.judge} | trajectories", len(m), row.n)
rf = pd.read_csv(REPO / "swe_agent/analysis/ablation_reason_first.csv")
for _, row in rf.iterrows():
    v = units(r1[r1.judge == row.judge], s1, variant="cot_first")
    check(f"dataset 1 | reason-first | {row.judge} | accuracy", v.pc.mean(), row.acc_variant)
tm = pd.read_csv(REPO / "swe_agent/analysis/ablation_temperature.csv")
name = {("gemma-3-27b-local", 0.3): "abl-gemma-3-27b-t0.3", ("gemma-3-27b-local", 1.5): "abl-gemma-3-27b-t1.5",
        ("qwen3-14b-think-local", 0.3): "abl-qwen3-14b-think-t0.3", ("qwen3-14b-think-local", 1.5): "abl-qwen3-14b-think-t1.5"}
for _, row in tm.iterrows():
    if row.temperature == 1.0: continue
    j = name[(row.model, row.temperature)]; v = units(r1[r1.judge == j], s1)
    check(f"dataset 1 | temperature {row.temperature} | {row.model} | accuracy", v.pc.mean(), row.acc)
lp = pd.read_csv(REPO / "swe_agent/analysis/ablation_logprob_confidence.csv")
lpname = {"gemma-3-27b-local": "abl-gemma-3-27b-logprob", "gemma-3-12b-local": "abl-gemma-3-12b-logprob", "qwen3-14b-local": "abl-qwen3-14b-logprob"}
for _, row in lp.iterrows():
    r = r1[(r1.judge == lpname[row.judge]) & r1.lp_p_resolved.notna()].sort_values("repeat_index").groupby("row_id").first().reset_index().merge(s1[["row_id", "target"]], on="row_id")
    wrong = ((r.lp_p_resolved > 0.5) != r.target.astype(bool)).astype(int); unc = 1 - np.maximum(r.lp_p_resolved, 1 - r.lp_p_resolved)
    check(f"dataset 1 | log-probability confidence | {row.judge} | AUROC for errors", roc_auc_score(wrong, unc), row.auroc_logprob_uncertainty)
    check(f"dataset 1 | log-probability confidence | {row.judge} | trajectories with a log-probability", len(r), row.n_with_logprob)
s2, r2 = load(REPO / "openhands"); base2 = units(r2, s2)
mc = pd.read_csv(REPO / "openhands/analysis/ds2_matched_controls.csv")
s3, r3 = load(REPO / "openhands_cap1000", REPO / "openhands")
for _, row in mc.iterrows():
    j, c = row.judge, row.condition
    if c.startswith("longer truncation"): u = units(r3[r3.judge == j], s3)
    elif c.startswith("base prompt, all"): u = base2[base2.judge == j]
    elif c.startswith("base prompt, the trajectories that also fit"): u = base2[(base2.judge == j) & base2.row_id.isin(set(r3.row_id))]
    elif c.startswith("base prompt, the 300"): u = base2[(base2.judge == j) & base2.row_id.isin(set(s2.sort_values("row_id").groupby("stratum").head(75).row_id))]
    elif c.startswith("issue and patch only"): u = units(r2[r2.judge == j], s2, interv="patch_only")
    elif c.startswith("process only"): u = units(r2[r2.judge == j], s2, interv="no_patch")
    else: u = units(r2[r2.judge == j], s2, variant="cot_first")
    t = u.target.astype(bool)
    check(f"dataset 2 control '{c[:40]}' | {j} | accuracy", u.pc.mean(), row.accuracy)
    check(f"dataset 2 control '{c[:40]}' | {j} | specificity", u.pc[~t].mean(), row.specificity)
    check(f"dataset 2 control '{c[:40]}' | {j} | trajectories", len(u), row.n)

# ---- gold-patch mechanism (dataset 1): file overlap re-derived with a fresh regex ---------------------------------
files = lambda p: set(re.findall(r"^diff --git a/(\S+) b/", p or "", flags=re.M))
g = s1[s1.gold_patch.fillna("") != ""].copy()
g["fr"] = [len(files(a) & files(b)) / len(files(b)) if files(b) else np.nan for a, b in zip(g.generated_patch, g.gold_patch)]
g["fm"] = np.select([g.fr >= 0.999, g.fr > 0], ["touches ALL gold files", "touches SOME"], "touches NONE")
mech = pd.read_csv(REPO / "swe_agent/analysis/mechanism_acceptance_by_gold_match.csv")
mm = base1.merge(g[["row_id", "fm"]], on="row_id")
for _, row in mech.iterrows():
    sel = mm[(mm.judge == row.judge) & (mm.fm == row.file_match) & (mm.target.astype(bool) == (row.outcome == "truly resolved"))]
    check(f"dataset 1 | gold-file overlap | {row.judge} | {row.outcome} | {row.file_match} | acceptance", sel.p.mean(), row.accepts_RESOLVED)
    check(f"dataset 1 | gold-file overlap | {row.judge} | {row.outcome} | {row.file_match} | count", len(sel), row.n)

msg = f"VERIFICATION: {passed[0]} checks passed, {len(failed)} failed"
print("\n" + msg)
for f in failed[:25]: print("  FAIL:", f)
sys.exit(1 if failed else 0)
