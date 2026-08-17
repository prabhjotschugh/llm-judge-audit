"""
7_final_comprehensive_analysis.py

ONE script, ALL remaining analyses (items 1-7) plus all figures.
Uses ONLY real data already on disk. No synthetic data. No new API calls.

Requirements
------------
pip install pandas numpy scipy statsmodels matplotlib pyarrow
"""

import glob, json, os, itertools
import numpy as np
import pandas as pd
from scipy import stats
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

RESULTS_DIR = "results"
DATA_DIR = "data"
FULL_META_PATH = f"{DATA_DIR}/full_metadata_with_ambiguity.parquet"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ===== STATISTICAL UTILITIES =====

def accuracy_metric(gt, pred):
    return (gt == pred).mean() if len(gt) > 0 else 0

def sensitivity_metric(gt, pred):
    tp = ((pred == True) & (gt == True)).sum()
    fn = ((pred == False) & (gt == True)).sum()
    return tp / (tp + fn) if (tp + fn) > 0 else 0

def specificity_metric(gt, pred):
    tn = ((pred == False) & (gt == False)).sum()
    fp = ((pred == True) & (gt == False)).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0

def balanced_accuracy_metric(gt, pred):
    sens = sensitivity_metric(gt, pred)
    spec = specificity_metric(gt, pred)
    return (sens + spec) / 2

def bootstrap_ci(gt, pred, metric_fn, n_resamples=1000, ci=0.95):
    if len(gt) == 0: return (0, 0)
    scores = []
    indices = np.arange(len(gt))
    for _ in range(n_resamples):
        boot_idx = np.random.choice(indices, size=len(gt), replace=True)
        scores.append(metric_fn(gt[boot_idx], pred[boot_idx]))
    alpha = (1 - ci) / 2
    return np.percentile(scores, [alpha * 100, (1 - alpha) * 100])

def cohens_kappa(table):
    n = np.sum(table)
    if n == 0: return 0
    po = (table[0, 0] + table[1, 1]) / n
    pe = ((table[0, 0] + table[0, 1]) * (table[0, 0] + table[1, 0]) +
          (table[1, 0] + table[1, 1]) * (table[0, 1] + table[1, 1])) / (n**2 if n > 0 else 1)
    if pe == 1: return 1.0
    return (po - pe) / (1 - pe)

def gwets_ac1(table):
    n = np.sum(table)
    if n == 0: return 0
    po = (table[0, 0] + table[1, 1]) / n
    # Probability of picking 'Resolved'
    p_res = (table[0, 0] + table[0, 1] + table[0, 0] + table[1, 0]) / (2 * n)
    pe = 2 * p_res * (1 - p_res)
    if pe == 1: return 1.0
    return (po - pe) / (1 - pe)

# ===== LOADING =====

def load_all_raw():
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_results.jsonl")))
    dfs = []
    for p in paths:
        recs = []
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: recs.append(json.loads(line))
                    except: pass
        if recs:
            dfs.append(pd.DataFrame(recs))
    if not dfs:
        print("No results found in", RESULTS_DIR)
        return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(raw)} raw calls from {len(paths)} files.")
    return raw

def build_majority_table(raw):
    if raw.empty: return pd.DataFrame()
    valid = raw[raw["verdict"].notna()].copy()
    recs = []
    for (rid, jn), g in valid.groupby(["row_id", "judge_name"]):
        vc = g["verdict"].value_counts()
        first = g.iloc[0]
        n_res = (g["verdict"] == "RESOLVED").sum()
        n_not = (g["verdict"] == "NOT_RESOLVED").sum()
        
        maj_verdict = "TIE"
        if n_res > n_not: maj_verdict = "RESOLVED"
        elif n_not > n_res: maj_verdict = "NOT_RESOLVED"

        recs.append({
            "row_id": rid, "judge_name": jn,
            "majority_verdict": maj_verdict,
            "n_repeats": len(g), "n_resolved": n_res,
            "p_resolved": n_res / len(g) if len(g) > 0 else 0,
            "majority_agreement_rate": vc.max() / len(g) if len(g) > 0 else 0,
            "target": first["target"],
            "ambiguous_band": first["ambiguous_band"],
            "instance_id": first["instance_id"],
            "model_name": first["model_name"],
            "ambiguity_score_v1": first.get("ambiguity_score_v1", np.nan),
            "first_call_verdict": g.sort_values("repeat_index").iloc[0]["verdict"],
            "confidence_mean": g["confidence"].dropna().mean() if g["confidence"].notna().any() else np.nan,
        })
    return pd.DataFrame(recs)


def item1_accuracy(maj):
    print("\n" + "="*80)
    print("ITEM 1: PER-JUDGE ACCURACY AGAINST GROUND TRUTH")
    print("="*80)

    judges = sorted(maj["judge_name"].unique())
    rows = []
    for jn in judges:
        jdf = maj[maj["judge_name"] == jn].dropna(subset=["majority_verdict", "first_call_verdict"])
        gt = jdf["target"].values

        for method in ["majority_vote_10", "single_call"]:
            if method == "majority_vote_10":
                pred = (jdf["majority_verdict"] == "RESOLVED").values
                label = "majority_vote_10"
            else:
                pred = (jdf["first_call_verdict"] == "RESOLVED").values
                label = "single_call"

            acc = accuracy_metric(gt, pred)
            acc_ci = bootstrap_ci(gt, pred, accuracy_metric)
            bal_acc = balanced_accuracy_metric(gt, pred)
            sens = sensitivity_metric(gt, pred)
            spec = specificity_metric(gt, pred)
            
            rows.append({
                "judge": jn, "method": label,
                "accuracy": acc, "accuracy_ci_low": acc_ci[0], "accuracy_ci_high": acc_ci[1],
                "balanced_accuracy": bal_acc,
                "sensitivity": sens, "specificity": spec,
                "predicted_resolved_rate": pred.mean()
            })

        for band_val, band_name in [(True, "atypical"), (False, "clear")]:
            bdf = jdf[jdf["ambiguous_band"] == band_val]
            if len(bdf) == 0: continue
            gt_b = bdf["target"].values
            pred_b = (bdf["majority_verdict"] == "RESOLVED").values
            acc_b = accuracy_metric(gt_b, pred_b)
            rows.append({
                "judge": jn, "method": f"majority_{band_name}",
                "accuracy": acc_b,
            })

    acc_df = pd.DataFrame(rows)
    print(acc_df.to_string())
    acc_df.to_csv(f"{DATA_DIR}/item1_accuracy.csv", index=False)
    return acc_df


def item3_mitigation(maj, acc_df):
    print("\n" + "="*80)
    print("ITEM 3: MITIGATION PROTOCOLS")
    print("="*80)

    judges = sorted(maj["judge_name"].unique())
    row_ids = sorted(maj["row_id"].unique())
    gt_lookup = maj.drop_duplicates("row_id").set_index("row_id")["target"]
    verdict_pivot = maj.pivot_table(index="row_id", columns="judge_name", values="majority_verdict", aggfunc="first")

    results = []
    panel_preds = {}
    panel_entropy = {}

    for rid in row_ids:
        # Get all non-NaN verdicts for this row
        verdicts = []
        for jn in judges:
            if rid in verdict_pivot.index and pd.notna(verdict_pivot.loc[rid, jn]):
                v = verdict_pivot.loc[rid, jn]
                verdicts.append(1 if v == "RESOLVED" else 0)
        
        if verdicts:
            p = sum(verdicts) / len(verdicts)
            panel_preds[rid] = p > 0.5
            panel_entropy[rid] = -(p * np.log2(p + 1e-9) + (1 - p) * np.log2(1 - p + 1e-9)) if 0 < p < 1 else 0.0

    panel_series = pd.Series(panel_preds)
    acc_panel = (panel_series == gt_lookup.loc[panel_series.index]).mean()
    results.append({"protocol": "6_judge_panel_majority", "accuracy": acc_panel, "coverage": 1.0})

    entropy_series = pd.Series(panel_entropy)
    thresholds = np.linspace(0, 1.0, 21)
    escalation_rows = []
    
    # Best judge baseline
    maj10_df = acc_df[acc_df["method"] == "majority_vote_10"]
    if not maj10_df.empty:
        best_judge = maj10_df.sort_values("accuracy", ascending=False).iloc[0]["judge"]
        best_judge_preds = verdict_pivot[best_judge].map({"RESOLVED": True, "NOT_RESOLVED": False})
    else:
        best_judge = None
        best_judge_preds = pd.Series()

    for thresh in thresholds:
        accepted_mask = entropy_series <= thresh
        accepted_rids = entropy_series[accepted_mask].index
        coverage = len(accepted_rids) / len(entropy_series)
        
        acc_accepted = (panel_series.loc[accepted_rids] == gt_lookup.loc[accepted_rids]).mean() if len(accepted_rids) > 0 else np.nan
        
        # Random deferral baseline
        np.random.seed(42)
        random_rids = entropy_series.sample(n=len(accepted_rids), random_state=42).index
        acc_random = (panel_series.loc[random_rids] == gt_lookup.loc[random_rids]).mean() if len(random_rids) > 0 else np.nan

        escalation_rows.append({
            "entropy_threshold": thresh, "coverage": coverage,
            "accuracy_accepted": acc_accepted, 
            "accuracy_random_deferral_baseline": acc_random,
            "accuracy_best_judge_baseline": (best_judge_preds.loc[accepted_rids] == gt_lookup.loc[accepted_rids]).mean() if len(accepted_rids) > 0 and not best_judge_preds.empty else np.nan
        })

    esc_df = pd.DataFrame(escalation_rows)
    print(esc_df.to_string())
    pd.DataFrame(results).to_csv(f"{DATA_DIR}/item3_mitigation.csv", index=False)
    esc_df.to_csv(f"{DATA_DIR}/appendix_escalation_curve_details.csv", index=False)
    return pd.DataFrame(results), esc_df

def item4_global_entropy_test(maj):
    print("\n" + "="*80)
    print("ITEM 4: GLOBAL CROSS-JUDGE ENTROPY TEST")
    print("="*80)

    row_ids = sorted(maj["row_id"].unique())
    records = []
    for rid in row_ids:
        rdf = maj[maj["row_id"] == rid]
        verdicts = rdf["majority_verdict"].values
        p = (verdicts == "RESOLVED").mean()
        ent = -(p * np.log2(p + 1e-9) + (1 - p) * np.log2(1 - p + 1e-9)) if 0 < p < 1 else 0.0
        records.append({"row_id": rid, "cross_judge_entropy": ent, "ambiguous_band": rdf.iloc[0]["ambiguous_band"]})
    
    cje_df = pd.DataFrame(records)
    atyp = cje_df[cje_df["ambiguous_band"] == True]["cross_judge_entropy"]
    clr = cje_df[cje_df["ambiguous_band"] == False]["cross_judge_entropy"]
    if len(atyp) > 1 and len(clr) > 1:
        u, p_val = stats.mannwhitneyu(atyp, clr, alternative="two-sided")
        print(f"Entropy: atypical mean={atyp.mean():.4f}, clear mean={clr.mean():.4f}, p={p_val:.4g}")
    else:
        print("Insufficient data for Mann-Whitney U test.")
    return cje_df


def item5_kappa_ac1(maj):
    print("\n" + "="*80)
    print("ITEM 5: CROSS-JUDGE AGREEMENT")
    print("="*80)

    judges = sorted(maj["judge_name"].unique())
    pivot = maj.pivot_table(index="row_id", columns="judge_name", values="majority_verdict", aggfunc="first")
    amb_lookup = maj.drop_duplicates("row_id").set_index("row_id")["ambiguous_band"]

    rows = []
    for i, ja in enumerate(judges):
        for jb in judges[i+1:]:
            pair = pivot[[ja, jb]].dropna()
            pair_amb = amb_lookup.loc[pair.index]
            for subset, mask in [("ALL", pd.Series(True, index=pair.index)), ("ATYPICAL", pair_amb == True), ("CLEAR", pair_amb == False)]:
                sub = pair[mask]
                if len(sub) < 5: continue
                a_res = (sub[ja] == "RESOLVED")
                b_res = (sub[jb] == "RESOLVED")
                table = np.array([
                    [(a_res & b_res).sum(), (a_res & ~b_res).sum()],
                    [(~a_res & b_res).sum(), (~a_res & ~b_res).sum()]
                ])
                rows.append({
                    "judge_a": ja, "judge_b": jb, "subset": subset,
                    "raw_agreement": (a_res == b_res).mean(),
                    "kappa": cohens_kappa(table), "ac1": gwets_ac1(table)
                })

    kappa_df = pd.DataFrame(rows)
    print(kappa_df.to_string())
    kappa_df.to_csv(f"{DATA_DIR}/appendix_full_kappa_ac1.csv", index=False)
    return kappa_df

def item6_proxy_ablation(maj):
    print("\n" + "="*80)
    print("ITEM 6: PROXY ABLATION")
    print("="*80)
    if not os.path.exists(FULL_META_PATH):
        print("Metadata file not found, skipping ablation.")
        return
    full_meta = pd.read_parquet(FULL_META_PATH)
    df = full_meta.copy()
    # Recompute a score without exit status
    df["log_patch_len"] = np.log1p(df["patch_len_chars"])
    df["score"] = df["log_patch_len"] + df["n_steps"]
    df["ablated_band"] = df.groupby("target")["score"].transform(lambda x: x >= x.quantile(0.75))
    
    # Map back
    orig_map = df["ablated_band"].to_dict()
    def get_orig_idx(rid):
        try: return int(rid.split("::")[-1])
        except: return -1
    
    maj_copy = maj.copy()
    maj_copy["orig_index"] = maj_copy["row_id"].apply(get_orig_idx)
    maj_copy["ablated_band"] = maj_copy["orig_index"].map(orig_map)
    
    # Entropy test on ablated
    row_ids = sorted(maj_copy["row_id"].unique())
    records = []
    for rid in row_ids:
        rdf = maj_copy[maj_copy["row_id"] == rid]
        p = (rdf["majority_verdict"] == "RESOLVED").mean()
        ent = -(p * np.log2(p + 1e-9) + (1 - p) * np.log2(1 - p + 1e-9)) if 0 < p < 1 else 0.0
        records.append({"cross_judge_entropy": ent, "ablated_band": rdf.iloc[0]["ablated_band"]})
    
    abl_df = pd.DataFrame(records).dropna()
    if not abl_df.empty:
        atyp = abl_df[abl_df["ablated_band"] == True]["cross_judge_entropy"]
        clr = abl_df[abl_df["ablated_band"] == False]["cross_judge_entropy"]
        if len(atyp) > 5 and len(clr) > 5:
            u, p = stats.mannwhitneyu(atyp, clr, alternative="two-sided")
            print(f"Ablated Proxy (no exit): atypical mean={atyp.mean():.4f}, clear mean={clr.mean():.4f}, p={p:.4g}")


def item7_context_audit(raw):
    print("\n" + "="*80)
    print("ITEM 7: CONTEXT AUDIT")
    print("="*80)
    summary = raw.groupby(["model_name", "target"])["verdict"].value_counts().unstack().fillna(0)
    print(summary.to_string())



def make_figures(maj, kappa_df, esc_df, cje_df):
    judges = sorted(maj["judge_name"].unique())
    short_names = {j: j.split('-')[0] for j in judges}

    # Fig 1: Heatmap
    pivot = maj.pivot_table(index="row_id", columns="judge_name", values="majority_verdict", aggfunc="first")
    n = len(judges)
    agr = np.zeros((n, n))
    for i, ja in enumerate(judges):
        for j, jb in enumerate(judges):
            if i == j: agr[i,j] = maj[maj["judge_name"] == ja]["majority_agreement_rate"].mean()
            else: 
                pair = pivot[[ja, jb]].dropna()
                agr[i,j] = (pair[ja] == pair[jb]).mean()

    plt.figure(figsize=(8, 6))
    plt.imshow(agr, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    plt.xticks(range(n), [short_names[j] for j in judges], rotation=45)
    plt.yticks(range(n), [short_names[j] for j in judges])
    for i, j in itertools.product(range(n), range(n)):
        plt.text(j, i, f"{agr[i,j]:.2f}", ha="center", va="center")
    plt.colorbar(label="Agreement / Consistency")
    plt.title("Cross-judge Agreement (diagonal = self-consistency)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig1_agreement_heatmap.png")
    plt.close()

    # Fig 2: Band Accuracy
    acc_path = f"{DATA_DIR}/item1_accuracy.csv"
    if os.path.exists(acc_path):
        acc_df = pd.read_csv(acc_path)
        acc_bands = acc_df[acc_df['method'].str.startswith('majority_')].copy()
        acc_bands['band'] = acc_bands['method'].str.replace('majority_', '')
        p = acc_bands.pivot_table(index='judge', columns='band', values='accuracy')
        if not p.empty:
            p.plot(kind='bar', figsize=(10, 5), color=['#d62728', '#2ca02c'], alpha=0.8)
            plt.title("Accuracy by Trajectory Type")
            plt.ylabel("Accuracy")
            plt.ylim(0, 1.0)
            plt.tight_layout()
            plt.savefig(f"{FIGURES_DIR}/fig2_accuracy_by_band.png")
            plt.close()

    # Fig 3: Escalation
    if not esc_df.empty:
        plt.figure(figsize=(8, 5))
        plt.plot(esc_df["coverage"], esc_df["accuracy_accepted"], "o-", label="Panel Accuracy")
        plt.plot(esc_df["coverage"], esc_df["accuracy_random_deferral_baseline"], "x--", label="Random Deferral")
        plt.xlabel("Coverage")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.title("Escalation Accuracy vs Coverage")
        plt.tight_layout()
        plt.savefig(f"{FIGURES_DIR}/fig3_escalation_curve.png")
        plt.close()

    # Fig 4: Entropy
    if not cje_df.empty:
        plt.figure(figsize=(6, 4))
        data = [cje_df[cje_df["ambiguous_band"] == False]["cross_judge_entropy"],
                cje_df[cje_df["ambiguous_band"] == True]["cross_judge_entropy"]]
        # In newer matplotlib (3.9+), 'labels' is renamed to 'tick_labels'
        try:
            plt.boxplot(data, tick_labels=["Clear", "Atypical"])
        except TypeError:
            plt.boxplot(data, labels=["Clear", "Atypical"])
        plt.ylabel("Verdict Entropy")
        plt.title("Cross-judge Disagreement")
        plt.tight_layout()
        plt.savefig(f"{FIGURES_DIR}/fig4_entropy_boxplot.png")
        plt.close()



def main():
    raw = load_all_raw()
    if raw.empty: return
    maj = build_majority_table(raw)
    
    acc_df = item1_accuracy(maj)
    mit_df, esc_df = item3_mitigation(maj, acc_df)
    cje_df = item4_global_entropy_test(maj)
    kappa_df = item5_kappa_ac1(maj)
    item6_proxy_ablation(maj)
    item7_context_audit(raw)
    
    make_figures(maj, kappa_df, esc_df, cje_df)
    print("\nALL DONE. Results in data/ and figures/.")

if __name__ == "__main__":
    main()
