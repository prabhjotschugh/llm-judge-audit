"""The numbers in the paper, recomputed from the raw judgments (no code shared with src/, except patch rendering).

    python tools/paper_numbers.py > tools/paper_numbers.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
SMALL = ["gemma-3-12b-local", "gemma-3-27b-local", "qwen3-14b-local", "qwen3-14b-think-local"]
API1 = ["gemma-4-26b-a4b-hf", "llama-3.3-70b-hf", "llama-4-scout-hf", "qwen3-235b-a22b-hf", "gpt-oss-120b-hf"]
DS = "deepseek-v4.1-flash-hf"
LATE = [j for j in API1 if j != "gpt-oss-120b-hf"]  # one sample each on Dataset 2
SETS = {"D1": ("swe_agent", {j: "swe_agent" for j in SMALL + API1 + [DS]}),
        "D2": ("openhands", {**{j: "openhands" for j in SMALL}, **{j: "openhands_fixed" for j in API1 + [DS]}})}
SHARED = SMALL + ["gpt-oss-120b-hf", DS]


def raw(folder, judge):
    rows = []
    for line in open(R / folder / "judgments" / f"{judge}.jsonl"):
        rows.append(json.loads(line))
    return pd.DataFrame(rows)


def cond(d, intervention="none", variant="base"):
    return d[(d.prompt_variant == variant) & (d.intervention == intervention)]


def agg(d):
    d = d[d.parse_ok]
    return d.assign(v=d.verdict.eq("RESOLVED").astype(float)).groupby("row_id").agg(
        p=("v", "mean"), c=("confidence", "mean"), k=("v", "size"))


def auc(score, label):
    score, label = pd.Series(score, dtype=float), pd.Series(label, dtype=bool)
    keep = score.notna()
    score, label = score[keep], label[keep]
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (score.rank()[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def wauc(score, y, w):
    """Weighted AUROC by explicit pair comparison."""
    s, y, w = map(np.asarray, (score, y, w))
    y = y.astype(bool)
    diff = s[y][:, None] - s[~y][None, :]
    ww = w[y][:, None] * w[~y][None, :]
    return float((ww * ((diff > 0) + 0.5 * (diff == 0))).sum() / ww.sum())


def vote(p):
    return pd.Series(np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, np.nan)), index=p.index)


def boot(strata, fn, n=1000, seed=0):
    """Stratified bootstrap over trajectory ids; fn takes an index array of row positions."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = [fn(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])) for _ in range(n)]
    return np.nanquantile(out, [0.025, 0.975])


def main():
    np.set_printoptions(suppress=True)
    for tag, (folder, judges) in SETS.items():
        S = pd.read_parquet(R / folder / "sample.parquet").set_index("row_id")
        y, w = S.target.astype(bool), S.weight
        print(f"\n######## {tag}: n={len(S)} strata={S.stratum.value_counts().to_dict()} "
              f"natural resolve rate={np.average(y, weights=w):.4f} unique tasks={S.instance_id.nunique()}")
        V = {}
        for j, f in judges.items():
            d = cond(raw(f, j))
            dup = d.duplicated(["row_id", "repeat_index"]).sum()
            V[j] = agg(d).reindex(S.index)
            print(f"{j}: judgments={len(d)} duplicates={dup} parse_fail={1 - d.parse_ok.mean():.4f} "
                  f"missing_traj={int(V[j].p.isna().sum())} mean_valid={V[j].k.mean():.3f}")
        M = pd.DataFrame({j: vote(V[j].p) for j in V}, index=S.index)

        print("\n-- validity: acc sens spec says_res AUROC[w] acc_natural minus_trivial[95] J_natural wrong_share")
        for j, v in V.items():
            ok = v.p.notna()
            p, t, ww = v.p[ok], y[ok], w[ok]
            pc = np.where(t, p, 1 - p)
            r = np.average(t, weights=ww)
            nat = np.average(pc, weights=ww)
            J = np.average(p[t], weights=ww[t]) - np.average(p[~t], weights=ww[~t])
            st = S.stratum[ok].to_numpy()
            a, tt, wv = pc.copy(), t.to_numpy(), ww.to_numpy()
            lo, hi = boot(st, lambda i: np.average(a[i], weights=wv[i]) - max(np.average(tt[i], weights=wv[i]),
                                                                                1 - np.average(tt[i], weights=wv[i])))
            nt = p != 0.5
            wrong = (p[nt] > 0.5) != t[nt]
            print(f"{j}: {pc.mean():.3f} {pc[tt].mean():.3f} {pc[~tt].mean():.3f} {p.mean():.3f} "
                  f"{wauc(p, t, ww):.3f} {nat:.3f} {nat - max(r, 1 - r):+.3f}[{lo:+.3f},{hi:+.3f}] {J:.3f} {wrong.mean():.3f}")

        print("\n-- error-detection AUROC [95%]: entropy lowconf peer strong verdictRESOLVED | zero-entropy share wrong/correct")
        for j, v in V.items():
            d = v.join(y)
            d = d[d.p.notna() & (d.p != 0.5)]
            wrong = (d.p > 0.5) != d.target
            h = -(d.p * np.log2(d.p.where(d.p > 0, 1)) + (1 - d.p) * np.log2((1 - d.p).where(d.p < 1, 1)))
            others = M.loc[d.index].drop(columns=j)
            peer = others.ne(M.loc[d.index, j], axis=0).where(others.notna()).mean(axis=1)
            sig = {"ent": h, "conf": -d.c, "peer": peer, "verdict": (d.p > 0.5).astype(float)}
            if j != DS:
                s = V[DS].p.reindex(d.index)
                sig["strong"] = pd.Series(np.where(d.p > 0.5, 1 - s, s), index=d.index)
            st, wr = S.stratum.loc[d.index].to_numpy(), wrong.to_numpy()
            parts = []
            for k, s in sig.items():
                a = s.to_numpy(dtype=float)
                lo, hi = boot(st, lambda i: auc(a[i], wr[i]))
                parts.append(f"{k}={auc(a, wr):.3f}[{lo:.3f},{hi:.3f}]")
            zw, zc = (h[wrong] == 0).mean(), (h[~wrong] == 0).mean()
            print(f"{j}: " + " ".join(parts) + f" | zeroent wrong={zw:.3f} correct={zc:.3f}"
                  f" | conf wrong={d.c[wrong].mean():.2f} correct={d.c[~wrong].mean():.2f}"
                  f" | wrong_that_are_false_accepts={((d.p[wrong] > 0.5)).mean():.3f}")

        print("\n-- WITHIN verdict=RESOLVED only: AUROC entropy lowconf peer strong (and n)")
        for j, v in V.items():
            d = v.join(y)
            d = d[d.p > 0.5]
            wrong = ~d.target
            others = M.loc[d.index].drop(columns=j)
            peer = others.ne(1.0).where(others.notna()).mean(axis=1)
            h = -(d.p * np.log2(d.p) + (1 - d.p) * np.log2((1 - d.p).where(d.p < 1, 1)))
            line = f"{j}: n={len(d)} ent={auc(h, wrong):.3f} conf={auc(-d.c, wrong):.3f} peer={auc(peer, wrong):.3f}"
            if j != DS:
                line += f" strong={auc(1 - V[DS].p.reindex(d.index), wrong):.3f}"
            print(line)

        print("\n-- peer disagreement using ONLY the six judges present on both datasets")
        for j in SHARED:
            d = V[j].join(y)
            d = d[d.p.notna() & (d.p != 0.5)]
            wrong = (d.p > 0.5) != d.target
            others = M.loc[d.index, SHARED].drop(columns=j)
            peer = others.ne(M.loc[d.index, j], axis=0).where(others.notna()).mean(axis=1)
            print(f"{j}: {auc(peer, wrong):.3f}")

        # panel
        full = M.dropna()
        unan = (full.nunique(axis=1) == 1)
        maj = full.mean(axis=1)
        print(f"\n-- panel: n_complete={len(full)} unanimous_share={unan.mean():.3f} "
              f"accuracy_when_unanimous={((full[unan].iloc[:, 0] == 1) == y[full.index][unan]).mean():.3f} "
              f"all_say_resolved_unresolved={(full[~y[full.index]].min(axis=1) == 1).mean():.3f}")

        six = M[SHARED].dropna()
        t6, u6 = y[six.index], six.nunique(axis=1) == 1
        print(f"-- six shared judges: n={len(six)} unanimous={u6.mean():.3f} "
              f"acc_when_unanimous={((six[u6].iloc[:, 0] == 1) == t6[u6]).mean():.3f} "
              f"all_accept_unresolved={(six[~t6].min(axis=1) == 1).mean():.3f}")

        # gold-file overlap
        names = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
        ov = {}
        for rid, r in S.iterrows():
            g = {m.group(2) for m in names.finditer(r.gold_patch or "")}
            a = {m.group(2) for m in names.finditer(r.generated_patch or "")}
            ov[rid] = np.nan if not g else ("none" if not (g & a) else ("all" if g <= a else "some"))
        ov = pd.Series(ov)
        empty = S.generated_patch.fillna("").str.strip().eq("")
        print("\n-- truly unresolved: mean share of samples saying RESOLVED by gold-file overlap (none/some/all); "
              "'nonempty' drops empty patches")
        for j, v in V.items():
            out = []
            for label, mask in (("all_patches", ~y), ("nonempty", ~y & ~empty)):
                cells = [(k, v.p[mask & (ov == k)]) for k in ("none", "some", "all")]
                out.append(label + " " + " ".join(f"{k}={c.mean():.3f}(n={c.notna().sum()})" for k, c in cells))
            print(f"{j}: " + " | ".join(out))

        # label budget, independent re-simulation (different seed, 20000 trials)
        print("\n-- label budget: share of trials whose 95% interval lies below J=0.5 (25,50,100,200,400); seed 123")
        for j, v in V.items():
            ok = v.p.notna().to_numpy()
            p, t = v.p.to_numpy()[ok], y.to_numpy()[ok]
            pr = w.to_numpy()[ok]
            pr = pr / pr.sum()
            out = []
            rng = np.random.default_rng(123)
            for n in (25, 50, 100, 200, 400):
                idx = rng.choice(ok.sum(), size=(20000, n), p=pr)
                tr = t[idx]
                vv = rng.random((20000, n)) < p[idx]
                n1, n0 = tr.sum(1), (~tr).sum(1)
                a = ((vv & tr).sum(1) + 1) / (n1 + 2)
                b = ((vv & ~tr).sum(1) + 1) / (n0 + 2)
                half = 1.959964 * np.sqrt(a * (1 - a) / (n1 + 2) + b * (1 - b) / (n0 + 2))
                out.append(float(((a - b + half) < 0.5).mean()))
            print(f"{j}: {np.round(out, 3).tolist()}")

    # truncation and patch visibility
    sys.path.insert(0, str(ROOT / "src"))
    from common import source_first
    names = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
    for folder in ("swe_agent", "openhands"):
        S = pd.read_parquet(R / folder / "sample.parquet").set_index("row_id")
        L = S.generated_patch.fillna("").str.strip().str.len()
        print(f"\n{folder}: median patch chars={L.median():.0f} patches>6000={(L > 6000).sum()} empty={(L == 0).sum()}")
    S = pd.read_parquet(R / "openhands" / "sample.parquet").set_index("row_id")
    vis = {}
    for label, fn, cap in (("original", lambda x: x, 6000), ("reordered", source_first, 30000)):
        g = {}
        for rid, r in S.iterrows():
            gold = {m.group(2) for m in names.finditer(r.gold_patch or "")}
            st = [m.start() for m in names.finditer(fn((r.generated_patch or "").strip())) if m.group(2) in gold]
            g[rid] = "no_gold_file" if not st else ("cut_off" if min(st) >= cap else "visible")
        vis[label] = pd.Series(g)
        print(label, vis[label].value_counts().to_dict())
    for j in SMALL:
        v = agg(cond(raw("openhands", j))).reindex(S.index)
        for grp in ("visible", "cut_off"):
            m = vis["original"] == grp
            t = S.target[m].astype(bool)
            print(f"{j} {grp}: n={m.sum()} AUROC={wauc(v.p[m], t, S.weight[m]):.3f} spec={(1 - v.p[m][~t]).mean():.3f}")

    # interventions on D1: swapped patch
    S = pd.read_parquet(R / "swe_agent" / "sample.parquet").set_index("row_id")
    print("\n######## D1 swapped patch: n  says_normal says_swapped  still_accepts_given_accepted(n)")
    for j in SMALL + [DS]:
        d = raw("swe_agent", j)
        b, s = agg(cond(d)), agg(cond(d, "swap_patch"))
        m = s.join(b, rsuffix="_b", lsuffix="_s", how="inner")
        said = m.p_b > 0.5
        print(f"{j}: {len(m)} {m.p_b.mean():.3f} {m.p_s.mean():.3f} {(m.p_s[said] > 0.5).mean():.3f} ({int(said.sum())})")
    print("interventions present for deepseek:", raw("swe_agent", DS).intervention.value_counts().to_dict())


if __name__ == "__main__":
    sys.exit(main())
