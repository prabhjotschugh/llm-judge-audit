"""Write every table of the paper from the data to tables/<name>.tex, and print the other numbers the text quotes.

    python tools/make_paper_assets.py > tools/paper_facts.txt     # everything
    python tools/make_paper_assets.py tab_phi tab_budget          # only these tables

Unless said otherwise, everything is at the natural outcome mix (sampling weights).
"""
import contextlib
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from paper_numbers import DS, LATE, R, ROOT, SETS, SHARED, SMALL, agg, boot, cond, raw, vote


def wauc(score, y, w):
    """Weighted AUROC from sorted scores; equals the pairwise version in paper_numbers.py."""
    s, y, w = np.asarray(score, float), np.asarray(y).astype(bool), np.asarray(w, float)
    values, at = np.unique(s, return_inverse=True)
    pos, neg = np.bincount(at, w * y, len(values)), np.bincount(at, w * ~y, len(values))
    total = pos.sum() * neg.sum()
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / total) if total else float("nan")


# Hugging Face identifiers. Long ones are split over two lines at whichever hyphen or slash balances them.
IDS = {"gemma-3-12b-local": ("google/gemma-3-12b-it", ""), "gemma-3-27b-local": ("google/gemma-3-27b-it", ""),
       "gemma-4-26b-a4b-hf": ("google/gemma-4-", "26B-A4B-it"),
       "llama-3.3-70b-hf": ("meta-llama/Llama-", "3.3-70B-Instruct"),
       "llama-4-scout-hf": ("meta-llama/Llama-4-", "Scout-17B-16E-Instruct"),
       "qwen3-14b-local": ("Qwen/Qwen3-14B", "(thinking off)"), "qwen3-14b-think-local": ("Qwen/Qwen3-14B", "(thinking on)"),
       "qwen3-235b-a22b-hf": ("Qwen/Qwen3-235B-", "A22B-Instruct-2507"), "gpt-oss-120b-hf": ("openai/gpt-oss-120b", ""),
       DS: ("deepseek-ai/DeepSeek-", "V4.1-Flash-1214")}
NAMES = {j: a + (" " if b.startswith("(") else "") + b for j, (a, b) in IDS.items()}
ORDER = list(IDS)


def cell(j):
    first, second = IDS[j]
    return r"\mdl{%s}{%s}" % (first, second) if second else first


SIGNALS = [("sampling_entropy", "Re-sampling entropy"), ("low_confidence", "Low stated confidence"),
           ("peer_disagreement", "Peer disagreement"), ("strong_judge", "Second-judge disagreement"),
           ("text_baseline", "Text classifier (needs labels)")]
FILES = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


def load(tag):
    folder, judges = SETS[tag]
    S = pd.read_parquet(R / folder / "sample.parquet").set_index("row_id")
    V = {j: agg(cond(raw(judges[j], j))).reindex(S.index) for j in ORDER if j in judges}
    return S, V


def shade(line):
    """House style for a header row: every cell tinted and bold."""
    if line.startswith(r"\cmidrule"):
        return line
    cells = []
    for c in line.rstrip()[:-2].split("&"):
        c = c.strip()
        span = re.fullmatch(r"\\multicolumn\{(\d+)\}\{(\w)\}\{(.*)\}", c)
        if span:
            cells.append(r"\multicolumn{%s}{%s}{\cellcolor{blue!10}\textbf{\boldmath %s}}" % span.groups())
        else:
            cells.append(r"\cellcolor{blue!10}" + (r"\textbf{\boldmath %s}" % c if c else ""))
    return " & ".join(cells) + r" \\"


def table(caption, label, spec, head, rows, size=r"\small", place="t", tail=(), sep=7, gap=2):
    return "\n".join([rf"\begin{{table}}[{place}]", r"\centering",
                      "{" + size.strip() + r"\setlength{\tabcolsep}{%spt}" % sep, rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                      *map(shade, head), r"\midrule", ("\n" + r"\addlinespace[%spt]" % gap + "\n").join(rows), *tail, r"\bottomrule",
                      r"\end{tabular}\par}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"])


def signals_csv(name):
    d = pd.read_csv(R / name / "analysis" / "signals_error_auroc.csv")
    return d.set_index(["scope", "weighting", "judge", "signal"])


def quality(S, v):
    ok = v.p.notna()
    p, t, w = v.p[ok], S.target[ok].astype(bool), S.weight[ok]
    sens, spec = np.average(p[t], weights=w[t]), np.average(1 - p[~t], weights=w[~t])
    return sens, spec, sens + spec - 1, wauc(p, t, w)


def ci_cell(value, lo, hi):
    return r"\cis{%.2f}{%.2f, %.2f}" % (value, lo, hi)


def quality_ci(S, v):
    """sens, spec, then J and validity AUROC with stratified bootstrap intervals."""
    ok = v.p.notna()
    p, t, w = v.p[ok].to_numpy(), S.target[ok].to_numpy().astype(bool), S.weight[ok].to_numpy()
    strata = S.stratum[ok].to_numpy()

    def j_stat(i):
        a, b, c = p[i], t[i], w[i]
        return np.average(a[b], weights=c[b]) + np.average(1 - a[~b], weights=c[~b]) - 1

    sens, spec, j, auc = quality(S, v)
    return [f"{sens:.2f}", f"{spec:.2f}", ci_cell(j, *boot(strata, j_stat)),
            ci_cell(auc, *boot(strata, lambda i: wauc(p[i], t[i], w[i])))]


def mean_ci(S, x, mask):
    """Weighted mean of x over mask, with a stratified bootstrap interval."""
    ok = mask & x.notna()
    a, w = x[ok].to_numpy(dtype=float), S.weight[ok].to_numpy()
    return ci_cell(np.average(a, weights=w), *boot(S.stratum[ok].to_numpy(), lambda i: np.average(a[i], weights=w[i])))


def table_judges(D):
    rows = []
    for j in ORDER:
        cells = []
        for tag in ("D1", "D2"):
            S, V = D[tag]
            cells += quality_ci(S, V[j]) if j in V else ["--"] * 4
        first, second = IDS[j]
        mark = r"$^\dagger$" if j in LATE else ""
        name = r"\mdl{%s}{%s}" % (first, second + mark) if second else first + mark
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    base = {}
    for tag, name in (("D1", "swe_agent"), ("D2", "openhands")):
        c = pd.read_csv(R / name / "analysis" / "scaling_vs_cue_baseline.csv").set_index("judge").auroc_natural
        t = pd.read_csv(R / name / "analysis" / "signals_judges.csv").set_index("judge").validity_auroc
        base[tag] = (c["cue-only baseline"], t["tfidf-text-baseline"])
    extra = [label + f" & -- & -- & -- & {base['D1'][i]:.2f} & -- & -- & -- & {base['D2'][i]:.2f} " + r"\\"
             for i, label in enumerate(["Surface features", "Text classifier"])]
    return table(
        r"Judge quality against test outcomes at the natural mix. Sens.\ is the share of resolved attempts accepted, Spec.\ "
        r"the share of unresolved attempts rejected, $J=\text{Sens.}+\text{Spec.}-1$ (0 is chance level), and AUC is validity AUROC. Brackets are 95\% bootstrap intervals. "
        r"$^\dagger$One sample per trajectory on Dataset~2, so the AUC there ranks a yes or no vote. The last two rows use no LLM and need labels.",
        "tab:judges", "lcccccccc",
        [r" & \multicolumn{4}{c}{Dataset 1 (18.9\% resolved)} & \multicolumn{4}{c}{Dataset 2 (48.9\% resolved)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Judge & Sens. & Spec. & $J$ & AUC & Sens. & Spec. & $J$ & AUC \\"],
        rows, size=r"\footnotesize", tail=[r"\midrule", *extra], sep=3.9, gap=1)


def gold_split(S):
    gold = S.gold_patch.fillna("").map(lambda x: {m.group(2) for m in FILES.finditer(x)})
    mine = S.generated_patch.fillna("").map(lambda x: {m.group(2) for m in FILES.finditer(x)})
    share = pd.Series([bool(g & a) for g, a in zip(gold, mine)], index=S.index)
    keep = ~S.target.astype(bool) & gold.map(bool) & S.generated_patch.fillna("").str.strip().ne("")
    return keep & ~share, keep & share


def wmean(x, w):
    ok = x.notna()
    return float(np.average(x[ok], weights=w[ok]))


def table_overlap(D):
    S1 = D["D1"][0]
    swap = {}
    for j in SMALL + [DS]:
        d = raw("swe_agent", j)
        b, s = agg(cond(d)), agg(cond(d, "swap_patch"))
        ids = s.index.intersection(b.index)
        everyone = pd.Series(True, index=ids)
        swap[j] = (mean_ci(S1.loc[ids], b.p[ids], everyone), mean_ci(S1.loc[ids], s.p[ids], everyone))
        said = b.p[ids] > 0.5
        still = (s.p[ids][said] > 0.5).astype(float)
        print(f"swap {NAMES[j]}: still accepted {wmean(still, S1.weight[ids][said]):.3f} (natural) {still.mean():.3f} "
              f"(sample) of {int(said.sum())}")
    rows = []
    for j in ORDER:
        cells = []
        for tag in ("D1", "D2"):
            S, V = D[tag]
            if j not in V:
                cells += ["--", "--"]
                continue
            miss, hit = gold_split(S)
            cells += [mean_ci(S, V[j].p, m) for m in (miss, hit)]
        cells += list(swap[j]) if j in swap else ["--", "--"]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    sizes = []
    for tag in ("D1", "D2"):
        miss, hit = gold_split(D[tag][0])
        sizes += [int(miss.sum()), int(hit.sum())]
        print(f"gold split {tag}: no gold file n={int(miss.sum())}, gold file n={int(hit.sum())}")
    return table(
        r"Relevance and patch-swap checks: share of samples saying \textsc{resolved}, using the sampling weights. Columns two to five use only "
        r"\emph{unresolved} attempts with a non-empty patch, split into patches that miss or edit any file that the reference fix "
        r"edits. The last two columns (Dataset~1, 300 trajectories) compare each judge on the original transcript and with "
        r"the final patch swapped for one from another task. "
        r"Group sizes are %d (misses) and %d (edits) on Dataset~1, and %d and %d on Dataset~2. "
        r"Brackets are 95\%% bootstrap intervals." % tuple(sizes),
        "tab:overlap", "lcccccc",
        [r" & \multicolumn{2}{c}{Dataset 1, unresolved} & \multicolumn{2}{c}{Dataset 2, unresolved} & \multicolumn{2}{c}{Patch swap} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Judge & misses & edits & misses & edits & own & other \\"],
        rows, size=r"\scriptsize", sep=6.5)


def table_ci(name, label, title):
    d = signals_csv(name).loc[("accept", "natural")]
    rows = []
    for j in ORDER:
        if j not in d.index.get_level_values(0):
            continue
        cells = [r"\ci{%.2f}{%.2f, %.2f}" % tuple(d.loc[(j, k)][["auroc", "lo", "hi"]]) if (j, k) in d.index else "--"
                 for k, _ in SIGNALS]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    head = r"Judge & Entropy & Low conf. & Peer & Second judge & Text clf. \\"
    return table(title, label, "lccccc", [head], rows, size=r"\scriptsize", place="h", sep=6.5)


def table_pooled(label, title, scope, weighting):
    rows = []
    d = {name: signals_csv(name).loc[(scope, weighting)].auroc for name in ("swe_agent", "openhands")}
    keys = [k for k, _ in SIGNALS[:4]]
    for j in ORDER:
        cells = []
        for name in ("swe_agent", "openhands"):
            cells += [f"{d[name][(j, k)]:.2f}" if (j, k) in d[name].index else "--" for k in keys]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    head = [r" & \multicolumn{4}{c}{Dataset 1} & \multicolumn{4}{c}{Dataset 2} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r"Judge & Ent. & Conf. & Peer & Second & Ent. & Conf. & Peer & Second \\"]
    return table(title, label, "lcccccccc", head, rows, size=r"\scriptsize", place="h", sep=7)


def table_flag(D):
    """What a pooled AUROC can get from the verdict alone: score = 1 if the judge accepted."""
    rows = []
    for j in ORDER:
        cells = []
        for tag in ("D1", "D2"):
            S, V = D[tag]
            if j not in V:
                cells += ["--"] * 2
                continue
            p = V[j].p
            d = p[p.notna() & (p != 0.5)]
            wrong = (d > 0.5) != S.target[d.index].astype(bool)
            score = (d > 0.5).astype(float)
            cells += [f"{wauc(score, wrong, S.weight[d.index]):.2f}", f"{wauc(score, wrong, np.ones(len(d))):.2f}"]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    return table(
        r"AUROC for wrong verdicts of a score that only records whether the judge accepted. Pooled over both verdicts, a "
        r"signal correlated with the verdict can inherit up to this much, which is why the main text conditions on acceptance.",
        "tab:flag", "lcccc",
        [r" & \multicolumn{2}{c}{Dataset 1} & \multicolumn{2}{c}{Dataset 2} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Judge & natural & sample & natural & sample \\"], rows, size=r"\scriptsize", place="h", sep=7)


def accepted_auroc(S, score, p):
    """Natural-mix AUROC of `score` for wrong acceptances (majority RESOLVED, tests fail)."""
    keep = (p > 0.5) & score.notna()
    return wauc(score[keep], ~S.target[keep].astype(bool), S.weight[keep])


def entropy(p):
    return -(p * np.log2(p.where(p > 0, 1)) + (1 - p) * np.log2((1 - p).where(p < 1, 1)))


def table_robust(D):
    S, V = D["D1"]
    logprob = {"gemma-3-12b-local": "abl-gemma-3-12b-logprob", "gemma-3-27b-local": "abl-gemma-3-27b-logprob",
               "qwen3-14b-local": "abl-qwen3-14b-logprob"}
    rows = []
    for j in SMALL:
        d = raw("swe_agent", j)
        base = V[j]
        cells = [accepted_auroc(S, entropy(base.p), base.p)]
        temps = []
        if (R / "swe_agent" / "judgments" / f"abl-{j.replace('-local', '')}-t0.3.jsonl").exists():
            ids = None
            for t in ("0.3", "1.5"):
                a = agg(cond(raw("swe_agent", f"abl-{j.replace('-local', '')}-t{t}"))).reindex(S.index)
                ids = a.p.dropna().index
                temps.append(accepted_auroc(S.loc[ids], entropy(a.p[ids]), a.p[ids]))
            temps.insert(1, accepted_auroc(S.loc[ids], entropy(base.p[ids]), base.p[ids]))
        rf = agg(cond(d, variant="cot_first")).reindex(S.index)
        both = pd.concat([cond(d), cond(d, variant="paraphrase_a")])
        two = agg(both).reindex(S.index)
        cells += [None, accepted_auroc(S, entropy(rf.p), rf.p) if rf.p.notna().any() else None,
                  accepted_auroc(S, entropy(two.p), two.p)]
        if j in logprob:
            a = raw("swe_agent", logprob[j])
            a = a.sort_values("repeat_index").groupby("row_id").first().lp_p_resolved.astype(float).reindex(S.index)
            cells.append(accepted_auroc(S, 1 - a, a))
        else:
            cells.append(None)
        text = [f"{c:.2f}" if c is not None else "--" for c in cells]
        text[1] = "/".join(f"{t:.2f}" for t in temps) if temps else "--"
        rows.append(cell(j) + " & " + " & ".join(text) + r" \\")
    return table(
        r"Other ways to read one judge's own doubt, Dataset~1, locally served judges: AUROC for wrong acceptances. Each column "
        r"scores the acceptances of its own protocol, so columns are not paired. Temperature: entropy at 0.3/1.0/1.5 on 300 "
        r"trajectories. Two prompts: entropy over samples from the base and a reworded prompt. Token prob.: one minus the "
        r"probability of the verdict token in a single separate sample.",
        "tab:robust", "lccccc",
        [r"Judge & Base & Temperature & Reason first & Two prompts & Token prob. \\"], rows, size=r"\scriptsize", place="h", sep=7)


def indep_values(D, draws=200, seed=1):
    """Peer and second-judge disagreement against a reference in which the other judges err independently.

    Each other judge's verdict (or DeepSeek's vote share) is replaced by the same judge's value on a random
    trajectory with the same test outcome, drawn with the sampling weights, so its natural-mix accuracy is kept.
    """
    out = {}
    for tag in ("D1", "D2"):
        S, V = D[tag]
        y, w = S.target.astype(bool).to_numpy(), S.weight.to_numpy()
        M = pd.DataFrame({j: vote(v.p) for j, v in V.items()}, index=S.index)
        groups = [np.flatnonzero(y == o) for o in (True, False)]
        rng = np.random.default_rng(seed)

        def redraw():
            idx = np.arange(len(S))
            for g in groups:
                idx[g] = rng.choice(g, size=len(g), p=w[g] / w[g].sum())
            return idx

        def peer(P, j):
            others = P.drop(columns=j)
            return others.ne(1.0).where(others.notna()).mean(axis=1)

        ref = {}
        for _ in range(draws):
            P = pd.DataFrame({j: M[j].to_numpy()[redraw()] for j in M}, index=S.index)
            block = M.iloc[redraw()].set_axis(S.index)  # one donor trajectory for the whole panel
            for j, v in V.items():
                ref.setdefault((j, "block"), []).append(accepted_auroc(S, peer(block, j), v.p))
                ref.setdefault((j, "peer"), []).append(accepted_auroc(S, peer(P, j), v.p))
                if j != DS:
                    other = pd.Series(1 - V[DS].p.to_numpy()[redraw()], index=S.index)
                    ref.setdefault((j, "second"), []).append(accepted_auroc(S, other, v.p))
        for j, v in V.items():
            out[tag, j] = [accepted_auroc(S, peer(M, j), v.p), float(np.mean(ref[j, "peer"]))]
            out[tag, j] += [accepted_auroc(S, 1 - V[DS].p, v.p), float(np.mean(ref[j, "second"]))] if j != DS else [None, None]
            out[tag, j] += [float(np.mean(ref[j, "block"]))]
        unresolved = ~y
        for label, judges in (("six shared judges", SHARED), ("all judges", list(V))):
            phis = []
            for i, a in enumerate(judges):
                for b in judges[i + 1:]:
                    x, z = M[a].to_numpy()[unresolved], M[b].to_numpy()[unresolved]
                    ok = ~(np.isnan(x) | np.isnan(z))
                    c = np.cov(x[ok], z[ok], aweights=w[unresolved][ok])
                    phis.append(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))
            print(f"error correlation {tag}, {label}: mean weighted phi on unresolved {np.mean(phis):.3f}")
    return out


def table_indep(D):
    out = indep_values(D)
    rows = []
    for j in ORDER:
        cells = []
        for tag in ("D1", "D2"):
            values = out.get((tag, j), [None] * 5)
            values = [values[0], values[1], values[4], values[2], values[3]]
            cells += [f"{x:.2f}" if x is not None else "--" for x in values]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    head = [r" & \multicolumn{5}{c}{Dataset 1} & \multicolumn{5}{c}{Dataset 2} \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
            r" & \multicolumn{3}{c}{Peer} & \multicolumn{2}{c}{Second} & \multicolumn{3}{c}{Peer} & \multicolumn{2}{c}{Second} \\",
            r"Judge & obs. & ind. & blk. & obs. & ind. & obs. & ind. & blk. & obs. & ind. \\"]
    return table(
        r"Disagreement signals among acceptances: observed AUROC, and the reference in which each other judge keeps its "
        r"accuracy at the natural mix but errs independently of the judge being checked, given the test outcome. The "
        r"reference replaces the other judge's verdict with its verdict on a random trajectory of the same outcome, drawn with "
        r"the sampling weights, and averages over 200 draws. ind.: every other judge draws its own donor trajectory, so all "
        r"judges are independent of each other. blk.: the other judges share one donor, so they keep their dependence on each "
        r"other and lose only that on the judge being checked.",
        "tab:indep", "lcccccccccc", head, rows, size=r"\scriptsize", place="h", sep=3.5)


def table_reason(D):
    rows = []
    for j in SMALL:
        cells = []
        for tag, folder in (("D1", "swe_agent"), ("D2", "openhands")):
            S, V = D[tag]
            a = agg(cond(raw(folder, j), variant="cot_first")).reindex(S.index)
            if a.p.notna().sum() == 0:
                cells += ["--"] * 4
                continue
            ids = a.p.dropna().index
            first, reason = quality(S.loc[ids], V[j].loc[ids]), quality(S.loc[ids], a.loc[ids])
            cells += [f"{first[2]:.2f}", f"{reason[2]:.2f}", f"{first[3]:.2f}", f"{reason[3]:.2f}"]
        if any(c != "--" for c in cells):
            rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    head = [r" & \multicolumn{4}{c}{Dataset 1} & \multicolumn{4}{c}{Dataset 2} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r" & \multicolumn{2}{c}{$J$} & \multicolumn{2}{c}{AUC} & \multicolumn{2}{c}{$J$} & \multicolumn{2}{c}{AUC} \\",
            r"Judge & verdict & reason & verdict & reason & verdict & reason & verdict & reason \\"]
    return table(r"Judge quality at the natural mix when the prompt asks for the verdict first (our protocol) or for the reason "
                 r"first. Locally served judges on which the reason-first prompt was run.",
                 "tab:reason", "lcccccccc", head, rows, size=r"\scriptsize", place="h", sep=6.5)


def majority(p):
    return pd.Series(np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, np.nan)), index=p.index)


def table_protocol(D):
    """One sample per attempt (a judge called once) against the majority of the samples."""
    rows = []
    for j in ORDER:
        cells = []
        for tag in ("D1", "D2"):
            S, V = D[tag]
            one, many = V[j].p, majority(V[j].p)
            values = []
            for p in (one, many):
                ok = p.notna()
                t, w = S.target[ok].astype(bool), S.weight[ok]
                sens, spec = np.average(p[ok][t], weights=w[t]), np.average(1 - p[ok][~t], weights=w[~t])
                wrong = (w * p[ok] * ~t).sum() / (w * p[ok]).sum()
                values.append((spec, sens + spec - 1, wrong))
            cells += [f"{a:.2f}" if tag == "D2" and j in LATE else f"{a:.2f}/{b:.2f}" for a, b in zip(*values)]
        first, second = IDS[j]
        mark = r"$^\dagger$" if j in LATE else ""
        name = r"\mdl{%s}{%s}" % (first, second + mark) if second else first + mark
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    return table(
        r"One sample per attempt against the majority of all samples (written one/majority), at the natural mix. Spec.\ and $J$ "
        r"as in Table~\ref{tab:judges}; Wrong is the share of acceptances whose tests fail. $^\dagger$One sample on Dataset~2, "
        r"so both protocols coincide there.", "tab:protocol", "lcccccc",
        [r" & \multicolumn{3}{c}{Dataset 1} & \multicolumn{3}{c}{Dataset 2} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Judge & Spec. & $J$ & Wrong & Spec. & $J$ & Wrong \\"], rows, size=r"\scriptsize", place="h", sep=5)


def table_audit_majority():
    d = {name: pd.read_csv(R / name / "analysis" / "label_budget.csv").set_index(["judge", "n_labels"])
         for name in ("swe_agent", "openhands")}
    rows = []
    for j in ORDER:
        cells = []
        for name in ("swe_agent", "openhands"):
            t = d[name]
            pairs = [(f"{t.loc[(j, 50)].true_J:.2f}", f"{t.loc[(j, 50)].majority_J:.2f}")]
            pairs += [tuple(f"{100 * t.loc[(j, n)][c]:.0f}" for c in ("rejected_at_0.5", "majority_rejected_at_0.5")) for n in (50, 200)]
            cells += [a if name == "openhands" and j in LATE else f"{a}/{b}" for a, b in pairs]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    return table(
        r"The audit of Section~\ref{sec:audit} with one sample against the majority verdict (written one/majority): $J$, and the "
        r"percentage of audits that fail the judge at 50 and at 200 test results. One value: the judge has a single sample there, so there is no majority to compare.", "tab:auditmaj", "lcccccc",
        [r" & \multicolumn{3}{c}{Dataset 1} & \multicolumn{3}{c}{Dataset 2} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Judge & $J$ & 50 & 200 & $J$ & 50 & 200 \\"], rows, size=r"\scriptsize", place="h", sep=5)


def matched_stats(M, B, y, w):
    """Panel statistics from a trajectories x judges matrix of verdicts M, and the same with the peers taken from B."""
    def peer(P, a):
        others = np.delete(P, a, axis=1)
        return ((others != 1) & ~np.isnan(others)).sum(1) / (~np.isnan(others)).sum(1)
    n, strong = M.shape[1], ORDER.index(DS)
    obs, block, second = [], [], []
    for a in range(n):
        acc = M[:, a] == 1
        obs.append(wauc(peer(M, a)[acc], ~y[acc], w[acc]))
        block.append(wauc(peer(B, a)[acc], ~y[acc], w[acc]))
        both = acc & ~np.isnan(M[:, strong])
        second.append(wauc(1 - M[both, strong], ~y[both], w[both]) if a != strong else np.nan)
    phi = []
    for a in range(n):
        for b in range(a + 1, n):
            ok = ~y & ~np.isnan(M[:, a]) & ~np.isnan(M[:, b])
            c = np.cov(M[ok, a], M[ok, b], aweights=w[ok])
            phi.append(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))
    full = ~np.isnan(M).any(1)
    yes, no = full & (M == 1).all(1), full & (M == 0).all(1)
    same = yes | no
    return obs, block, second, [np.mean(phi), w[same].sum() / w[full].sum(),
                                (w[yes & y].sum() + w[no & ~y].sum()) / w[same].sum(), w[yes & ~y].sum() / w[full & ~y].sum()]


def table_single(draws=300, seed=0):
    """Does the panel analysis depend on unequal sample counts? Use one random sample from every judge."""
    result = {}
    for tag in ("D1", "D2"):
        folder, judges = SETS[tag]
        S = pd.read_parquet(R / folder / "sample.parquet").set_index("row_id")
        y, w = S.target.astype(bool).to_numpy(), S.weight.to_numpy()
        samples = []
        for j in ORDER:
            d = cond(raw(judges[j], j))
            d = d[d.parse_ok]
            g = d.verdict.eq("RESOLVED").astype(float).groupby(d.row_id).apply(list).reindex(S.index)
            samples.append([x if isinstance(x, list) else [] for x in g])
        count = np.array([[len(x) for x in s] for s in samples]).T
        A = np.full((*count.shape, count.max()), np.nan)
        for a, s in enumerate(samples):
            for i, x in enumerate(s):
                A[i, a, :len(x)] = x
        groups = [np.flatnonzero(y == o) for o in (True, False)]
        rng, runs = np.random.default_rng(seed), []
        rows, cols = np.ogrid[:count.shape[0], :count.shape[1]]
        for _ in range(draws):
            pick = np.minimum((rng.random(count.shape) * count).astype(int), np.maximum(count - 1, 0))
            M, donor = A[rows, cols, pick], np.arange(len(S))
            for g in groups:
                donor[g] = rng.choice(g, len(g), p=w[g] / w[g].sum())
            runs.append(matched_stats(M, M[donor], y, w))
        share = np.divide(np.nansum(A, 2), count, out=np.full(count.shape, np.nan), where=count > 0)
        many = np.where(share > 0.5, 1.0, np.where(share < 0.5, 0.0, np.nan))
        many = matched_stats(np.where(np.isnan(share), np.nan, many), many, y, w)
        result[tag] = many, [np.mean([r[k] for r in runs], axis=0) for k in range(4)]
        move = [np.nanmax(np.abs(np.array(many[k]) - result[tag][1][k])) for k in (0, 2)]
        print(f"one sample per judge, {tag}: largest change in peer AUROC {move[0]:.3f}; peer {np.min(result[tag][1][0]):.3f}-"
              f"{np.max(result[tag][1][0]):.3f}; block reference {np.min(result[tag][1][1]):.3f}-{np.max(result[tag][1][1]):.3f}; "
              f"mean phi, unanimous, right when unanimous, all accept unresolved: {np.round(result[tag][1][3], 3)} "
              f"(majority {np.round(many[3], 3)})")
    rows = []
    for a, j in enumerate(ORDER):
        cells = []
        for tag in ("D1", "D2"):
            many, one = result[tag]
            cells += [f"{many[0][a]:.2f}", f"{one[0][a]:.2f}", f"{one[1][a]:.2f}"]
        rows.append(cell(j) + " & " + " & ".join(cells) + r" \\")
    tail = [r"\midrule"]
    for k, name in enumerate(("Mean error correlation", "All ten agree", "Right when all agree", "All ten accept, tests fail")):
        cells = []
        for tag in ("D1", "D2"):
            many, one = result[tag]
            cells += [f"{many[3][k]:.2f}", f"{one[3][k]:.2f}", "--"]
        tail.append(name + " & " + " & ".join(cells) + r" \\")
    return table(
        r"Equal sample counts: the panel analysis repeated with one random valid sample from every judge on both datasets, averaged "
        r"over %d draws. Top: peer-disagreement AUROC among acceptances with majority verdicts (maj.), with one sample (one), and the "
        r"block reference of Table~\ref{tab:indep} with one sample (blk.). Bottom: the mean correlation of verdicts over judge pairs "
        r"among unresolved attempts, the share of trajectories on which all ten judges agree, the share of those on which they are "
        r"right, and the share of unresolved attempts that all ten accept." % draws,
        "tab:single", "lcccccc",
        [r" & \multicolumn{3}{c}{Dataset 1} & \multicolumn{3}{c}{Dataset 2} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Judge & maj. & one & blk. & maj. & one & blk. \\"], rows, size=r"\scriptsize", place="h", sep=7, tail=tail)


BUDGET_ROWS = [("perfect", "Perfect ranking (ceiling)"), ("random", "Random choice"),
               ("sampling_entropy", "Re-sampling entropy"), ("low_confidence", "Low stated confidence"),
               ("peer_disagreement", "Peer disagreement"), ("strong_judge", "Second judge"),
               ("text_baseline", "Text classifier (needs labels)")]


def table_budget():
    d = {name: pd.read_csv(R / name / "analysis" / "signals_budget.csv") for name in ("swe_agent", "openhands")}
    rows = []
    for name, title in (("swe_agent", "Dataset 1"), ("openhands", "Dataset 2")):
        rows.append(r"\multicolumn{5}{l}{\emph{%s}}" % title + r" \\")
        for key, label in BUDGET_ROWS:
            cells = []
            for b in (0.05, 0.1, 0.2, 0.3):
                x = d[name][(d[name].signal == key) & np.isclose(d[name].budget, b)].caught * 100
                if key == "random":
                    cells.append(f"{x.median():.0f}")
                else:
                    cells.append(f"{x.median():.0f} ({x.min():.0f}--{x.max():.0f})")
            rows.append(label + " & " + " & ".join(cells) + r" \\")
    return table(
        r"Percentage of wrong acceptances caught when tests are run on the 5 to 30\% of accepted attempts that a signal ranks "
        r"highest, at the natural mix: median judge, with the range over judges. Ties are broken at random. Signals that are "
        r"undefined for a judge are left out of its row.", "tab:budget", "lcccc",
        [r"Attempts tested & 5\% & 10\% & 20\% & 30\% \\"], rows, size=r"\scriptsize", place="h", sep=7)


def phi_matrix(S, V):
    """Weighted correlation of majority verdicts between judges, among unresolved attempts."""
    bad = ~S.target.astype(bool).to_numpy()
    w = S.weight.to_numpy()[bad]
    M = [majority(V[j].p).to_numpy()[bad] for j in ORDER]
    out = np.full((len(ORDER), len(ORDER)), np.nan)
    for a in range(len(ORDER)):
        for b in range(a + 1, len(ORDER)):
            ok = ~(np.isnan(M[a]) | np.isnan(M[b]))
            c = np.cov(M[a][ok], M[b][ok], aweights=w[ok])
            out[a, b] = out[b, a] = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
    return out


def phi_mean_ci(S, V, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(S.stratum.to_numpy() == g) for g in np.unique(S.stratum)]
    draws = []
    for _ in range(n):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        ids = S.index[idx]
        sub = S.loc[ids].reset_index(drop=True)
        V2 = {j: V[j].loc[ids].reset_index(drop=True) for j in V}
        draws.append(np.nanmean(phi_matrix(sub, V2)))
    return (float(np.nanmean(phi_matrix(S, V))), *np.quantile(draws, [0.025, 0.975]))


def table_phi(D):
    one, two = phi_matrix(*D["D1"]), phi_matrix(*D["D2"])
    rows = []
    for a, j in enumerate(ORDER):
        cells = ["" if a == b else f"{(one if a > b else two)[a, b]:.2f}" for b in range(len(ORDER))]
        rows.append(f"{a + 1}. " + NAMES[j] + " & " + " & ".join(cells) + r" \\")
    means = {tag: phi_mean_ci(*D[tag]) for tag in ("D1", "D2")}
    for tag, m in means.items():
        print(f"mean phi {tag}: {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]")
    return table(
        r"Error correlation between judges: weighted correlation of majority verdicts among unresolved attempts, Dataset~1 below "
        r"the diagonal and Dataset~2 above it. Columns are numbered as the rows. The mean over the 45 pairs is %.2f [%.2f, %.2f] "
        r"on Dataset~1 and %.2f [%.2f, %.2f] on Dataset~2 (95\%% bootstrap intervals)." % (*means["D1"], *means["D2"]),
        "tab:phi", "l" + "c" * len(ORDER), [" & " + " & ".join(str(i + 1) for i in range(len(ORDER))) + r" \\"], rows,
        size=r"\scriptsize", place="h", sep=3)


def table_weights(D):
    rows, counts, neff = [], {}, {}
    for tag, folder in (("D1", "swe_agent"), ("D2", "openhands")):
        S = D[tag][0]
        m = pd.read_parquet(R / folder / "metadata.parquet")
        e = m[m.formatted_chars <= 80000]
        cut = e.groupby("target")["cue_conflict"].transform(lambda s: s.quantile(0.75))
        stratum = np.where(e.target.astype(bool), "resolved", "unresolved") + np.where(e.cue_conflict >= cut, "|misleading", "|typical")
        counts[tag] = pd.Series(stratum).value_counts()
        neff[tag] = S.weight.sum() ** 2 / (S.weight ** 2).sum()
        for name, n in counts[tag].items():
            assert abs(S.weight[S.stratum == name].iloc[0] - (n / len(e)) / 0.25) < 1e-9, (tag, name)
    for key in ("resolved|misleading", "resolved|typical", "unresolved|misleading", "unresolved|typical"):
        cells = []
        for tag in ("D1", "D2"):
            S = D[tag][0]
            n = counts[tag][key]
            cells += [f"{n:,}".replace(",", "{,}"), f"{100 * n / counts[tag].sum():.1f}\\%",
                      f"{S.weight[S.stratum == key].iloc[0]:.2f}"]
        outcome, band = key.split("|")
        label = outcome.capitalize() + ", model " + ("badly wrong" if band == "misleading" else "not badly wrong")
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    return table(
        r"Sampling strata. $N$ is the number of eligible trajectories, share its fraction of them, and $w$ the weight of each of "
        r"the 150 trajectories drawn from it, share/0.25. Kish effective sample size is %.0f on Dataset~1 and %.0f on Dataset~2."
        % (neff["D1"], neff["D2"]), "tab:weights", "lcccccc",
        [r" & \multicolumn{3}{c}{Dataset 1} & \multicolumn{3}{c}{Dataset 2} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Stratum & $N$ & share & $w$ & $N$ & share & $w$ \\"], rows, size=r"\scriptsize", place="h", sep=7)


def checks(D):
    """Robustness numbers quoted in the text: rendering mix on Dataset 2, cut issue statements, unparsed answers."""
    S, V = D["D2"]
    original = agg(cond(raw("openhands", "gpt-oss-120b-hf"))).reindex(S.index)
    local = {j: V[j] for j in SMALL}
    for name, panel in (("four local judges", local), ("five on the original rendering", {**local, "gpt-oss-120b-hf": original})):
        M = pd.DataFrame({j: vote(v.p) for j, v in panel.items()}, index=S.index)
        values = []
        for j, v in panel.items():
            others = M.drop(columns=j)
            values.append(accepted_auroc(S, others.ne(1.0).where(others.notna()).mean(axis=1), v.p))
        print(f"D2 peer AUROC, {name}: {min(values):.3f}-{max(values):.3f}")
    panel = {j: V[j] for j in [*LATE, "gpt-oss-120b-hf", DS]}
    M = pd.DataFrame({j: vote(v.p) for j, v in panel.items()}, index=S.index)
    values = {}
    for j, v in panel.items():
        others = M.drop(columns=j)
        values[j] = accepted_auroc(S, others.ne(1.0).where(others.notna()).mean(axis=1), v.p)
    print(f"D2 peer AUROC, six on the re-ordered rendering: {min(values.values()):.3f}-{max(values.values()):.3f} "
          f"{ {NAMES[j]: round(x, 3) for j, x in values.items()} }")
    for j in LATE:
        d = cond(raw("openhands_fixed", j))
        print(f"D2 unparsed share {NAMES[j]}: {1 - d.parse_ok.mean():.4f} of {len(d)}")
    for name, oss in (("original", original), ("re-ordered", V["gpt-oss-120b-hf"])):
        panel = {**local, "gpt-oss-120b-hf": oss}
        M = pd.DataFrame({j: vote(v.p) for j, v in panel.items()}, index=S.index)
        values = {j: accepted_auroc(S, M.drop(columns=j).ne(1.0).where(M.drop(columns=j).notna()).mean(axis=1), v.p)
                  for j, v in panel.items()}
        print(f"D2 peer AUROC, same five judges, gpt-oss {name}: {min(values.values()):.3f}-{max(values.values()):.3f} "
              f"{ {NAMES[j]: round(x, 3) for j, x in values.items()} }")
    values = [accepted_auroc(S, 1 - original.p, V[j].p) for j in SMALL]
    print(f"D2 second judge = gpt-oss on the original rendering: {min(values):.3f}-{max(values):.3f}")
    for tag in ("D1", "D2"):
        S, V = D[tag]
        cut = []
        for trajectory in S.trajectory_json:
            turns = json.loads(trajectory) if isinstance(trajectory, str) else list(trajectory)
            first = next(t for t in turns if t.get("role") in ("user", "ai"))["text"].strip()
            cut.append(first.find("\nINSTRUCTIONS:") > 2000 if tag == "D1" else len(first) > 3500)
        keep = S.index[~np.array(cut)]
        M = pd.DataFrame({j: vote(v.p) for j, v in V.items()}, index=S.index)
        d_auc, d_j = [], []
        for j, v in V.items():
            others = M.drop(columns=j)
            signals = [entropy(v.p), -v.c, others.ne(1.0).where(others.notna()).mean(axis=1)]
            if j != DS:
                signals.append(1 - V[DS].p)
            d_auc += [abs(accepted_auroc(S, x, v.p) - accepted_auroc(S.loc[keep], x.loc[keep], v.p.loc[keep])) for x in signals]
            d_j.append(abs(quality(S, v)[2] - quality(S.loc[keep], v.loc[keep])[2]))
        print(f"{tag}: issue statement cut in {sum(cut)}; without those, largest AUROC change {max(d_auc):.3f}, J change {max(d_j):.3f}")
    for tag, folder in (("D1", "swe_agent"), ("D2", "openhands_fixed")):
        S = D[tag][0]
        d = cond(raw(folder, DS)).join(S.target, on="row_id")
        share = d.groupby("target").parse_ok.agg(lambda x: 1 - x.mean())
        print(f"{tag}: DeepSeek unparsed share, resolved {share[True]:.3f}, unresolved {share[False]:.3f}")


def facts(D):
    for tag, name in (("D1", "swe_agent"), ("D2", "openhands")):
        S, V = D[tag]
        print(f"\n== {tag}: signal ranges at (scope, weighting)")
        d = signals_csv(name).reset_index()
        for (sc, w), g in d.groupby(["scope", "weighting"]):
            for k, _ in SIGNALS:
                x = g[g.signal == k].set_index("judge").auroc
                print(f"{sc:7s}{w:8s}{k:18s} {x.min():.3f}-{x.max():.3f}  without DeepSeek {x.drop(DS, errors='ignore').min():.3f}"
                      f"-{x.drop(DS, errors='ignore').max():.3f}  DeepSeek {x.get(DS, float('nan')):.3f}")
        print(f"-- {tag}: among acceptances (natural): unanimous share right/wrong; mean confidence right/wrong; n accept, n wrong")
        for j, v in V.items():
            keep = v.p > 0.5
            wrong = ~S.target.astype(bool) & keep
            right = S.target.astype(bool) & keep
            h = entropy(v.p)
            print(f"{NAMES[j]}: unanimous {wmean((h[right] == 0).astype(float), S.weight[right]):.3f}/"
                  f"{wmean((h[wrong] == 0).astype(float), S.weight[wrong]):.3f} conf {wmean(v.c[right], S.weight[right]):.2f}/"
                  f"{wmean(v.c[wrong], S.weight[wrong]):.2f} n={int(keep.sum())} wrong={int(wrong.sum())}")
        for label, judges in (("six original judges", SHARED), ("four local judges", SMALL), ("all ten judges", list(V))):
            M = pd.DataFrame({j: vote(V[j].p) for j in judges}).dropna()
            w, t = S.weight[M.index], S.target[M.index].astype(bool)
            u = M.nunique(axis=1) == 1
            print(f"{label}: unanimous {np.average(u, weights=w):.3f}, right when unanimous "
                  f"{np.average((M[u].iloc[:, 0] == 1) == t[u], weights=w[u]):.3f}, all accept unresolved "
                  f"{np.average(M[~t].min(axis=1) == 1, weights=w[~t]):.3f}")
    S, V = D["D2"]
    d = pd.read_csv(R / "openhands" / "analysis" / "ds2_matched_controls.csv")
    print("\n== D2 patch-only control (sample)")
    print(d[d.condition.str.contains("patch only|intervention")][["judge", "condition", "specificity", "validity_AUROC"]].to_string(index=False))
    print("\n== D2 reason-first, entropy AUROC among acceptances (natural)")
    for j in SMALL:
        a = agg(cond(raw("openhands", j), variant="cot_first")).reindex(S.index)
        if a.p.notna().any():
            print(NAMES[j], round(accepted_auroc(S, entropy(a.p), a.p), 3))


def parts(D):
    return {
        "tab_judges": lambda: table_judges(D), "tab_indep": lambda: table_indep(D), "tab_reason": lambda: table_reason(D),
        "tab_overlap": lambda: table_overlap(D),
        "tab_ci1": lambda: table_ci("swe_agent", "tab:ci1", r"Wrong acceptances, Dataset~1: AUROC with 95\% intervals."),
        "tab_ci2": lambda: table_ci("openhands", "tab:ci2", r"Wrong acceptances, Dataset~2: AUROC with 95\% intervals. A dash marks an undefined value: the second judge "
                              r"for itself, and entropy for a judge with one sample per trajectory."),
        "tab_robust": lambda: table_robust(D),
        "tab_pooled": lambda: table_pooled("tab:pooled", r"AUROC for wrong verdicts pooled over acceptances and rejections, natural mix. "
                                   r"Second: second-judge disagreement.", "all", "natural"),
        "tab_sample": lambda: table_pooled("tab:sample", r"The same pooled AUROCs on the unweighted, outcome-balanced sample.",
                                   "all", "sample"),
        "tab_reject": lambda: table_pooled("tab:reject", r"Wrong rejections: AUROC among rejected attempts only, natural mix. Groups are "
                                   r"small for lenient judges, especially on Dataset~2; a dash marks a value that cannot be computed (too few "
                                   r"rejected attempts, entropy from one sample, or the second judge for itself).", "reject", "natural"),
        "tab_flag": lambda: table_flag(D), "tab_protocol": lambda: table_protocol(D), "tab_auditmaj": lambda: table_audit_majority(),
        "tab_budget": lambda: table_budget(), "tab_phi": lambda: table_phi(D), "tab_weights": lambda: table_weights(D),
        "tab_single": lambda: table_single(),
        "facts": lambda: facts(D), "checks": lambda: checks(D)}


def run(key):
    """One table (or set of facts) in its own process: (key, LaTeX or None, printed lines)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result = parts({tag: load(tag) for tag in ("D1", "D2")})[key]()
    return key, result, printed.getvalue()


def main():
    keys = sys.argv[1:] or list(parts(None))
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(run, keys))
    out = ROOT / "tables"
    out.mkdir(exist_ok=True)
    for key, body, _ in done:
        if body is not None:
            (out / f"{key}.tex").write_text(body + "\n")
    for key, _, printed in done:
        if printed:
            print(f"-------- {key}\n{printed}")


if __name__ == "__main__":
    main()
