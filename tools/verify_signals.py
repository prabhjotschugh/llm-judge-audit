"""Independent re-computation (no code shared with src/) of the judge-signal numbers from the raw judgments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"


def auc(score, label, weight):
    """Weighted AUROC by explicit pair comparison."""
    s, y, w = np.asarray(score, float), np.asarray(label, bool), np.asarray(weight, float)
    diff = s[y][:, None] - s[~y][None, :]
    ww = w[y][:, None] * w[~y][None, :]
    return float((ww * ((diff > 0) + 0.5 * (diff == 0))).sum() / ww.sum())


def votes(folder, judge):
    d = pd.DataFrame(map(json.loads, open(R / folder / "judgments" / f"{judge}.jsonl")))
    d = d[(d.prompt_variant == "base") & (d.intervention == "none") & d.parse_ok]
    return d.assign(v=d.verdict.eq("RESOLVED"), c=d.confidence).groupby("row_id").agg(p=("v", "mean"), c=("c", "mean"), n=("v", "size"))


SMALL = ["gemma-3-12b-local", "gemma-3-27b-local", "qwen3-14b-local", "qwen3-14b-think-local"]
SETS = {"swe_agent": {j: "swe_agent" for j in SMALL + ["gemma-4-26b-a4b-hf", "gpt-oss-120b-hf", "llama-3.3-70b-hf",
                                                       "llama-4-scout-hf", "qwen3-235b-a22b-hf", "deepseek-v4.1-flash-hf"]},
        "openhands": {**{j: "openhands" for j in SMALL},
                      **{j: "openhands_fixed" for j in ["gemma-4-26b-a4b-hf", "gpt-oss-120b-hf", "llama-3.3-70b-hf", "llama-4-scout-hf",
                                                        "qwen3-235b-a22b-hf", "deepseek-v4.1-flash-hf"]}}}
checked = failed = 0
for name, judges in SETS.items():
    truth = pd.read_parquet(R / name / "sample.parquet").set_index("row_id").target.astype(bool)
    V = {j: votes(f, j) for j, f in judges.items()}
    maj = pd.DataFrame({j: np.where(v.p > 0.5, 1.0, np.where(v.p < 0.5, 0.0, np.nan)) for j, v in
                        ((j, v.reindex(truth.index)) for j, v in V.items())}, index=truth.index)
    weights = pd.read_parquet(R / name / "sample.parquet").set_index("row_id").weight
    reported = pd.read_csv(R / name / "analysis" / "signals_error_auroc.csv")
    reported = reported.set_index(["judge", "scope", "weighting", "signal"]).auroc
    for j, v in V.items():
        d = v.join(truth)
        d = d[d.p != 0.5]
        wrong = (d.p > 0.5) != d.target
        h = -(d.p * np.log2(d.p.where(d.p > 0, 1)) + (1 - d.p) * np.log2((1 - d.p).where(d.p < 1, 1)))
        others = maj.loc[d.index].drop(columns=j)
        peer = others.ne(maj.loc[d.index, j], axis=0).where(others.notna()).mean(axis=1)
        values = {"peer_disagreement": peer, "low_confidence": -d.c}
        if d.n.max() > 1:  # entropy is undefined with one sample
            values["sampling_entropy"] = h
        if j != "deepseek-v4.1-flash-hf":
            s = V["deepseek-v4.1-flash-hf"].p.reindex(d.index)
            strong = pd.Series(np.where(d.p > 0.5, 1 - s, s), index=d.index)
            values["strong_judge"] = strong
        for k, score in values.items():
            for scope, weighting in (("accept", "natural"), ("all", "natural"), ("all", "sample"), ("reject", "natural")):
                if (j, scope, weighting, k) not in reported.index:
                    continue
                keep = score.notna() & {"all": d.p >= 0, "accept": d.p > 0.5, "reject": d.p < 0.5}[scope]
                w = weights.loc[d.index][keep] if weighting == "natural" else np.ones(int(keep.sum()))
                val = auc(score[keep], wrong[keep], w)
                checked += 1
                if not np.isclose(val, reported[(j, scope, weighting, k)], atol=1e-6, equal_nan=True):
                    failed += 1
                    print("MISMATCH", name, j, scope, weighting, k, val, reported[(j, scope, weighting, k)])
print(f"signal checks: {checked - failed} passed, {failed} failed")
