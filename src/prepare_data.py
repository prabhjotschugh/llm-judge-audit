"""Download the dataset, compute features + cue model, draw the weighted sample.

    python prepare_data.py [--force] [--root DIR]

Writes  <root>/metadata.parquet (all trajectories, no text)
        <root>/sample.parquet   (the sampled trajectories WITH text and gold/test patches, ready for judging)

Sources (config `dataset.kind`): "swe-agent" (nebius/SWE-agent-trajectories, default) or "openhands"
(nebius/SWE-rebench-openhands-trajectories: a different scaffold, a much stronger agent, ~48% resolved).
    python src/prepare_data.py --config configs/openhands.yaml
"""

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from common import Case, load_config, render, turns_from_raw

CUE_FEATURES = ["log_steps", "log_patch_len", "patch_is_empty", "exit_clean"]
COLUMNS = {"swe-agent": ["instance_id", "model_name", "target", "trajectory", "exit_status", "generated_patch"],
           "openhands": ["instance_id", "trajectory", "model_patch", "exit_status", "resolved"]}
GOLD_DEFAULT = {"swe-agent": "nebius/SWE-bench-extra", "openhands": "nebius/SWE-rebench"}

_ISSUE = re.compile(r"<issue_description>\s*(.*?)\s*</issue_description>", re.DOTALL)


def render_tool_call(name, arguments):
    """One OpenHands tool call as compact text (the edit contents matter: they are what the judge must assess)."""
    try:
        a = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except (ValueError, TypeError):
        return f"[{name}] {arguments}"
    if name == "think":
        return "[think] " + str(a.get("thought", ""))
    if name == "execute_bash":
        return "[bash] $ " + str(a.get("command", ""))
    if name == "finish":
        return "[finish] " + str(a.get("message", ""))
    if name == "str_replace_editor":
        head = f"[edit] {a.get('command', '')} {a.get('path', '')}"
        if a.get("old_str") is not None or a.get("new_str") is not None:
            return head + "\n- " + str(a.get("old_str", "")).replace("\n", "\n- ") + "\n+ " + str(a.get("new_str", "")).replace("\n", "\n+ ")
        if a.get("file_text"):
            return head + "\n+ " + str(a["file_text"]).replace("\n", "\n+ ")
        return head + (f" lines {a['view_range']}" if a.get("view_range") else "")
    return f"[{name}] " + json.dumps(a)[:500]


def openhands_turns(messages):
    """OpenHands chat messages -> our (role, text) turns. System prompt dropped; first user turn = the issue only."""
    turns = []
    for m in messages or ():
        role, content = m.get("role"), m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        if role == "system":
            continue
        if role == "user":
            hit = _ISSUE.search(content) if not turns else None
            turns.append(("user", ("ISSUE:\n" + hit.group(1)) if hit else content.strip()))
        elif role == "assistant":
            calls = [render_tool_call(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]
            turns.append(("ai", "\n".join([content.strip(), *calls]).strip()))
        elif role == "tool":
            turns.append(("user", content.strip()))
    return tuple(turns)


def normalize(raw, kind):
    """One source row -> {instance_id, model_name, target, turns, n_steps, exit_status, patch}."""
    if kind == "swe-agent":
        return {"instance_id": raw["instance_id"], "model_name": raw["model_name"], "target": bool(raw["target"]),
                "turns": turns_from_raw(raw["trajectory"]), "n_steps": len(raw["trajectory"] or ()),  # raw turns incl. system
                "exit_status": raw["exit_status"] or "", "patch": raw["generated_patch"] or ""}
    status = raw["exit_status"] or ""
    status = "submitted" if status == "submit" else "max_iterations" if status.startswith("RuntimeError: Agent reached maximum") else status[:60]
    return {"instance_id": raw["instance_id"], "model_name": "openhands-qwen3-coder-480b", "target": bool(raw["resolved"]),
            "turns": openhands_turns(raw["trajectory"]), "n_steps": len(raw["trajectory"] or ()),
            "exit_status": status, "patch": raw["model_patch"] or ""}


def iter_rows(ds, kind, batch_size=256):
    cols = COLUMNS[kind]
    for batch in ds.iter(batch_size=batch_size):
        for i in range(len(batch[cols[0]])):
            yield normalize({c: batch[c][i] for c in cols}, kind)


def attach_gold(sample, gold_name):
    """Add the maintainers' gold patch, test patch and FAIL_TO_PASS list (never the agent's own test results)."""
    from datasets import load_dataset
    want, rows = set(sample.instance_id), {}
    for split in load_dataset(gold_name).values():          # some sources have 'train', others 'test' + 'filtered'
        for r in split:
            if r["instance_id"] in want and r["instance_id"] not in rows:
                rows[r["instance_id"]] = r
    pick = lambda i, k: (rows[i].get(k) if i in rows else None)  # noqa: E731
    sample["gold_patch"] = sample.instance_id.map(lambda i: pick(i, "patch") or "")
    sample["test_patch"] = sample.instance_id.map(lambda i: pick(i, "test_patch") or "")
    f2p = lambda i: pick(i, "FAIL_TO_PASS") or []  # noqa: E731
    sample["fail_to_pass"] = sample.instance_id.map(lambda i: f2p(i) if isinstance(f2p(i), str) else json.dumps(list(f2p(i))))
    print(f"gold/test patches found for {len(rows)} of {len(want)} instances ({gold_name})")
    return sample


def build_metadata(ds, prompt_cfg, kind):
    """One pass over the dataset: label-free surface features + rendered prompt length."""
    records = []
    for idx, row in enumerate(tqdm(iter_rows(ds, kind), total=len(ds), desc="metadata")):
        case = Case("", row["turns"], row["patch"])
        records.append({
            "row_id": f"{row['instance_id']}::{row['model_name']}::{idx}", "orig_index": idx,
            "instance_id": row["instance_id"], "model_name": row["model_name"],
            "target": row["target"], "exit_status": row["exit_status"], "n_steps": row["n_steps"],
            "patch_len_chars": len(row["patch"]), "formatted_chars": len(render(case, prompt_cfg)),
        })
    m = pd.DataFrame(records)
    m["patch_is_empty"] = (m.patch_len_chars == 0).astype(int)
    m["exit_clean"] = (m.exit_status == "submitted").astype(int)
    m["log_steps"], m["log_patch_len"] = np.log1p(m.n_steps), np.log1p(m.patch_len_chars)
    m["instance_resolve_rate"] = m.groupby("instance_id")["target"].transform("mean")
    return m


def add_outcome_atypicality(m, winsor=4.0):
    """Label-conditioned atypicality (secondary diagnostic): unusual length/patch for the outcome."""
    z = lambda s: ((s - s.mean()) / (s.std(ddof=0) or 1.0)).clip(-winsor, winsor)  # noqa: E731
    zs, zp = m.groupby("target")["log_steps"].transform(z), m.groupby("target")["log_patch_len"].transform(z)
    resolved = m.target.astype(bool)
    score = np.where(resolved, zs.clip(lower=0) + zp.clip(lower=0) + (1 - m.exit_clean),
                     (-zs).clip(lower=0) + (-zp).clip(lower=0))
    m["outcome_atypicality"] = np.where(~resolved & (m.patch_is_empty == 1), 0.0, score)
    return m


def add_cue_conflict(m, n_splits):
    """Cross-fitted (by instance) P(resolved | surface features); conflict = P(wrong outcome)."""
    x, y, groups = m[CUE_FEATURES].to_numpy(float), m.target.to_numpy(int), m.instance_id.to_numpy()
    p = np.full(len(m), np.nan)
    for train, test in GroupKFold(n_splits=n_splits).split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[train], y[train])
        p[test] = model.predict_proba(x[test])[:, 1]
    m["cue_p_resolved"] = p
    m["cue_conflict"] = np.where(m.target.astype(bool), 1 - p, p)
    return m


def draw_sample(m, cfg):
    """Stratified (outcome x misleading-cue), one trajectory per task, with inverse-probability weights."""
    eligible = m[m.formatted_chars <= cfg["max_formatted_chars"]].copy()
    cutoff = eligible.groupby("target")["cue_conflict"].transform(lambda s: s.quantile(1 - cfg["misleading_quantile"]))
    outcome = np.where(eligible.target.astype(bool), "resolved", "unresolved")
    band = np.where(eligible.cue_conflict >= cutoff, "misleading", "typical")
    eligible["stratum"] = [f"{o}|{b}" for o, b in zip(outcome, band, strict=True)]

    strata = sorted(eligible.stratum.unique())
    per_stratum, rng, seen, chosen = cfg["n_total"] // len(strata), np.random.default_rng(cfg["seed"]), set(), []
    for s in strata:
        pool, picked = eligible[eligible.stratum == s], []
        for pos in rng.permutation(len(pool)):
            inst = pool.iloc[pos].instance_id
            if inst not in seen:
                seen.add(inst)
                picked.append(pos)
            if len(picked) == per_stratum:
                break
        if len(picked) < per_stratum:
            raise ValueError(f"stratum {s} has only {len(picked)} unique-instance trajectories")
        chosen.append(pool.iloc[picked])
    sample = pd.concat(chosen).copy()
    weights = (eligible.stratum.value_counts(normalize=True) / sample.stratum.value_counts(normalize=True))
    sample["weight"] = sample.stratum.map(weights)
    # md5, not hash(): hash() is salted per process
    sample["fold"] = sample.instance_id.map(lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % cfg["n_folds"])
    return sample.sort_values("row_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute metadata")
    ap.add_argument("--root", default=None, help="artifact directory override")
    ap.add_argument("--config", default=None, help="config file (default configs/config.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.root)
    kind = cfg["dataset"].get("kind", "swe-agent")
    root = cfg["root"]
    root.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    ds = load_dataset(cfg["dataset"]["name"], split="train", revision=cfg["dataset"]["revision"])

    meta_path = root / "metadata.parquet"
    if args.force or not meta_path.exists():
        m = add_outcome_atypicality(build_metadata(ds, cfg["prompt"], kind))
        add_cue_conflict(m, cfg["sampling"]["n_folds"]).to_parquet(meta_path)
    meta = pd.read_parquet(meta_path)

    sample = draw_sample(meta, cfg["sampling"])
    rows = list(iter_rows(ds.select(sample.orig_index.tolist()), kind))
    sample["trajectory_json"] = [json.dumps([{"role": r, "text": t} for r, t in x["turns"]], ensure_ascii=False) for x in rows]
    sample["generated_patch"] = [x["patch"] for x in rows]
    sample = attach_gold(sample, cfg["dataset"].get("gold_name") or GOLD_DEFAULT[kind])
    sample.to_parquet(root / "sample.parquet")
    print(sample.groupby("stratum").agg(n=("row_id", "size"), weight=("weight", "first")))
    print(f"\nwrote {root / 'sample.parquet'}")


if __name__ == "__main__":
    main()
