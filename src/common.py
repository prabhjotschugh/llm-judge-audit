"""Shared helpers: config loading, and the single place where judge-visible text is built."""

import contextlib
import json
import os
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent   # repository root
RESOLVED, NOT_RESOLVED = "RESOLVED", "NOT_RESOLVED"
BASE_PROMPT, NO_INTERVENTION = "base", "none"

_DEFAULTS = {
    "root": "results/swe_agent",
    "sample_root": None,        # folder holding sample.parquet, if another run of the same dataset already has it
    "repeats": 5,
    "dataset": {"name": "nebius/SWE-agent-trajectories", "revision": None},
    "sampling": {"n_total": 600, "seed": 20261116, "max_formatted_chars": 80000,
                 "misleading_quantile": 0.25, "n_folds": 5},
    "prompt": {"max_chars_per_turn": 2000, "first_turn_chars": None, "show_patch": True, "max_patch_chars": 6000},
}
JUDGE_DEFAULTS = {
    "enabled": True, "base_url": None, "api_key_env": None, "temperature": 1.0,
    "max_output_tokens": 1024, "token_param": "max_tokens", "samples_per_request": 1,
    "concurrency": 4, "requests_per_minute": None, "max_retries": 6, "request_timeout_s": 600.0,
    "repeats": None, "extra_body": {}, "logprobs": False,
    "price_in_per_mtok": None, "price_out_per_mtok": None,
}


def load_dotenv():
    """Read KEY=VALUE lines from .env in the repository root, if present. Real environment variables win."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _read_yaml(path):
    """Read a config; `base: other.yaml` overlays this file on another (recursively)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    if "base" in raw:
        base = _read_yaml(path.parent / raw.pop("base"))
        for k, v in raw.items():
            base[k] = {**base.get(k, {}), **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
        raw = base
    return raw


def load_config(path=None, root=None):
    """Load configs/config.yaml, fill defaults, validate judges. Returns a plain dict."""
    load_dotenv()
    raw = _read_yaml(Path(path or ROOT / "configs" / "config.yaml"))
    cfg = {k: (dict(v, **raw.get(k, {})) if isinstance(v, dict) else raw.get(k, v))
           for k, v in _DEFAULTS.items()}
    cfg["root"] = Path(root) if root else ROOT / cfg["root"]
    cfg["sample_path"] = (ROOT / cfg["sample_root"] if cfg["sample_root"] and not root else cfg["root"]) / "sample.parquet"
    judges = {}
    for spec in raw.get("judges", []):
        unknown = set(spec) - set(JUDGE_DEFAULTS) - {"name", "backend", "model", "notes"}
        if unknown:
            raise ValueError(f"judge {spec.get('name')}: unknown keys {sorted(unknown)}")
        if spec["backend"] not in ("openai_compat", "fake"):
            raise ValueError(f"judge {spec['name']}: unknown backend {spec['backend']}")
        judges[spec["name"]] = {**JUDGE_DEFAULTS, **spec}
        if judges[spec["name"]]["repeats"] is None:
            judges[spec["name"]]["repeats"] = cfg["repeats"]
    cfg["judges"] = judges
    return cfg


def load_jsonl(path):
    """Read a JSONL file, skipping a half-written trailing line."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return rows


# ------------------------------------------------------------------ transcript rendering
@dataclass(frozen=True)
class Case:
    """Everything about one trajectory a judge may see. turns = ((role, text), ...)."""
    row_id: str
    turns: tuple
    patch: str
    show_patch: bool = True
    test_patch: str = ""        # maintainer-written tests for the issue (never the agent's test results)
    show_tests: bool = False

    def with_(self, **changes):
        return replace(self, **changes)


def turns_from_raw(raw_turns):
    """Keep user/agent turns, drop the boilerplate system prompt."""
    return tuple((t["role"], (t.get("text") or "").strip())
                 for t in (raw_turns or ()) if t.get("role") in ("user", "ai"))


def _truncate(text, limit):
    return text if len(text) <= limit else f"{text[:limit]}\n...[TRUNCATED, {len(text) - limit} more characters]..."


_HUNK = re.compile(r"(?m)^(?=diff --git )")
_TESTISH = re.compile(r"(^|/)(tests?|testing)/|(^|/)(test_|reproduce|repro|debug|verify|demo|example)[^/]*$|_test\.[a-z]+$")


def source_first(patch):
    """Reorder a diff so edits to existing source files come first and scratch/test files last.

    Uses only the diff itself (never the gold patch), so it cannot leak the answer.
    """
    def rank(block):
        name = re.match(r"diff --git a/\S+ b/(\S+)", block)
        head = block.split("\n@@", 1)[0]
        new, testish = "new file mode" in head, bool(name and _TESTISH.search(name.group(1)))
        source = bool(name and name.group(1).endswith(".py"))
        return (testish, new, not source)
    blocks = [b if b.endswith("\n") else b + "\n" for b in _HUNK.split(patch) if b.strip()]
    return "".join(sorted(blocks, key=rank)).strip()


def render(case, prompt_cfg):
    """Render a case as the transcript block inserted into the prompt."""
    labels = {"user": "ENVIRONMENT / USER TURN", "ai": "AGENT TURN"}
    counts = {"user": 0, "ai": 0}
    blocks = []
    for i, (role, text) in enumerate(case.turns):
        counts[role] += 1
        limit = (prompt_cfg.get("first_turn_chars") or prompt_cfg["max_chars_per_turn"]) if i == 0 else prompt_cfg["max_chars_per_turn"]
        blocks.append(f"[{labels[role]} {counts[role]}]\n{_truncate(text, limit)}")
    if prompt_cfg["show_patch"] and case.show_patch:
        patch = case.patch.strip()
        if prompt_cfg.get("patch_order") == "source_first":
            patch = source_first(patch)
        body = _truncate(patch, prompt_cfg["max_patch_chars"]) if patch else "(the agent produced no patch)"
        blocks.append(f"[FINAL PATCH SUBMITTED BY THE AGENT]\n{body}")
    if case.show_tests and case.test_patch.strip():
        blocks.append("[TESTS ADDED BY THE MAINTAINERS FOR THIS ISSUE (shown for reference; they were NOT run)]\n"
                      + _truncate(case.test_patch.strip(), prompt_cfg["max_patch_chars"]))
    return "\n\n".join(blocks)


def swap_partners(row_ids, seed=0):
    """Deterministic derangement: every trajectory is paired with a DIFFERENT trajectory (one single cycle)."""
    order = sorted(row_ids)
    random.Random(seed).shuffle(order)
    return {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
