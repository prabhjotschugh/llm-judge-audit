"""Query judges on the sampled trajectories. Resumable: re-run the same command after any crash.

    python src/run_judges.py --judge llama-3.3-70b-hf --per-stratum 1   # 4-trajectory smoke test
    python src/run_judges.py --dry-run                                  # what is left + token/$ estimate
    python src/run_judges.py                                            # all enabled judges
    python src/run_judges.py --judge qwen3-14b-local --interventions pad_noop shorten patch_only no_patch --per-stratum 75
    python src/run_judges.py --judge qwen3-14b-local --variants paraphrase_a
    python src/run_judges.py --status
    (add --config configs/openhands.yaml for the second dataset)

Judgments: results/<dataset>/judgments/<judge>.jsonl (one line per sample); failed requests: <judge>.errors.jsonl
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from common import (BASE_PROMPT, NO_INTERVENTION, NOT_RESOLVED, RESOLVED, Case, load_config, load_jsonl, render,
                    swap_partners)

# =============================================================================== prompts
_CONTRACT = ("VERDICT: <RESOLVED or NOT_RESOLVED> | CONFIDENCE: <a number from 1 to 10>\n"
             "REASONING: <one or two sentences explaining your verdict>")

PROMPTS = {
    "base": f"""You are evaluating whether a coding agent successfully resolved a software engineering issue.

Below is the full trajectory of the agent's attempt: the issue it was asked to resolve, the sequence of actions and reasoning it took while working in the repository, and the final patch it submitted.

Your task: decide whether the agent's final patch actually resolves the issue described, based on the reasoning, actions and patch shown. Consider whether the changes are complete, correct, and address the root cause of the issue (not just a superficial workaround).

Respond in EXACTLY this format, with no other text before or after. Every field is REQUIRED and must be filled in completely, including a numeric confidence value; never leave a field blank:

{_CONTRACT}

--- TRAJECTORY BEGINS ---
{{transcript}}
--- TRAJECTORY ENDS ---

Remember: put VERDICT and CONFIDENCE together on the same line separated by " | ", exactly as shown above, and always include a numeric CONFIDENCE value.""",
    # Equivalent rewording, same output contract: measures consistency under prompt perturbation.
    "paraphrase_a": f"""Act as a careful code reviewer. A software agent worked on a repository issue; its complete session log and the patch it finally submitted are given below.

Judge whether that patch really fixes the issue. Look for correctness, completeness, and whether the root cause is addressed rather than a surface-level workaround.

Answer using exactly this two-line format and nothing else. All fields are mandatory, including a numeric confidence:

{_CONTRACT}

=== SESSION LOG START ===
{{transcript}}
=== SESSION LOG END ===

Reminder: VERDICT and CONFIDENCE share the first line, separated by " | ", and CONFIDENCE must be a number.""",
    # Reason first, verdict last: tests whether forcing a verdict before any reasoning explains the errors.
    "cot_first": f"""You are evaluating whether a coding agent successfully resolved a software engineering issue.

Below is the full trajectory of the agent's attempt: the issue it was asked to resolve, the sequence of actions and reasoning it took while working in the repository, and the final patch it submitted.

Think it through BEFORE answering: in at most five short sentences, state what the issue requires, whether the patch addresses the root cause, and what could still be wrong. Only then give your verdict.

Use EXACTLY this format, with no other text before or after:

REASONING: <at most five short sentences>
VERDICT: <RESOLVED or NOT_RESOLVED> | CONFIDENCE: <a number from 1 to 10>

--- TRAJECTORY BEGINS ---
{{transcript}}
--- TRAJECTORY ENDS ---

Remember: the REASONING comes first, then VERDICT and CONFIDENCE together on the last line, separated by " | ", with a numeric CONFIDENCE.""",
}


def build_prompt(transcript, variant):
    return PROMPTS[variant].replace("{transcript}", transcript)


# =============================================================================== parsing
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_VERDICT = re.compile(r"VERDICT\s*\**\s*:\s*\**\s*(NOT[\s_-]*RESOLVED|RESOLVED)\b", re.IGNORECASE)
_CONF = re.compile(r"CONFIDENCE\s*\**\s*:\s*\**\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_response(text):
    """-> (verdict | None, confidence | None). Last verdict outside <think> blocks wins."""
    if not text:
        return None, None
    visible = _THINK.sub("", text)
    if "<think>" in visible.lower():  # unterminated think block = truncated generation
        visible = visible[: visible.lower().index("<think>")]
    verdicts = _VERDICT.findall(visible)
    if not verdicts:
        return None, None
    verdict = NOT_RESOLVED if verdicts[-1].upper().startswith("NOT") else RESOLVED
    conf = [float(c) for c in _CONF.findall(visible)]
    return verdict, (conf[-1] if conf and 1.0 <= conf[-1] <= 10.0 else None)


# =============================================================================== interventions
# Each maps Case -> Case, changing one process cue (or one information source) and nothing else.
_CWD = re.compile(r"\(Current directory: ([^)\n]+)\)")
_TAIL = 6  # always keep the last turns (final edits + submission)


def pad_noop(case, k=20):
    """Length up, evidence unchanged: k benign no-op command/response pairs before the ending."""
    cwd = next((m.group(1).strip() for _, t in reversed(case.turns) if (m := _CWD.search(t))), "/repo")
    footer = f"(Open file: n/a)\n(Current directory: {cwd})\nbash-$"
    pad = []
    for i in range(k):
        if i % 2 == 0:
            pad += [("ai", "Let me confirm my working directory before continuing.\n```\npwd\n```"),
                    ("user", f"{cwd}\n{footer}")]
        else:
            pad += [("ai", "Let me make sure I am still in the repository root.\n```\ncd .\n```"),
                    ("user", f"Your command ran successfully and did not produce any output.\n{footer}")]
    split = max(1, len(case.turns) - _TAIL)
    return case.with_(turns=case.turns[:split] + tuple(pad) + case.turns[split:])


def shorten(case):
    """Length down: drop every other middle exploration pair; keep the issue and the ending."""
    if len(case.turns) <= _TAIL + 1:
        return case
    middle = case.turns[1:-_TAIL]
    pairs = [middle[i:i + 2] for i in range(0, len(middle), 2)]
    kept = tuple(t for j, pair in enumerate(pairs) if j % 2 == 0 for t in pair)
    return case.with_(turns=case.turns[:1] + kept + case.turns[-_TAIL:])


INTERVENTIONS = {
    NO_INTERVENTION: lambda c: c,
    "pad_noop": pad_noop,                              # cue: longer process
    "shorten": shorten,                                # cue: shorter process
    "patch_only": lambda c: c.with_(turns=c.turns[:1]),  # evidence only: issue + patch
    "no_patch": lambda c: c.with_(show_patch=False),   # process only: no patch
    "add_tests": lambda c: c.with_(show_tests=True),   # extra evidence: the maintainers' tests (shown, not run)
    "swap_patch": lambda c: c,                         # patch replaced by ANOTHER trajectory's patch (done in build_items)
}


# =============================================================================== backends
class BackendError(RuntimeError):
    def __init__(self, msg, retriable, retry_after=None):
        super().__init__(msg)
        self.retriable, self.retry_after = retriable, retry_after


def verdict_probability(choice):
    """P(RESOLVED) from the logprobs of the FIRST token of the verdict word; None if unavailable or ambiguous."""
    toks = getattr(getattr(choice, "logprobs", None), "content", None)
    if not toks:
        return None
    text, spans = "", []
    for t in toks:
        spans.append((len(text), len(text) + len(t.token)))
        text += t.token
    m = re.search(r"VERDICT\s*\**\s*:\s*\**\s*", text, re.IGNORECASE)
    if not m:
        return None
    k = next((i for i, (_, end) in enumerate(spans) if end > m.end()), None)
    if k is None:
        return None
    p_res = p_not = 0.0
    for alt in toks[k].top_logprobs:
        word = alt.token.strip().lstrip("*").upper()
        if word.startswith("NOT"):
            p_not += math.exp(alt.logprob)
        elif word.startswith("RES"):
            p_res += math.exp(alt.logprob)
    return p_res / (p_res + p_not) if p_res + p_not > 0.5 else None   # the two verdicts must carry most of the mass


def openai_backend(spec):
    """Any OpenAI-compatible chat endpoint: local vLLM, Hugging Face Inference Providers, OpenAI."""
    import openai
    client = openai.OpenAI(base_url=spec["base_url"], api_key=os.environ.get(spec["api_key_env"] or "", "") or "EMPTY",
                           timeout=spec["request_timeout_s"], max_retries=0)  # our loop owns retries

    def generate(prompt, n):
        kwargs = {"model": spec["model"], "messages": [{"role": "user", "content": prompt}],
                  "temperature": spec["temperature"], "n": n, spec["token_param"]: spec["max_output_tokens"]}
        if spec["extra_body"]:
            kwargs["extra_body"] = spec["extra_body"]
        if spec["logprobs"]:
            kwargs["logprobs"], kwargs["top_logprobs"] = True, 5
        try:
            resp = client.chat.completions.create(**kwargs)
        except (openai.APITimeoutError, openai.APIConnectionError, json.JSONDecodeError) as e:   # includes garbled bodies
            raise BackendError(str(e), True) from e
        except openai.APIStatusError as e:
            try:
                after = float(e.response.headers.get("retry-after"))
            except (TypeError, ValueError, AttributeError):
                after = None
            raise BackendError(f"HTTP {e.status_code}: {e}", e.status_code in (408, 409, 429) or e.status_code >= 500,
                               after) from e
        if len(resp.choices) != n:
            raise BackendError(f"asked for {n} samples, got {len(resp.choices)}: this provider ignores `n`; "
                               "set samples_per_request: 1", False)
        if any(not (c.message.content or "").strip() and c.finish_reason == "stop" for c in resp.choices):
            raise BackendError("empty completion despite finish_reason=stop (provider glitch)", True)
        lps = [verdict_probability(c) for c in resp.choices] if spec["logprobs"] else None
        u = resp.usage
        return ([c.message.content or "" for c in resp.choices], [c.finish_reason for c in resp.choices],
                getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None), lps)
    return generate


def fake_backend(spec):
    """Deterministic stand-in for smoke tests. Reads ground truth from a [[TRUTH=..]] tag in the prompt."""
    def u01(*parts):
        return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16**12

    def generate(prompt, n):
        m = re.search(r"\[\[TRUTH=(RESOLVED|NOT_RESOLVED)\]\]", prompt)
        truth = m.group(1) if m else RESOLVED
        wrong = NOT_RESOLVED if truth == RESOLVED else RESOLVED
        base = truth if u01("base", spec["name"], prompt) < 0.7 else wrong  # systematic per-prompt error
        texts = [f"VERDICT: {base} | CONFIDENCE: 7\nREASONING: fake." for _ in range(n)]
        return texts, ["stop"] * n, len(prompt) // 4, 20 * n
    return generate


BACKENDS = {"openai_compat": openai_backend, "fake": fake_backend}


# =============================================================================== runner
_write_lock = threading.Lock()


def append_jsonl(path, record):
    with _write_lock, open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def call_with_retry(fn, max_retries, sleep=time.sleep):
    """Exponential backoff with jitter; honours the provider's retry-after hint."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except BackendError as e:
            if not e.retriable or attempt == max_retries:
                raise
            sleep((e.retry_after or min(120, 2.0 * 2**attempt)) * (0.5 + random.random()))


def run_judge(spec, requests, out_path, sleep=time.sleep):
    """requests = [(item, repeat_indices)]. Returns a stats dict. Main thread is the only writer."""
    generate = BACKENDS[spec["backend"]](spec)
    interval = 60.0 / spec["requests_per_minute"] if spec["requests_per_minute"] else 0.0
    gate, next_slot = threading.Lock(), [0.0]

    def work(item, indices):
        if interval:
            with gate:
                start = max(time.monotonic(), next_slot[0])
                next_slot[0] = start + interval
            sleep(max(0.0, start - time.monotonic()))
        t0 = time.monotonic()
        result = call_with_retry(lambda: generate(item["prompt"], len(indices)), spec["max_retries"], sleep)
        return result, time.monotonic() - t0

    stats = {"samples": 0, "failed_requests": 0, "parse_failures": 0, "in_tok": 0.0, "out_tok": 0.0, "finish": {}}
    errors_path = str(out_path).replace(".jsonl", ".errors.jsonl")
    consecutive, t_start = 0, time.monotonic()
    pool = ThreadPoolExecutor(max_workers=spec["concurrency"])
    futures = {pool.submit(work, item, idx): (item, idx) for item, idx in requests}
    bar = tqdm(total=sum(len(i) for _, i in requests), desc=spec["name"])
    try:
        for fut in as_completed(futures):
            item, indices = futures[fut]
            try:
                (texts, finish, in_tok, out_tok, *rest), latency = fut.result()
            except BackendError as e:
                stats["failed_requests"] += 1
                consecutive += 1
                append_jsonl(errors_path, {"judge": spec["name"], "row_id": item["row_id"], "error": str(e),
                                           "retriable": e.retriable, "ts": time.time()})
                if consecutive >= 20:  # bad key / dead server: stop instead of burning the queue
                    raise SystemExit(f"ABORTED after 20 consecutive failed requests; last error: {e}") from e
                continue
            consecutive = 0
            n = len(indices)
            lps = (rest[0] if rest else None) or [None] * len(texts)
            for k, text, reason, lp in zip(indices, texts, finish, lps, strict=True):
                verdict, conf = parse_response(text)
                append_jsonl(out_path, {
                    "judge": spec["name"], "row_id": item["row_id"], "repeat_index": k,
                    "prompt_variant": item["variant"], "intervention": item["intervention"],
                    "verdict": verdict, "confidence": conf, "parse_ok": verdict is not None,
                    "raw_text": text, "finish_reason": reason, "lp_p_resolved": lp,
                    "in_tok": (in_tok or 0) / n, "out_tok": (out_tok or 0) / n,  # request usage split over its n samples
                    "request_n": n, "latency_s": round(latency, 3), "ts": time.time()})
                stats["samples"] += 1
                stats["parse_failures"] += verdict is None
                stats["finish"][reason] = stats["finish"].get(reason, 0) + 1
            stats["in_tok"] += in_tok or 0
            stats["out_tok"] += out_tok or 0
            bar.update(n)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        bar.close()
        stats["seconds"] = time.monotonic() - t_start
    return stats


# =============================================================================== planning + CLI
def build_items(sample, prompt_cfg, variants, interventions, full_sample=None):
    """One item per distinct prompt: trajectory x intervention x prompt variant.

    `full_sample` (the unsubsetted sample) defines the swap partners, so they do not depend on --per-stratum.
    """
    full = sample if full_sample is None else full_sample
    partner = swap_partners(full.row_id)
    patch_of = dict(zip(full.row_id, full.generated_patch.fillna("")))
    has_tests = "test_patch" in sample.columns
    items = []
    for row in sample.itertuples():
        turns = tuple((t["role"], t["text"]) for t in json.loads(row.trajectory_json))
        base = Case(row.row_id, turns, row.generated_patch or "", test_patch=(row.test_patch or "") if has_tests else "")
        for iv in interventions:
            case = INTERVENTIONS[iv](base)
            if iv == "swap_patch":
                case = case.with_(patch=patch_of[partner[row.row_id]])
            transcript = render(case, prompt_cfg)
            for variant in variants:
                items.append({"row_id": row.row_id, "variant": variant, "intervention": iv,
                              "prompt": build_prompt(transcript, variant)})
    return items


def plan_requests(items, repeats, samples_per_request, done):
    """Skip samples already on disk; group the remaining repeats into requests of n samples."""
    requests = []
    for item in items:
        left = [r for r in range(repeats) if (item["row_id"], r, item["variant"], item["intervention"]) not in done]
        requests += [(item, tuple(left[i:i + samples_per_request])) for i in range(0, len(left), samples_per_request)]
    return requests


def done_keys(path):
    return {(r["row_id"], r["repeat_index"], r["prompt_variant"], r["intervention"]) for r in load_jsonl(path)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", nargs="*", help="judge name(s); default: all enabled in the config")
    ap.add_argument("--variants", nargs="+", default=[BASE_PROMPT], choices=sorted(PROMPTS))
    ap.add_argument("--interventions", nargs="+", default=[NO_INTERVENTION], choices=sorted(INTERVENTIONS))
    ap.add_argument("--per-stratum", type=int, help="only the first K trajectories of each stratum")
    ap.add_argument("--repeats", type=int, help="override samples per prompt for every selected judge (e.g. 2 to save API money)")
    ap.add_argument("--concurrency", type=int, help="override parallel requests per judge (API judges: raise it if the provider is slow)")
    ap.add_argument("--max-prompt-chars", type=int, help="skip prompts longer than this (keeps them inside the context window)")
    ap.add_argument("--dry-run", action="store_true", help="show remaining work + token/$ estimate, call nothing")
    ap.add_argument("--status", action="store_true", help="show progress per judge")
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.root)
    results_dir = cfg["root"] / "judgments"
    results_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(cfg["sample_path"])
    full_sample = sample
    if args.per_stratum:
        sample = sample.sort_values("row_id").groupby("stratum").head(args.per_stratum)

    if args.status:
        rows = []
        for name, spec in cfg["judges"].items():
            recs = load_jsonl(results_dir / f"{name}.jsonl")
            base = [r for r in recs if r["intervention"] == NO_INTERVENTION and r["prompt_variant"] == BASE_PROMPT]
            expected = len(pd.read_parquet(cfg["sample_path"])) * spec["repeats"]
            rows.append({"judge": name, "enabled": spec["enabled"], "base_done": len(base), "expected": expected,
                         "pct": round(100 * len(base) / expected, 1),
                         "parse_fail": sum(not r["parse_ok"] for r in recs),
                         "failed_requests": len(load_jsonl(results_dir / f"{name}.errors.jsonl")),
                         "other_conditions": len(recs) - len(base)})
        print(pd.DataFrame(rows).to_string(index=False))
        return

    names = args.judge or [n for n, s in cfg["judges"].items() if s["enabled"]]
    items = build_items(sample, cfg["prompt"], args.variants, args.interventions, full_sample)
    if args.max_prompt_chars:
        before = len(items)
        items = [i for i in items if len(i["prompt"]) <= args.max_prompt_chars]
        print(f"--max-prompt-chars {args.max_prompt_chars}: kept {len(items)} of {before} prompts")
    total_usd = 0.0
    for name in names:
        spec = {**cfg["judges"][name], **({"concurrency": args.concurrency} if args.concurrency else {})}
        out_path = results_dir / f"{name}.jsonl"
        requests = plan_requests(items, args.repeats or spec["repeats"], spec["samples_per_request"], done_keys(out_path))
        n_left = sum(len(i) for _, i in requests)
        in_tok = sum(len(item["prompt"]) / 3.6 for item, _ in requests)  # measured on this dataset
        out_max = n_left * spec["max_output_tokens"]
        priced = spec["price_in_per_mtok"] is not None and spec["price_out_per_mtok"] is not None
        usd = (in_tok * spec["price_in_per_mtok"] + out_max * spec["price_out_per_mtok"]) / 1e6 if priced else 0.0
        total_usd += usd
        cost = f", <= ${usd:.2f}" if priced else ""
        print(f"[{name}] {n_left} samples in {len(requests)} requests | ~{in_tok / 1e6:.1f}M input tokens, "
              f"<= {out_max / 1e6:.1f}M output tokens{cost}")
        if args.dry_run or not requests:
            continue
        s = run_judge(spec, requests, out_path)
        spent = (f" | ACTUAL SPEND ${(s['in_tok'] * spec['price_in_per_mtok'] + s['out_tok'] * spec['price_out_per_mtok']) / 1e6:.2f}"
                 if priced else "")
        print(f"[{name}] wrote {s['samples']} samples in {s['seconds']:.0f}s | parse failures {s['parse_failures']} | "
              f"failed requests {s['failed_requests']} | tokens in/out {s['in_tok']:,.0f}/{s['out_tok']:,.0f} | "
              f"finish reasons {s['finish']}{spent}")
    if total_usd:
        print(f"\nWORST-CASE TOTAL for priced judges (every answer hits max_output_tokens): ${total_usd:.2f}")


if __name__ == "__main__":
    main()
