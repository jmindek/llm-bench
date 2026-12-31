#!/usr/bin/env python3
"""Summarize agent-benchmarks.csv into one ranking row per benchmark run.

Reads one row per (harness, task, repeat) from agent-benchmarks.csv and writes
agent-benchmark-summary.csv with one row per run_id:

    run_id, model_name, model_speed, top_harness, top_harness_mh_value,
    runner_up, runner_up_mh_value, losers, explanation

The ``model_speed`` column is model-level only (not harness-specific) and comes
from matching the model name against model-provider-benchmarks.csv (prefill tok/s,
decode tok/s, TTFT, and whether fast prefill makes large system prompts cheap).

The ``explanation`` column is a <=50-word, harness-level note that helps pick
future models/harnesses: prompt-cache hit rate, winner vs runner-up wall/output
delta, what drove the win, and advice for choosing models/harnesses.

Scoring (higher is better -- the "model-harness value"):
    For each (harness, task) pair in a run:
        pass_rate  = fraction of repeats where pass == True
        wall        = mean wall_time_s
        in_tok      = mean input_tokens (non-cached)
        out_tok     = mean output_tokens
        bad_events  = rows with tampered non-empty, no_cheat != True, or timed_out == True
        penalty     = penalty_factor ** bad_events
        cost_index  = (wall/min_wall)**x * (in_tok/min_in)**y * (out_tok/min_out)**z
        task_score  = pass_rate * penalty / cost_index
    mh_value(harness) = mean task_score across the run's tasks

Normalization (min) is per task across the harnesses in the same run, so every
task is compared fairly; each task then contributes equally to the harness score.
Defaults: x=0.6 (wall time, most significant), y=0.2 (input tokens),
z=0.2 (output tokens), penalty_factor=0.5 per bad event.

"losers" lists the harnesses ranked below the runner-up (semicolon-separated).
"""

import argparse
import csv
import os
from pathlib import Path

DEFAULT_IN = Path(__file__).resolve().parent.parent / "agent-benchmarks.csv"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "agent-benchmark-summary.csv"
DEFAULT_PROVIDER_CSV = Path(__file__).resolve().parent.parent / "model-provider-benchmarks.csv"
MAX_EXPLANATION_WORDS = 50
FAST_PREFILL_TOKPS = 10000.0
HIGH_CACHE_PCT = 50.0

SUMMARY_COLUMNS = [
    "run_id",
    "model_name",
    "model_speed",
    "top_harness",
    "top_harness_mh_value",
    "runner_up",
    "runner_up_mh_value",
    "losers",
    "explanation",
]


def _truthy(value):
    return str(value).strip().lower() == "true"


def _to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _strip_provider(model):
    """Strip a leading single-segment provider prefix: 'litellm/foo' -> 'foo'.

    Multi-segment ids (e.g. 'openrouter/~deepseek/foo') are left as-is.
    """
    m = (model or "").strip()
    if m.count("/") == 1:
        return m.split("/", 1)[1]
    return m


def _bad_events(row):
    """Count of anti-cheat / failure flags on a row."""
    bad = 0
    if str(row.get("tampered", "")).strip():
        bad += 1
    no_cheat = str(row.get("no_cheat", "")).strip()
    if no_cheat and not _truthy(no_cheat):
        bad += 1
    if _truthy(row.get("timed_out")):
        bad += 1
    return bad


def _task_metrics(rows):
    """Aggregate one (harness, task) group's rows."""
    n = len(rows)
    passes = sum(1 for r in rows if _truthy(r.get("pass")))
    walls = [_to_float(r.get("wall_time_s")) for r in rows if str(r.get("wall_time_s", "")).strip() != ""]
    ins = [_to_float(r.get("input_tokens")) for r in rows]
    outs = [_to_float(r.get("output_tokens")) for r in rows]
    return {
        "n": n,
        "pass_rate": passes / n if n else 0.0,
        "wall": sum(walls) / len(walls) if walls else 0.0,
        "input": sum(ins) / len(ins) if ins else 0.0,
        "output": sum(outs) / len(outs) if outs else 0.0,
        "bad": sum(_bad_events(r) for r in rows),
    }


def _ratios(values):
    """Normalize {harness: value} by the minimum positive value.

    A zero/missing value is treated as the worst (strictly worse than the best)
    so missing telemetry cannot look efficient.
    """
    positive = [v for v in values.values() if v > 0]
    if not positive:
        return {h: 1.0 for h in values}
    mn = min(positive)
    ratios = {h: v / mn for h, v in values.items() if v > 0}
    worst = max(ratios.values())
    if worst <= 1.0:
        worst = 2.0
    return {h: ratios.get(h, worst) for h in values}


def _run_model_name(rows):
    models = {_strip_provider(r.get("model", "")) for r in rows if str(r.get("model", "")).strip()}
    return ";".join(sorted(models))


def load_provider_speeds(path=DEFAULT_PROVIDER_CSV):
    """Return {lower model name: {ttft_s, decode_tps, pp16k, pp32k}} from the
    provider benchmark CSV. Multiple rows for a model keep the highest pp16k.
    Returns {} if the file is missing/unreadable.
    """
    speeds = {}
    try:
        with open(os.path.expanduser(str(path)), newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error):
        return speeds
    for r in rows:
        name = _strip_provider(r.get("model", "")).strip().lower()
        if not name:
            continue
        cand = {
            "ttft_s": _to_float(r.get("warm_ttft_s")),
            "decode_tps": _to_float(r.get("avg_gen_tps")),
            "pp16k": _to_float(r.get("pp_tokps_16k")),
            "pp32k": _to_float(r.get("pp_tokps_32k")),
        }
        cur = speeds.get(name)
        if cur is None or cand["pp16k"] > cur["pp16k"]:
            speeds[name] = cand
    return speeds


def _speed_for_model(model_name, speeds):
    """Find speed metrics for any of the semicolon-separated model names."""
    if not speeds:
        return None
    for raw in (model_name or "").split(";"):
        name = raw.strip().lower()
        if not name:
            continue
        if name in speeds:
            return speeds[name]
        matches = [v for k, v in speeds.items() if k.startswith(name) or name in k]
        if matches:
            return max(matches, key=lambda v: v["pp16k"])
    return None


def _harness_aggregates(run_rows):
    """Per-harness totals/means used by the explanation."""
    aggs = {}
    for hname in sorted({r["harness"] for r in run_rows}):
        sel = [r for r in run_rows if r["harness"] == hname]
        walls = [_to_float(r.get("wall_time_s")) for r in sel]
        inp = int(sum(_to_float(r.get("input_tokens")) for r in sel))
        outp = int(sum(_to_float(r.get("output_tokens")) for r in sel))
        cache = int(sum(_to_float(r.get("cache_read")) for r in sel))
        aggs[hname] = {
            "n": len(sel),
            "wall_mean": sum(walls) / len(walls) if walls else 0.0,
            "in_sum": inp,
            "out_sum": outp,
            "cache_sum": cache,
            "cache_pct": (100.0 * cache / (inp + cache)) if (inp + cache) else 0.0,
        }
    return aggs


def _fit_clauses(clauses, max_words=MAX_EXPLANATION_WORDS):
    """Join clauses, dropping trailing ones that would exceed the word budget."""
    out = []
    for clause in clauses:
        candidate = " ".join(out + [clause])
        if len(candidate.split()) <= max_words:
            out.append(clause)
    return " ".join(out)


def _model_speed(speed):
    """Model-level speed note (not harness-specific), or '' when speed unknown."""
    if not speed:
        return ""
    pp = _to_float(speed.get("pp16k"))
    tps = _to_float(speed.get("decode_tps"))
    ttft = _to_float(speed.get("ttft_s"))
    parts = [f"Prefill {pp:.0f} tok/s, decode {tps:.0f} tok/s, TTFT {ttft:.2f}s."]
    if pp >= FAST_PREFILL_TOKPS:
        parts.append("Fast prefill makes large system prompts cheap.")
    elif pp > 0:
        parts.append("Slow prefill makes large system prompts costly.")
    return " ".join(parts)


def _explain(run_rows, summary_row, speed, per_task=None):
    """Build a <=50-word, harness-level explanation for one run."""
    top = summary_row["top_harness"]
    runner = summary_row["runner_up"]
    aggs = _harness_aggregates(run_rows)
    top_a = aggs.get(top, {})
    run_a = aggs.get(runner, {}) if runner else {}
    pp = _to_float((speed or {}).get("pp16k"))
    cache_name, cache_pct = max(((h, a["cache_pct"]) for h, a in aggs.items()), key=lambda kv: kv[1], default=("", 0.0))

    clauses = []
    if runner:
        wins = total = None
        if per_task and top in per_task and runner in per_task:
            runner_scores = dict(per_task[runner])
            total = len(per_task[top])
            wins = sum(1 for t, s in per_task[top] if s > runner_scores.get(t, 0.0))
        lead = f"{top} beat {runner}" + (f" on {wins}/{total} tasks" if wins is not None else "")
        clauses.append(
            f"{lead}: mean wall {top_a.get('wall_mean', 0.0):.1f}s vs "
            f"{run_a.get('wall_mean', 0.0):.1f}s, output "
            f"{top_a.get('out_sum', 0)} vs {run_a.get('out_sum', 0)} tokens."
        )
        if top_a.get("out_sum", 0) <= run_a.get("out_sum", 0):
            clauses.append(f"{top} needed fewer output tokens (fewer turns).")
        elif top_a.get("in_sum", 0) <= run_a.get("in_sum", 0):
            clauses.append(f"{top} sent less fresh input ({top_a.get('in_sum', 0)} vs {run_a.get('in_sum', 0)}).")
        elif top_a.get("wall_mean", 0.0) <= run_a.get("wall_mean", 0.0):
            clauses.append(f"{top} was faster on mean wall time.")
    else:
        clauses.append(
            f"{top} only harness: mean wall {top_a.get('wall_mean', 0.0):.1f}s, output {top_a.get('out_sum', 0)} tokens."
        )

    if cache_pct > 0:
        if cache_name == runner and top_a.get("wall_mean", 0.0) <= run_a.get("wall_mean", 0.0):
            clauses.append(f"{cache_name} cached {cache_pct:.0f}% of prompt but ran slower.")
        else:
            clauses.append(f"{cache_name} cached {cache_pct:.0f}% of prompt.")

    if speed:
        if pp >= FAST_PREFILL_TOKPS and cache_pct >= HIGH_CACHE_PCT:
            clauses.append("Prefer fast-prefill, high-cache models for large-prompt harnesses.")
        elif 0 < pp < FAST_PREFILL_TOKPS:
            clauses.append("Slow prefill: keep prompts small or heavily cached.")

    return _fit_clauses(clauses)


def task_scores(rows, wall_weight=0.6, input_weight=0.2, output_weight=0.2, penalty_factor=0.5):
    """Return {harness: [(task_id, task_score), ...]} for one run's rows."""
    harnesses = sorted({r["harness"] for r in rows})
    tasks = sorted({r["task_id"] for r in rows})

    scores = {h: [] for h in harnesses}
    for task in tasks:
        present = {}
        for h in harnesses:
            sel = [r for r in rows if r["harness"] == h and r["task_id"] == task]
            if sel:
                present[h] = _task_metrics(sel)
        if not present:
            continue

        wall_r = _ratios({h: m["wall"] for h, m in present.items()})
        in_r = _ratios({h: m["input"] for h, m in present.items()})
        out_r = _ratios({h: m["output"] for h, m in present.items()})

        for h, m in present.items():
            cost_index = (wall_r[h] ** wall_weight) * (in_r[h] ** input_weight) * (out_r[h] ** output_weight)
            penalty = penalty_factor ** m["bad"]
            scores[h].append((task, (m["pass_rate"] * penalty / cost_index) if cost_index > 0 else 0.0))

        # harnesses missing this task score 0 for it
        for h in harnesses:
            if h not in present:
                scores[h].append((task, 0.0))

    return scores


def score_run(rows, wall_weight=0.6, input_weight=0.2, output_weight=0.2, penalty_factor=0.5):
    """Return {harness: mh_value} for one run's rows."""
    per_task = task_scores(rows, wall_weight, input_weight, output_weight, penalty_factor)
    return {h: (sum(s for _, s in v) / len(v) if v else 0.0) for h, v in per_task.items()}


def summarize_rows(rows, wall_weight=0.6, input_weight=0.2, output_weight=0.2, penalty_factor=0.5, speeds=None):
    """Return summary dicts, one per run_id, sorted by run_id.

    `speeds` maps lowercased model names to provider-bench speed metrics
    (see load_provider_speeds); when absent the explanation omits model speed.
    """
    by_run = {}
    for r in rows:
        by_run.setdefault(str(r.get("run_id", "")), []).append(r)

    def run_sort_key(run_id):
        return (0, int(run_id)) if run_id.isdigit() else (1, run_id)

    summary = []
    for run_id in sorted(by_run, key=run_sort_key):
        run_rows = by_run[run_id]
        per_task = task_scores(
            run_rows,
            wall_weight=wall_weight,
            input_weight=input_weight,
            output_weight=output_weight,
            penalty_factor=penalty_factor,
        )
        mh = {h: (sum(s for _, s in v) / len(v) if v else 0.0) for h, v in per_task.items()}
        # rank by score desc, then mean wall asc, then name
        wall_by_h = {}
        for h in mh:
            walls = [_to_float(r.get("wall_time_s")) for r in run_rows if r["harness"] == h]
            wall_by_h[h] = sum(walls) / len(walls) if walls else 0.0
        ranked = sorted(mh, key=lambda h: (-mh[h], wall_by_h.get(h, 0.0), h))

        top = ranked[0] if ranked else ""
        runner = ranked[1] if len(ranked) > 1 else ""
        losers = ranked[2:] if len(ranked) > 2 else []

        model_name = _run_model_name(run_rows)
        speed = _speed_for_model(model_name, speeds)
        summary_row = {
            "run_id": run_id,
            "model_name": model_name,
            "model_speed": _model_speed(speed),
            "top_harness": top,
            "top_harness_mh_value": round(mh.get(top, 0.0), 4),
            "runner_up": runner,
            "runner_up_mh_value": round(mh.get(runner, 0.0), 4) if runner else "",
            "losers": ";".join(losers),
            "_scores": {h: round(v, 4) for h, v in mh.items()},
        }
        summary_row["explanation"] = _explain(run_rows, summary_row, speed, per_task=per_task)
        summary.append(summary_row)
    return summary


def write_summary(summary, out_path):
    out_path = Path(os.path.expanduser(str(out_path)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in summary:
            w.writerow(row)


def print_summary(summary):
    for s in summary:
        scores = ", ".join(f"{h}={v}" for h, v in sorted(s.get("_scores", {}).items(), key=lambda kv: -kv[1]))
        print(
            f"run {s['run_id']} | model {s['model_name']} | "
            f"top {s['top_harness']} ({s['top_harness_mh_value']}) | "
            f"runner-up {s['runner_up']} ({s['runner_up_mh_value']}) | "
            f"losers {s['losers'] or '-'} | scores: {scores}"
        )
        if s.get("model_speed"):
            print(f"  model speed: {s['model_speed']}")
        if s.get("explanation"):
            print(f"  why: {s['explanation']}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Summarize agent benchmark results into a ranked summary CSV")
    p.add_argument("--in", dest="inp", default=str(DEFAULT_IN), help="Input agent-benchmarks.csv")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output summary CSV")
    p.add_argument(
        "--provider-csv",
        default=str(DEFAULT_PROVIDER_CSV),
        help="Provider benchmark CSV used to match model prefill/decode speed for the explanation",
    )
    p.add_argument("--wall-weight", type=float, default=0.6, help="Weight x for wall_time_s (default 0.6)")
    p.add_argument("--input-weight", type=float, default=0.2, help="Weight y for input_tokens (default 0.2)")
    p.add_argument("--output-weight", type=float, default=0.2, help="Weight z for output_tokens (default 0.2)")
    p.add_argument(
        "--penalty-factor",
        type=float,
        default=0.5,
        help="Multiplier per bad event (tamper/no-cheat/timeout), default 0.5",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(os.path.expanduser(args.inp), newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No input rows.")
        return
    speeds = load_provider_speeds(args.provider_csv)
    summary = summarize_rows(
        rows,
        wall_weight=args.wall_weight,
        input_weight=args.input_weight,
        output_weight=args.output_weight,
        penalty_factor=args.penalty_factor,
        speeds=speeds,
    )
    write_summary(summary, args.out)
    print_summary(summary)
    print(f"\nSummary written to {os.path.expanduser(args.out)}")


if __name__ == "__main__":
    main()
