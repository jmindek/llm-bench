#!/usr/bin/env python3
"""Summarize agent-benchmarks.csv into one ranking row per benchmark run.

Reads one row per (harness, task, repeat) from agent-benchmarks.csv and writes
agent-benchmark-summary.csv with one row per run_id:

    run_id, model_name, top_harness, top_harness_mh_value,
    runner_up, runner_up_mh_value, losers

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

SUMMARY_COLUMNS = [
    "run_id",
    "model_name",
    "top_harness",
    "top_harness_mh_value",
    "runner_up",
    "runner_up_mh_value",
    "losers",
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


def score_run(rows, wall_weight=0.6, input_weight=0.2, output_weight=0.2, penalty_factor=0.5):
    """Return {harness: mh_value} for one run's rows."""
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
            scores[h].append((m["pass_rate"] * penalty / cost_index) if cost_index > 0 else 0.0)

        # harnesses missing this task score 0 for it
        for h in harnesses:
            if h not in present:
                scores[h].append(0.0)

    return {h: (sum(v) / len(v) if v else 0.0) for h, v in scores.items()}


def summarize_rows(rows, wall_weight=0.6, input_weight=0.2, output_weight=0.2, penalty_factor=0.5):
    """Return summary dicts, one per run_id, sorted by run_id."""
    by_run = {}
    for r in rows:
        by_run.setdefault(str(r.get("run_id", "")), []).append(r)

    def run_sort_key(run_id):
        return (0, int(run_id)) if run_id.isdigit() else (1, run_id)

    summary = []
    for run_id in sorted(by_run, key=run_sort_key):
        run_rows = by_run[run_id]
        mh = score_run(
            run_rows,
            wall_weight=wall_weight,
            input_weight=input_weight,
            output_weight=output_weight,
            penalty_factor=penalty_factor,
        )
        # rank by score desc, then mean wall asc, then name
        wall_by_h = {}
        for h in mh:
            walls = [_to_float(r.get("wall_time_s")) for r in run_rows if r["harness"] == h]
            wall_by_h[h] = sum(walls) / len(walls) if walls else 0.0
        ranked = sorted(mh, key=lambda h: (-mh[h], wall_by_h.get(h, 0.0), h))

        top = ranked[0] if ranked else ""
        runner = ranked[1] if len(ranked) > 1 else ""
        losers = ranked[2:] if len(ranked) > 2 else []

        summary.append(
            {
                "run_id": run_id,
                "model_name": _run_model_name(run_rows),
                "top_harness": top,
                "top_harness_mh_value": round(mh.get(top, 0.0), 4),
                "runner_up": runner,
                "runner_up_mh_value": round(mh.get(runner, 0.0), 4) if runner else "",
                "losers": ";".join(losers),
                "_scores": {h: round(v, 4) for h, v in mh.items()},
            }
        )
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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Summarize agent benchmark results into a ranked summary CSV")
    p.add_argument("--in", dest="inp", default=str(DEFAULT_IN), help="Input agent-benchmarks.csv")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output summary CSV")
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
    summary = summarize_rows(
        rows,
        wall_weight=args.wall_weight,
        input_weight=args.input_weight,
        output_weight=args.output_weight,
        penalty_factor=args.penalty_factor,
    )
    write_summary(summary, args.out)
    print_summary(summary)
    print(f"\nSummary written to {os.path.expanduser(args.out)}")


if __name__ == "__main__":
    main()
