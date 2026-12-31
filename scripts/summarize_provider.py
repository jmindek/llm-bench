#!/usr/bin/env python3
"""Summarize model-provider-benchmarks.csv into one ranking row per benchmark run.

Reads one row per (provider, model) from model-provider-benchmarks.csv and
writes model-provider-benchmark-summary.csv with one row per run_id:

    run_id, model_name, top_provider, top_provider_mp_value,
    runner_up, runner_up_mp_value, losers

Scoring (higher is better -- the "model-provider value"):
    For each provider in a run (metrics averaged over its rows):
        ttft_ratio   = warm_ttft_s   / min(warm_ttft_s)      (lower is better)
        decode_ratio = max(avg_gen_tps) / avg_gen_tps         (higher is better)
        pp16_ratio   = max(pp_tokps_16k) / pp_tokps_16k
        pp32_ratio   = max(pp_tokps_32k) / pp_tokps_32k
        cost_index    = ttft_ratio^x * decode_ratio^y * pp16_ratio^z * pp32_ratio^w
        mp_value     = 1 / cost_index

    A provider whose metrics are all zero (failed run) scores 0.
    Missing/zero metrics are treated as the worst ratio so they cannot look
    best; a metric missing for every provider in a run contributes no penalty.

Defaults: x=0.4 (TTFT), y=0.3 (decode TPS), z=0.15 (prefill 16k),
w=0.15 (prefill 32k).

"losers" lists the providers ranked below the runner-up (semicolon-separated).

Providers matching providers.json's "exclude" list (e.g. litellm, which is a
proxy rather than an inference provider) are dropped from the summary.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

DEFAULT_IN = Path(__file__).resolve().parent.parent / "model-provider-benchmarks.csv"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "model-provider-benchmark-summary.csv"
DEFAULT_PROVIDERS_CONFIG = Path(__file__).resolve().parent.parent / "providers.json"

SUMMARY_COLUMNS = [
    "run_id",
    "model_name",
    "top_provider",
    "top_provider_mp_value",
    "runner_up",
    "runner_up_mp_value",
    "losers",
]


def load_excluded_providers(path=DEFAULT_PROVIDERS_CONFIG):
    """Return lowercase exclusion patterns from providers.json (or []).

    Same config as bench_compare.py: {"exclude": ["litellm"]}.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return []
    entries = data.get("exclude", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return []
    return [str(e).strip().lower() for e in entries if str(e).strip()]


def _provider_excluded(row, excluded):
    provider = str(row.get("provider", "")).lower()
    return any(pat in provider for pat in excluded)


def _to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _model_name(model):
    """Basename for path-like model ids; otherwise the id unchanged."""
    m = (model or "").strip()
    return Path(m).name if "/" in m else m


def _run_model_name(rows):
    models = {_model_name(r.get("model", "")) for r in rows if str(r.get("model", "")).strip()}
    return ";".join(sorted(models))


def _ratios_lower_better(values):
    """Normalize {provider: value} by the minimum positive value (>=1)."""
    positive = [v for v in values.values() if v > 0]
    if not positive:
        return {h: 1.0 for h in values}
    mn = min(positive)
    ratios = {h: v / mn for h, v in values.items() if v > 0}
    worst = max(ratios.values())
    if worst <= 1.0:
        worst = 2.0
    return {h: ratios.get(h, worst) for h in values}


def _ratios_higher_better(values):
    """Normalize {provider: value} by the maximum positive value (>=1)."""
    positive = [v for v in values.values() if v > 0]
    if not positive:
        return {h: 1.0 for h in values}
    mx = max(positive)
    ratios = {h: mx / v for h, v in values.items() if v > 0}
    worst = max(ratios.values())
    if worst <= 1.0:
        worst = 2.0
    return {h: ratios.get(h, worst) for h in values}


def _provider_metrics(rows):
    """Average each provider's metrics over its rows in the run."""
    providers = sorted({r["provider"] for r in rows})
    out = {}
    for p in providers:
        sel = [r for r in rows if r["provider"] == p]
        n = len(sel)
        out[p] = {
            "ttft": sum(_to_float(r.get("warm_ttft_s")) for r in sel) / n,
            "decode": sum(_to_float(r.get("avg_gen_tps")) for r in sel) / n,
            "pp16": sum(_to_float(r.get("pp_tokps_16k")) for r in sel) / n,
            "pp32": sum(_to_float(r.get("pp_tokps_32k")) for r in sel) / n,
        }
    return out


def score_run(rows, ttft_weight=0.4, decode_weight=0.3, pp16k_weight=0.15, pp32k_weight=0.15):
    """Return {provider: mp_value} for one run's rows."""
    metrics = _provider_metrics(rows)
    ttft_r = _ratios_lower_better({p: m["ttft"] for p, m in metrics.items()})
    decode_r = _ratios_higher_better({p: m["decode"] for p, m in metrics.items()})
    pp16_r = _ratios_higher_better({p: m["pp16"] for p, m in metrics.items()})
    pp32_r = _ratios_higher_better({p: m["pp32"] for p, m in metrics.items()})

    scores = {}
    for p, m in metrics.items():
        if m["ttft"] <= 0 and m["decode"] <= 0 and m["pp16"] <= 0 and m["pp32"] <= 0:
            scores[p] = 0.0  # failed run: no successful responses
            continue
        cost_index = (
            (ttft_r[p] ** ttft_weight)
            * (decode_r[p] ** decode_weight)
            * (pp16_r[p] ** pp16k_weight)
            * (pp32_r[p] ** pp32k_weight)
        )
        scores[p] = (1.0 / cost_index) if cost_index > 0 else 0.0
    return scores


def summarize_rows(rows, ttft_weight=0.4, decode_weight=0.3, pp16k_weight=0.15, pp32k_weight=0.15, excluded=None):
    """Return summary dicts, one per run_id, sorted by run_id.

    `excluded` defaults to providers.json's "exclude" list; rows whose provider
    matches an exclusion pattern are dropped and runs with no rows left are
    omitted.
    """
    if excluded is None:
        excluded = load_excluded_providers()
    excluded = [str(e).strip().lower() for e in (excluded or []) if str(e).strip()]

    by_run = {}
    for r in rows:
        by_run.setdefault(str(r.get("run_id", "")), []).append(r)

    def run_sort_key(run_id):
        return (0, int(run_id)) if run_id.isdigit() else (1, run_id)

    summary = []
    for run_id in sorted(by_run, key=run_sort_key):
        all_rows = by_run[run_id]
        dropped = sorted({r.get("provider", "") for r in all_rows if _provider_excluded(r, excluded)})
        if dropped:
            print(f"[warn] run {run_id}: excluding provider(s) {', '.join(dropped)}", file=sys.stderr)
        run_rows = [r for r in all_rows if not _provider_excluded(r, excluded)]
        if not run_rows:
            continue
        mp = score_run(
            run_rows,
            ttft_weight=ttft_weight,
            decode_weight=decode_weight,
            pp16k_weight=pp16k_weight,
            pp32k_weight=pp32k_weight,
        )
        ttft_by_p = {}
        for p in mp:
            ttfts = [_to_float(r.get("warm_ttft_s")) for r in run_rows if r["provider"] == p]
            ttft_by_p[p] = sum(ttfts) / len(ttfts) if ttfts else 0.0
        ranked = sorted(mp, key=lambda p: (-mp[p], ttft_by_p.get(p, 0.0), p))

        top = ranked[0] if ranked else ""
        runner = ranked[1] if len(ranked) > 1 else ""
        losers = ranked[2:] if len(ranked) > 2 else []

        summary.append(
            {
                "run_id": run_id,
                "model_name": _run_model_name(run_rows),
                "top_provider": top,
                "top_provider_mp_value": round(mp.get(top, 0.0), 4),
                "runner_up": runner,
                "runner_up_mp_value": round(mp.get(runner, 0.0), 4) if runner else "",
                "losers": ";".join(losers),
                "_scores": {h: round(v, 4) for h, v in mp.items()},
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
        runner = f"{s['runner_up']} ({s['runner_up_mp_value']})" if s["runner_up"] else "-"
        print(
            f"run {s['run_id']} | model {s['model_name']} | "
            f"top {s['top_provider']} ({s['top_provider_mp_value']}) | "
            f"runner-up {runner} | "
            f"losers {s['losers'] or '-'} | scores: {scores}"
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Summarize provider benchmark results into a ranked summary CSV")
    p.add_argument("--in", dest="inp", default=str(DEFAULT_IN), help="Input model-provider-benchmarks.csv")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output summary CSV")
    p.add_argument("--ttft-weight", type=float, default=0.4, help="Weight x for warm_ttft_s (default 0.4)")
    p.add_argument("--decode-weight", type=float, default=0.3, help="Weight y for avg_gen_tps (default 0.3)")
    p.add_argument("--pp16k-weight", type=float, default=0.15, help="Weight z for pp_tokps_16k (default 0.15)")
    p.add_argument("--pp32k-weight", type=float, default=0.15, help="Weight w for pp_tokps_32k (default 0.15)")
    p.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated provider name substrings to exclude (default: providers.json exclude list)",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(os.path.expanduser(args.inp), newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No input rows.")
        return
    excluded = None
    if args.exclude is not None:
        excluded = [e.strip() for e in args.exclude.split(",") if e.strip()]
    summary = summarize_rows(
        rows,
        ttft_weight=args.ttft_weight,
        decode_weight=args.decode_weight,
        pp16k_weight=args.pp16k_weight,
        pp32k_weight=args.pp32k_weight,
        excluded=excluded,
    )
    write_summary(summary, args.out)
    print_summary(summary)
    print(f"\nSummary written to {os.path.expanduser(args.out)}")


if __name__ == "__main__":
    main()
