#!/usr/bin/env python3
"""Coding-agent benchmark runner.

Drives one or more coding-agent harnesses (opencode, agy, pi) headlessly against
coding tasks, grades them with hidden tests, and writes one CSV row per
(harness, task, provider, model) run.

Task layout:
    tasks/<suite>/<task-id>/
        task.json    prompt, test_command, timeout, allowed_files
        repo/        working snapshot the agent sees (no grading tests)
        tests/       hidden grading tests, copied in only for grading

Usage:
    python3 scripts/bench_agent.py --harnesses opencode,agy --suite short
    python3 scripts/bench_agent.py --suite short --task fix-failing-test --model mlx/devstral
"""

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harnesses

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"
SCHEMA_VERSION = "1"
DEFAULT_TIMEOUT = 300
DEFAULT_OUT = str(TASKS_DIR.parent / "agent-benchmarks.csv")

CSV_COLUMNS = [
    "run_id",
    "bench_id",
    "harness",
    "suite",
    "task_id",
    "provider",
    "model",
    "model_reported",
    "device",
    "pass",
    "exit_code",
    "timed_out",
    "wall_time_s",
    "input_tokens",
    "output_tokens",
    "cache_read",
    "reasoning_tokens",
    "diff_files",
    "no_cheat",
    "start_time",
    "end_time",
    "schema_version",
]


def load_tasks(suite=None):
    """Return list of task dirs, optionally filtered by suite."""
    if not TASKS_DIR.is_dir():
        return []
    tasks = []
    for suite_dir in sorted(TASKS_DIR.iterdir()):
        if not suite_dir.is_dir():
            continue
        if suite and suite_dir.name != suite:
            continue
        for task_dir in sorted(suite_dir.iterdir()):
            if (task_dir / "task.json").is_file():
                tasks.append(task_dir)
    return tasks


def load_task(task_dir):
    with open(task_dir / "task.json") as f:
        meta = json.load(f)
    meta["dir"] = task_dir
    meta.setdefault("timeout", DEFAULT_TIMEOUT)
    meta.setdefault("test_command", "python3 -m pytest tests/ -q")
    meta.setdefault("allowed_files", [])
    return meta


def _detect_device():
    try:
        brand = platform.processor() or platform.machine()
        return f"{platform.system()} {brand}".strip()
    except OSError:
        return "unknown"


def _git_diff_files(workdir):
    """Return list of changed/added files (relative) in workdir, or [] if no git."""
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=workdir, capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return []
        return [line[3:].strip() for line in r.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def grade(workdir, task):
    """Copy hidden tests into workdir, run test_command, return (passed, detail).

    Also checks no-cheating: the agent must not have touched grading tests.
    """
    tests_src = task["dir"] / "tests"
    if tests_src.is_dir():
        shutil.copytree(tests_src, workdir / "tests", dirs_exist_ok=True)

    cmd = task["test_command"]
    try:
        r = subprocess.run(cmd, shell=True, cwd=workdir, capture_output=True, text=True, timeout=task["timeout"])
        passed = r.returncode == 0
        detail = (r.stdout + r.stderr).strip()[-500:]
    except subprocess.TimeoutExpired:
        return False, "grading timed out"
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"grading error: {type(e).__name__}"

    return passed, detail


def _no_cheat(workdir, task, diff_files):
    """True if the agent's diff did not touch the hidden grading tests."""
    tests_dir = task["dir"] / "tests"
    if not tests_dir.is_dir():
        return True
    test_names = {str(p.relative_to(tests_dir)) for p in tests_dir.rglob("*") if p.is_file()}
    for f in diff_files:
        base = os.path.basename(f)
        if f.startswith("tests/") or base in test_names:
            return False
    return True


def _isolate_workdir(workdir):
    """Give the workdir its own git identity so harnesses treat it as an
    isolated project root (prevents them editing the source task repo)."""
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=bench@local", "-c", "user.name=bench", "commit", "-qm", "snapshot"],
    ):
        subprocess.run(["git", *args], cwd=workdir, capture_output=True)


def _restore_task_repo(task_dir):
    """Defensively restore the source task repo if a harness escaped the
    workdir and modified it."""
    repo_root = Path(__file__).resolve().parent.parent
    try:
        rel = task_dir.relative_to(repo_root)
    except ValueError:
        return
    subprocess.run(["git", "checkout", "--", str(rel)], cwd=repo_root, capture_output=True)


def _normalize_model(model):
    """Strip a leading provider/ prefix and lowercase for cross-harness comparison."""
    m = (model or "").strip()
    if "/" in m:
        m = m.rsplit("/", 1)[-1]
    return m.lower()


def _first_reported_model(results):
    """First non-empty reported model among a harness's results, or None."""
    for r in results:
        if r.get("model_reported"):
            return r["model_reported"]
    return None


def resolve_harness_model(hname, models_map, cli_model, reference_model, adapter):
    """Model to pin for one harness.

    Priority: explicit --models entry, then --model. If neither is given,
    inherit the first reporting harness's model (formatted for this harness).
    Returns "" to let the harness use its own configured default.
    """
    model = models_map.get(hname, cli_model)
    if not model and reference_model:
        model = adapter.format_model(reference_model)
    return model


def _run_harness_tasks(adapter, tasks, provider, model, timeout):
    """Run all tasks for one harness with the given model pin."""
    out = []
    for task_dir in tasks:
        task = load_task(task_dir)
        task["suite"] = task_dir.parent.name
        task["id"] = task_dir.name
        print(f"Running {adapter.name} / {task['id']} ...", flush=True)
        out.append(run_once(adapter, task, provider, model, timeout))
    return out


def run_harness_with_model_check(hname, adapter, tasks, provider, model, timeout, reference_model):
    """Run one harness, checking the reported model against reference_model.

    The first harness that reports a model sets the reference. A later harness
    reporting a different model is restarted once with the reference model; if
    it still does not report the reference model, raise RuntimeError.

    Returns (harness_results, reference_model).
    """
    harness_results = _run_harness_tasks(adapter, tasks, provider, model, timeout)
    reported = _first_reported_model(harness_results)
    if reported is None:
        print(f"[warn] {hname}: harness did not report a model; skipping model check", file=sys.stderr)
    elif reference_model is None:
        reference_model = reported
    elif _normalize_model(reported) != _normalize_model(reference_model):
        print(
            f"[warn] {hname}: reported model {reported!r} differs from {reference_model!r}; "
            f"restarting with {reference_model!r}",
            file=sys.stderr,
        )
        harness_results = _run_harness_tasks(adapter, tasks, provider, reference_model, timeout)
        retried = _first_reported_model(harness_results)
        if retried is None or _normalize_model(retried) != _normalize_model(reference_model):
            raise RuntimeError(
                f"{hname}: model mismatch after restart (reported {retried!r}, expected {reference_model!r})"
            )
    return harness_results, reference_model


def run_once(adapter, task, provider, model, timeout):
    """Run one (harness, task) in an isolated temp dir; return a result dict."""
    workdir = Path(tempfile.mkdtemp(prefix=f"agentbench-{adapter.name}-"))
    repo_src = task["dir"] / "repo"
    if repo_src.is_dir():
        shutil.copytree(repo_src, workdir, dirs_exist_ok=True)
    _isolate_workdir(workdir)

    started = dt.datetime.now(dt.UTC)
    result = adapter.run_with_telemetry(model, provider, task["prompt"], workdir, timeout)
    ended = dt.datetime.now(dt.UTC)

    # No-cheat: the agent must not have created/modified grading tests. tests/
    # is not present during the run, so its existence here means the agent made it.
    tests_touched = (workdir / "tests").exists()
    diff_files = _git_diff_files(workdir)
    passed, detail = grade(workdir, task)
    no_cheat = _no_cheat(workdir, task, diff_files) and not tests_touched
    telemetry = result.telemetry
    reported_model = getattr(result, "reported_model", "")

    _restore_task_repo(task["dir"])
    shutil.rmtree(workdir, ignore_errors=True)

    return {
        "harness": adapter.name,
        "suite": task.get("suite", ""),
        "task_id": task.get("id", ""),
        "provider": provider,
        # When no model was pinned on the command line, surface the model the
        # harness reported using (message_end.message.model).
        "model": model or reported_model,
        "model_reported": reported_model,
        "device": _detect_device(),
        "pass": passed,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "wall_time_s": result.wall_time_s,
        "input_tokens": telemetry.get("input_tokens", ""),
        "output_tokens": telemetry.get("output_tokens", ""),
        "cache_read": telemetry.get("cache_read", ""),
        "reasoning_tokens": telemetry.get("reasoning_tokens", ""),
        "diff_files": len(diff_files),
        "no_cheat": no_cheat,
        "start_time": started.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "end_time": ended.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "schema_version": SCHEMA_VERSION,
        "_detail": detail,
    }


def _max_run_id(rows):
    max_id = 0
    for r in rows:
        value = str(r.get("run_id", "") or "").strip()
        if value.isdigit():
            max_id = max(max_id, int(value))
    return max_id


def _max_bench_number(rows):
    import re

    max_num = 0
    for r in rows:
        for key in ("bench_id", "run_id"):
            m = re.match(r"bench-(\d+)", str(r.get(key, "") or ""))
            if m:
                max_num = max(max_num, int(m.group(1)))
    return max_num


def write_csv_rows(rows, csv_path=DEFAULT_OUT):
    """Append agent-bench rows; one call = one run (shared run_id, unique bench_id)."""
    path = os.path.expanduser(csv_path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    existing_rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            existing_rows = list(csv.DictReader(f))

    run_id = _max_run_id(existing_rows) + 1
    max_bench = _max_bench_number(existing_rows)
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    with open(path, "a", newline="") as f:
        fieldnames = list(dict.fromkeys(list(CSV_COLUMNS) + (list(existing_rows[0].keys()) if existing_rows else [])))
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not existing_rows:
            w.writeheader()
        for i, row in enumerate(rows):
            out = {k: row.get(k, "") for k in fieldnames}
            out["run_id"] = run_id
            out["bench_id"] = f"bench-{max_bench + i + 1:03d}"
            out.setdefault("end_time", now)
            w.writerow(out)


def _sum_int_col(rows, col):
    return sum(int(r[col]) for r in rows if str(r.get(col, "")).isdigit())


def summarize(rows):
    """Aggregate CSV rows per (harness, model)."""
    import statistics

    groups = {}
    for r in rows:
        key = (r.get("harness", ""), r.get("model", ""))
        groups.setdefault(key, []).append(r)

    summary = []
    for (harness, model), grp in sorted(groups.items()):
        runs = len(grp)
        passes = sum(1 for r in grp if str(r.get("pass")) == "True")
        wall = [float(r["wall_time_s"]) for r in grp if r.get("wall_time_s")]
        total_in = _sum_int_col(grp, "input_tokens")
        total_out = _sum_int_col(grp, "output_tokens")
        total_cache = _sum_int_col(grp, "cache_read")
        summary.append(
            {
                "harness": harness,
                "model": model,
                "runs": runs,
                "passed": passes,
                "success_rate": round(passes / runs, 3) if runs else 0.0,
                "median_wall_s": round(statistics.median(wall), 2) if wall else "",
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_cache_read": total_cache,
                "pass_per_1k_out_tok": round(passes / (total_out / 1000), 3) if total_out else "",
            }
        )
    return summary


def report(path):
    """Read an agent-bench CSV and print a per-(harness, model) summary."""
    if not os.path.exists(path):
        print(f"No CSV at {path}.", file=sys.stderr)
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("CSV is empty.", file=sys.stderr)
        return
    print(
        f"{'harness':<10} {'model':<28} {'runs':>4} {'pass':>4} {'rate':>6} {'med_wall_s':>10} "
        f"{'in_tok':>8} {'out_tok':>8} {'cache_tok':>9} {'pass/1k':>8}"
    )
    for s in summarize(rows):
        print(
            f"{s['harness']:<10} {s['model']:<28} {s['runs']:>4} {s['passed']:>4} "
            f"{s['success_rate']:>6} {str(s['median_wall_s']):>10} {s['total_input_tokens']:>8} "
            f"{s['total_output_tokens']:>8} {s['total_cache_read']:>9} {str(s['pass_per_1k_out_tok']):>8}"
        )


PROVIDER_BENCH_CSV = str(TASKS_DIR.parent / "model-provider-benchmarks.csv")


def suggest_provider_model(path=PROVIDER_BENCH_CSV):
    """Read the provider-bench CSV and return (provider, model) with best avg_gen_tps."""
    if not os.path.exists(path):
        return None
    best = None
    best_tps = -1.0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                tps = float(r.get("avg_gen_tps") or 0)
            except ValueError:
                continue
            if tps > best_tps:
                best_tps = tps
                best = (r.get("provider", ""), r.get("model", ""))
    return best


def parse_model_map(spec):
    """Parse 'harness=model,harness2=model2' into a per-harness model dict."""
    out = {}
    for part in (spec or "").split(","):
        if "=" in part:
            harness, model = part.split("=", 1)
            out[harness.strip()] = model.strip()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Coding-agent benchmark runner")
    p.add_argument("--harnesses", help="Comma-separated harnesses (opencode,agy,pi); prompts if unset")
    p.add_argument(
        "--models",
        help="Per-harness model pinning as harness=model pairs (e.g. opencode=litellm/swift-qwen4-35b-a3b). "
        "Harnesses without an entry fall back to --model, then their configured default.",
    )
    p.add_argument("--suite", help="Only this suite (short/long); default all")
    p.add_argument("--task", help="Only this task id")
    p.add_argument("--provider", default="", help="Provider pin passed to the harness")
    p.add_argument("--model", default="", help="Model pin passed to the harness")
    p.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Per-run timeout (default {DEFAULT_TIMEOUT})"
    )
    p.add_argument("--out", default=DEFAULT_OUT, help="Agent-bench CSV path")
    p.add_argument("--report", action="store_true", help="Print a summary of the CSV and exit (no runs)")
    p.add_argument(
        "--suggest", action="store_true", help="Print the best provider/model from the provider-bench CSV and exit"
    )
    return p.parse_args(argv)


def _select_harnesses(arg):
    available = [n for n in harnesses.ADAPTERS if harnesses.get_adapter(n).binary()]
    if arg:
        return [h.strip() for h in arg.split(",") if h.strip() in harnesses.ADAPTERS]
    if not available:
        return []
    print("Available harnesses: " + ", ".join(available))
    choice = input(f"Run all {len(available)} or a subset (comma list) [all]: ").strip()
    if not choice:
        return available
    return [h.strip() for h in choice.split(",") if h.strip() in harnesses.ADAPTERS]


def filter_cloud_only_harnesses(harness_names, models_map, cli_model=""):
    """Drop cloud-only harnesses that have no explicit model assigned.

    A harness with a --models entry or a global --model is considered explicit
    and is allowed to run even if cloud-only. Returns (runnable, skipped) where
    skipped is [(name, reason)].
    """
    explicit = {h for h in harness_names if models_map.get(h) or cli_model}
    return harnesses.split_cloud_only(harness_names, explicit)


def main(argv=None):
    args = parse_args(argv)
    if args.report:
        report(args.out)
        return
    if args.suggest:
        best = suggest_provider_model()
        if best:
            print(f"provider={best[0]} model={best[1]}")
        else:
            print(f"No provider-bench CSV at {PROVIDER_BENCH_CSV}. Run bench_compare.py first.", file=sys.stderr)
        return
    harness_names = _select_harnesses(args.harnesses)
    if not harness_names:
        print("No harnesses available.", file=sys.stderr)
        sys.exit(1)

    models_map = parse_model_map(args.models)
    runnable, skipped = filter_cloud_only_harnesses(harness_names, models_map, args.model)
    for name, reason in skipped:
        msg = f"[warn] skipping {name}: cloud-only harness"
        if reason:
            msg += f" ({reason})"
        msg += f". Pass --models {name}=<cloud-model> to include it."
        print(msg, file=sys.stderr)
    if not runnable:
        print(
            "No runnable harnesses: all requested harnesses are cloud-only and none had an explicit model.",
            file=sys.stderr,
        )
        sys.exit(1)
    harness_names = runnable

    tasks = load_tasks(args.suite)
    if args.task:
        tasks = [t for t in tasks if load_task(t).get("id") == args.task]
    if not tasks:
        print(f"No tasks found under {TASKS_DIR}.", file=sys.stderr)
        sys.exit(1)

    results = []
    reference_model = None
    for hname in harness_names:
        adapter = harnesses.get_adapter(hname)
        model = resolve_harness_model(hname, models_map, args.model, reference_model, adapter)
        harness_results, reference_model = run_harness_with_model_check(
            hname, adapter, tasks, args.provider, model, args.timeout, reference_model
        )
        results.extend(harness_results)

    if not results:
        print("No runs completed.", file=sys.stderr)
        sys.exit(1)

    write_csv_rows(results, args.out)
    passed = sum(1 for r in results if r["pass"])
    print(f"\n{passed}/{len(results)} passed. Results written to {os.path.expanduser(args.out)}")


if __name__ == "__main__":
    main()
