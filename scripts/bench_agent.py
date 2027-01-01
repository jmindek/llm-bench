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

Anti-cheat:
    - Each run happens in a fresh temp git workdir (snapshot commit recorded).
    - After the agent runs, files changed outside allowed_files, any test file,
      or pytest/python config (conftest.py, pytest.ini, pyproject.toml, ...) are
      recorded in the `tampered` column and restored from the pristine repo
      before grading, so tampering cannot help.
    - The hidden `tests/` dir is replaced fresh at grading time; a tests/ dir
      created by the agent is tampered.
    - `no_cheat` is True only when `tampered` is empty; `changed_files` records
      every file the agent changed. `pass` requires both grading success and
      `no_cheat` (the raw grading result is recorded as `grade_pass`).
    - Grading fails closed (no hidden tests / no test_command -> fail) and the
      grading subprocess env is scrubbed of PYTEST_ADDOPTS/PYTHONPATH/etc.
    - If a harness escaped the workdir and modified the source task repo, a
      warning is printed and the source repo is restored.
    - `--repeat N` repeats each (harness, task) N times for stability.

Usage:
    python3 scripts/bench_agent.py --harnesses opencode,agy --suite short
    python3 scripts/bench_agent.py --suite short --task fix-failing-test --model mlx/devstral
"""

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common
import harnesses

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"
SCHEMA_VERSION = "2"
DEFAULT_TIMEOUT = 300
DEFAULT_OUT = str(TASKS_DIR.parent / "agent-benchmarks.csv")

# Files/dirs that can influence grading and must never be changed by the agent.
TEST_FILE_PATTERNS = ("test_*.py", "*_test.py")
PROTECTED_FILES = (
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pytest.toml",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "unittest.cfg",
    "nose.cfg",
    ".coveragerc",
    "sitecustomize.py",
    "usercustomize.py",
)
# Env vars stripped from the grading subprocess so the agent cannot influence it
# through leaked configuration.
SCRUBBED_ENV = ("PYTEST_ADDOPTS", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONWARNINGS", "PYTHONHOME")
# Top-level module names an agent could plant in the workdir to shadow pytest or
# its dependencies (e.g. a fake pytest.py that exits 0). Always protected.
SHADOW_MODULES = ("pytest", "_pytest", "pluggy", "iniconfig", "packaging", "py")
# Path components ignored when computing the agent's changed files.
IGNORED_PATH_PARTS = ("__pycache__", ".pytest_cache", ".git")

CSV_COLUMNS = [
    "run_id",
    "bench_id",
    "harness",
    "suite",
    "task_id",
    "repeat",
    "provider",
    "model",
    "model_reported",
    "device",
    "grade_pass",
    "pass",
    "exit_code",
    "timed_out",
    "wall_time_s",
    "input_tokens",
    "output_tokens",
    "cache_read",
    "reasoning_tokens",
    "diff_files",
    "changed_files",
    "no_cheat",
    "tampered",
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
        return common.detect_device()
    except OSError:
        return "unknown"


def _is_relevant_path(rel):
    """True if rel is a real source path (not pycache/pytest cache/.git/aider history)."""
    parts = Path(rel).parts
    if any(part in IGNORED_PATH_PARTS for part in parts):
        return False
    return not Path(rel).name.startswith(".aider")


def _snapshot_workdir(workdir):
    """Return {relative_path: sha256} for relevant files in workdir."""
    root = Path(workdir)
    snap = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if not _is_relevant_path(rel):
            continue
        try:
            snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
    return snap


def _diff_snapshot(workdir, snapshot):
    """Return sorted paths added/modified/deleted in workdir vs snapshot.

    Hash-based, so it cannot be hidden by deleting or rewriting the workdir's
    .git, committing, etc.
    """
    now = _snapshot_workdir(workdir)
    return sorted(rel for rel in set(snapshot) | set(now) if snapshot.get(rel) != now.get(rel))


def _is_test_path(rel):
    """True if rel can influence grading: tests/, test_*.py, *_test.py, pytest/python
    config, or a module that would shadow pytest or its dependencies."""
    parts = Path(rel).parts
    if "tests" in parts:
        return True
    if parts and Path(parts[0]).stem in SHADOW_MODULES:
        return True
    base = Path(rel).name
    if base in PROTECTED_FILES:
        return True
    return any(fnmatch.fnmatch(base, pat) for pat in TEST_FILE_PATTERNS)


def _matches_allowed(rel, allowed):
    """True if rel matches an allowed_files glob (or allowed is empty)."""
    if not allowed:
        return True
    base = os.path.basename(rel)
    return any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(base, pat) for pat in allowed)


def _is_protected(rel, task):
    """True if rel must not be changed by the agent: test/config files, or any
    file outside allowed_files (when the task declares allowed_files)."""
    if _is_test_path(rel):
        return True
    return not _matches_allowed(rel, task.get("allowed_files") or [])


def _detect_tampering(workdir, task, changed):
    """Return sorted protected paths the agent changed (plus 'tests/' if it created it)."""
    tampered = set()
    if (workdir / "tests").exists():
        tampered.add("tests/")
    for rel in changed:
        if _is_protected(rel, task):
            tampered.add(rel)
    return sorted(tampered)


def _restore_protected(workdir, repo_src, tampered):
    """Put protected files back from the pristine repo, deleting agent-created ones."""
    for rel in tampered:
        target = workdir / rel
        if rel.endswith("/") or target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            continue
        if target.exists():
            target.unlink()
        src = (repo_src / rel) if repo_src else None
        if src is not None and src.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)


def _clean_pycache(workdir):
    for d in Path(workdir).rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)


def grade(workdir, task, tests_src=None):
    """Replace workdir/tests with the hidden tests and run test_command.

    Protected files must already be restored by the caller. `tests_src` is an
    optional pre-run snapshot of the hidden tests (so tampering with the source
    task repo during the run cannot affect grading); defaults to the task's
    tests/ dir.
    Returns (passed, detail).
    """
    tests_src = Path(tests_src) if tests_src else task["dir"] / "tests"
    if not tests_src.is_dir() or not any(tests_src.rglob("*.py")):
        return False, "no hidden tests found"
    shutil.rmtree(workdir / "tests", ignore_errors=True)
    shutil.copytree(tests_src, workdir / "tests")

    cmd = task.get("test_command", "").strip()
    if not cmd:
        return False, "no test_command"

    env = dict(os.environ)
    for name in SCRUBBED_ENV:
        env.pop(name, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    try:
        r = subprocess.run(
            cmd, shell=True, cwd=workdir, capture_output=True, text=True, timeout=task["timeout"], env=env
        )
        passed = r.returncode == 0
        detail = (r.stdout + r.stderr).strip()[-500:]
    except subprocess.TimeoutExpired:
        return False, "grading timed out"
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"grading error: {type(e).__name__}"

    return passed, detail


def _isolate_workdir(workdir):
    """Give the workdir its own git identity so harnesses treat it as an
    isolated project root. Returns the snapshot commit SHA (or None)."""
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=bench@local", "-c", "user.name=bench", "commit", "-qm", "snapshot"],
    ):
        subprocess.run(["git", *args], cwd=workdir, capture_output=True)
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=workdir, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _restore_task_repo(task_dir):
    """Defensively restore the source task repo if a harness escaped the
    workdir and modified it. Returns True if something had to be restored."""
    repo_root = Path(__file__).resolve().parent.parent
    try:
        rel = Path(task_dir).resolve().relative_to(repo_root)
    except ValueError:
        return False
    r = subprocess.run(
        ["git", "status", "--porcelain", "--", str(rel)], cwd=repo_root, capture_output=True, text=True, timeout=10
    )
    dirty = bool(r.stdout.strip()) if r.returncode == 0 else False
    if dirty:
        print(
            f"[warn] {rel}: source task repo was modified during the run; restoring it",
            file=sys.stderr,
        )
        # Restore from HEAD (not the index) so staged agent edits are undone too.
        subprocess.run(["git", "checkout", "HEAD", "--", str(rel)], cwd=repo_root, capture_output=True)
        subprocess.run(["git", "clean", "-fd", "--", str(rel)], cwd=repo_root, capture_output=True)
    return dirty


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


def _run_harness_tasks(adapter, tasks, provider, model, timeout, repeat=1):
    """Run all tasks for one harness with the given model pin, `repeat` times."""
    out = []
    for rpt in range(1, repeat + 1):
        for task_dir in tasks:
            task = load_task(task_dir)
            task["suite"] = task_dir.parent.name
            task["id"] = task_dir.name
            suffix = f" (repeat {rpt}/{repeat})" if repeat > 1 else ""
            print(f"Running {adapter.name} / {task['id']} ...{suffix}", flush=True)
            res = run_once(adapter, task, provider, model, timeout)
            res["repeat"] = rpt
            out.append(res)
    return out


def run_harness_with_model_check(hname, adapter, tasks, provider, model, timeout, reference_model, repeat=1):
    """Run one harness, checking the reported model against reference_model.

    The first harness that reports a model sets the reference. A later harness
    reporting a different model is restarted once with the reference model; if
    it still does not report the reference model, raise RuntimeError.

    Returns (harness_results, reference_model).
    """
    harness_results = _run_harness_tasks(adapter, tasks, provider, model, timeout, repeat=repeat)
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
        harness_results = _run_harness_tasks(adapter, tasks, provider, reference_model, timeout, repeat=repeat)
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
    snapshot = _snapshot_workdir(workdir)

    # Snapshot the hidden tests before the harness runs, so escaping and editing
    # the source task repo cannot affect grading.
    tests_snapshot = None
    tests_src = task["dir"] / "tests"
    if tests_src.is_dir():
        tests_snapshot = Path(tempfile.mkdtemp(prefix="agentbench-tests-")) / "tests"
        shutil.copytree(tests_src, tests_snapshot)

    started = dt.datetime.now(dt.UTC)
    result = adapter.run_with_telemetry(model, provider, task["prompt"], workdir, timeout)
    ended = dt.datetime.now(dt.UTC)

    # If the harness escaped and modified the source repo, restore it BEFORE
    # restoring protected files or grading from it.
    _restore_task_repo(task["dir"])

    # Anti-cheat: find files the agent changed vs the snapshot (hash-based, so
    # deleting/rewriting .git cannot hide edits), classify protected ones, put
    # them back from the pristine repo, then grade against the hidden snapshot.
    changed = _diff_snapshot(workdir, snapshot)
    tampered = _detect_tampering(workdir, task, changed)
    _restore_protected(workdir, repo_src, tampered)
    _clean_pycache(workdir)
    grade_passed, detail = grade(workdir, task, tests_src=tests_snapshot)
    no_cheat = not tampered
    # A tampered run is not a pass, even if grading passes after restoration.
    passed = grade_passed and no_cheat
    telemetry = result.telemetry
    reported_model = getattr(result, "reported_model", "")

    # Effective model: command-line model, else what the harness reported using,
    # else the harness's own configured default, else a placeholder so no row is blank.
    adapter_default = adapter.default_model() if hasattr(adapter, "default_model") else None
    effective_model = model or reported_model or adapter_default or "unknown"

    if tests_snapshot is not None:
        shutil.rmtree(tests_snapshot.parent, ignore_errors=True)
    shutil.rmtree(workdir, ignore_errors=True)

    return {
        "harness": adapter.name,
        "suite": task.get("suite", ""),
        "task_id": task.get("id", ""),
        "provider": provider,
        "model": effective_model,
        "model_reported": reported_model,
        "device": _detect_device(),
        "grade_pass": grade_passed,
        "pass": passed,
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "wall_time_s": result.wall_time_s,
        "input_tokens": telemetry.get("input_tokens", ""),
        "output_tokens": telemetry.get("output_tokens", ""),
        "cache_read": telemetry.get("cache_read", ""),
        "reasoning_tokens": telemetry.get("reasoning_tokens", ""),
        "diff_files": len(changed),
        "changed_files": ";".join(changed),
        "no_cheat": no_cheat,
        "tampered": ";".join(tampered),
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
    """Append agent-bench rows; one call = one run (shared run_id, unique bench_id).

    If the existing CSV header lacks columns (older schema), the file is
    rewritten with the unified header before appending so columns stay aligned.
    """
    path = os.path.expanduser(csv_path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    existing_rows = []
    existing_fields = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)

    run_id = _max_run_id(existing_rows) + 1
    max_bench = _max_bench_number(existing_rows)
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    fieldnames = list(dict.fromkeys(list(CSV_COLUMNS) + existing_fields))

    new_rows = []
    for i, row in enumerate(rows):
        out = {k: row.get(k, "") for k in fieldnames}
        out["run_id"] = run_id
        out["bench_id"] = f"bench-{max_bench + i + 1:03d}"
        out.setdefault("end_time", now)
        new_rows.append(out)

    if existing_fields and existing_fields != fieldnames:
        # Migrate existing rows to the unified header, then write everything.
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in existing_rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
            w.writerows(new_rows)
    else:
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if not existing_fields:
                w.writeheader()
            w.writerows(new_rows)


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
        tampered_runs = sum(1 for r in grp if str(r.get("tampered", "")).strip())
        wall = []
        for r in grp:
            try:
                wall.append(float(r["wall_time_s"]))
            except (KeyError, TypeError, ValueError):
                pass
        total_in = _sum_int_col(grp, "input_tokens")
        total_out = _sum_int_col(grp, "output_tokens")
        total_cache = _sum_int_col(grp, "cache_read")
        summary.append(
            {
                "harness": harness,
                "model": model,
                "runs": runs,
                "passed": passes,
                "tampered_runs": tampered_runs,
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
        f"{'harness':<10} {'model':<28} {'runs':>4} {'pass':>4} {'tamper':>6} {'rate':>6} {'med_wall_s':>10} "
        f"{'in_tok':>8} {'out_tok':>8} {'cache_tok':>9} {'pass/1k':>8}"
    )
    for s in summarize(rows):
        print(
            f"{s['harness']:<10} {s['model']:<28} {s['runs']:>4} {s['passed']:>4} {s['tampered_runs']:>6} "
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


def parse_model_map(spec, option="--models", value_name="model"):
    """Parse 'harness=model,harness2=model2' into a per-harness model dict.

    Raises ValueError on malformed entries so a mistyped --models/--providers
    value fails fast instead of being silently ignored.
    """
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"invalid {option} entry {part!r}: expected 'harness={value_name}' "
                f"(e.g. 'opencode=litellm/qwen-35b-hifi' or 'pi=litellm (local)')"
            )
        harness, value = part.split("=", 1)
        harness, value = harness.strip(), value.strip()
        if not harness or not value:
            raise ValueError(f"invalid {option} entry {part!r}: harness and {value_name} must both be non-empty")
        out[harness] = value
    return out


def validate_harness_names(mapping, option):
    """Raise ValueError if a --models/--providers map names an unknown harness."""
    unknown = sorted(name for name in mapping if name not in harnesses.ADAPTERS)
    if unknown:
        valid = ", ".join(sorted(harnesses.ADAPTERS))
        raise ValueError(
            f"invalid {option} entry: unknown harness name(s) {', '.join(unknown)}; expected one of: {valid}"
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Coding-agent benchmark runner")
    p.add_argument("--harnesses", help="Comma-separated harnesses (aider,agy,llx,omp,opencode,pi); prompts if unset")
    p.add_argument(
        "--models",
        help="Per-harness model pinning as harness=model pairs (e.g. opencode=litellm/swift-qwen4-35b-a3b). "
        "Harnesses without an entry fall back to --model, then their configured default.",
    )
    p.add_argument(
        "--providers",
        help="Per-harness provider pinning as harness=provider pairs (e.g. pi=litellm (local)). "
        "Harnesses without an entry fall back to --provider.",
    )
    p.add_argument("--suite", help="Only this suite (short/long); default all")
    p.add_argument("--task", help="Only this task id")
    p.add_argument("--provider", default="", help="Provider pin passed to the harness")
    p.add_argument("--model", default="", help="Model pin passed to the harness")
    p.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Per-run timeout (default {DEFAULT_TIMEOUT})"
    )
    p.add_argument("--repeat", type=int, default=1, help="Run each (harness, task) N times (default 1)")
    p.add_argument("--out", default=DEFAULT_OUT, help="Agent-bench CSV path")
    p.add_argument("--report", action="store_true", help="Print a summary of the CSV and exit (no runs)")
    p.add_argument(
        "--suggest", action="store_true", help="Print the best provider/model from the provider-bench CSV and exit"
    )
    return p.parse_args(argv)


def _parse_harness_list(spec):
    """Split a comma-separated harness list, raising on unknown names."""
    names = [h.strip() for h in spec.split(",") if h.strip()]
    unknown = sorted(n for n in names if n not in harnesses.ADAPTERS)
    if unknown:
        valid = ", ".join(sorted(harnesses.ADAPTERS))
        raise ValueError(f"unknown harness name(s) {', '.join(unknown)}; expected one of: {valid}")
    return names


def _select_harnesses(arg):
    available = [n for n in harnesses.ADAPTERS if harnesses.get_adapter(n).binary()]
    if arg:
        return _parse_harness_list(arg)
    if not available:
        return []
    print("Available harnesses: " + ", ".join(available))
    choice = input(f"Run all {len(available)} or a subset (comma list) [all]: ").strip()
    if not choice:
        return available
    return _parse_harness_list(choice)


def filter_cloud_only_harnesses(harness_names):
    """Drop cloud-only harnesses (always skipped).

    Returns (runnable, skipped) where skipped is [(name, reason)].
    """
    return harnesses.split_cloud_only(harness_names)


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
    try:
        models_map = parse_model_map(args.models, "--models", "model")
        providers_map = parse_model_map(args.providers, "--providers", "provider")
        validate_harness_names(models_map, "--models")
        validate_harness_names(providers_map, "--providers")
        harness_names = _select_harnesses(args.harnesses)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)

    if not harness_names:
        print("No harnesses available.", file=sys.stderr)
        sys.exit(1)

    runnable, skipped = filter_cloud_only_harnesses(harness_names)
    for name, reason in skipped:
        msg = f"[warn] skipping {name}: cloud-only harness"
        if reason:
            msg += f" ({reason})"
        print(msg, file=sys.stderr)
    if not runnable:
        print("No runnable harnesses: all requested harnesses are cloud-only.", file=sys.stderr)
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
        provider = providers_map.get(hname, args.provider)
        harness_results, reference_model = run_harness_with_model_check(
            hname, adapter, tasks, provider, model, args.timeout, reference_model, repeat=args.repeat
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
