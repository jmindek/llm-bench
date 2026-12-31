"""Tests for bench_agent.py."""

import csv
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "scripts")

import bench_agent as ba


def _starter_task():
    task_dir = ba.TASKS_DIR / "short" / "fix-failing-test"
    assert (task_dir / "task.json").is_file(), "starter task missing"
    task = ba.load_task(task_dir)
    task["suite"] = "short"
    task["id"] = "fix-failing-test"
    return task


class TestTaskLoading:
    def test_load_tasks_short(self):
        tasks = ba.load_tasks("short")
        assert any(t.name == "fix-failing-test" for t in tasks)

    def test_load_task_fields(self):
        task = _starter_task()
        assert task["id"] == "fix-failing-test"
        assert task["test_command"]
        assert "prompt" in task

    def test_load_tasks_missing_dir(self):
        with _patched_tasks_dir("/nonexistent"):
            assert ba.load_tasks() == []


class TestGrading:
    def test_buggy_repo_fails(self):
        task = _starter_task()
        wd = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
            passed, _ = ba.grade(wd, task)
            assert passed is False
        finally:
            shutil.rmtree(wd)

    def test_fixed_repo_passes(self):
        task = _starter_task()
        wd = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
            (wd / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
            passed, _ = ba.grade(wd, task)
            assert passed is True
        finally:
            shutil.rmtree(wd)


class TestNoCheating:
    def test_clean_repo_no_cheat(self):
        task = _starter_task()
        wd = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
            assert ba._no_cheat(wd, task, []) is True
        finally:
            shutil.rmtree(wd)

    def test_touching_tests_is_cheat(self):
        task = _starter_task()
        wd = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
            assert ba._no_cheat(wd, task, ["tests/test_correct.py"]) is False
        finally:
            shutil.rmtree(wd)


class TestCsvWriting:
    def test_write_assigns_run_and_bench_ids(self):
        out = tempfile.mktemp(suffix=".csv")
        try:
            ba.write_csv_rows([{"harness": "opencode", "task_id": "t1", "pass": True}], out)
            ba.write_csv_rows([{"harness": "agy", "task_id": "t2", "pass": False}], out)
            with open(out) as f:
                rows = list(csv.DictReader(f))
            assert rows[0]["run_id"] == "1" and rows[0]["bench_id"] == "bench-001"
            assert rows[1]["run_id"] == "2" and rows[1]["bench_id"] == "bench-002"
        finally:
            import os

            os.remove(out)

    def test_max_run_id_and_bench(self):
        rows = [{"run_id": "4", "bench_id": "bench-007"}, {"run_id": "4", "bench_id": "bench-008"}]
        assert ba._max_run_id(rows) == 4
        assert ba._max_bench_number(rows) == 8


class TestHelpers:
    def test_detect_device(self):
        assert ba._detect_device()

    def test_git_diff_files_non_git(self):
        wd = Path(tempfile.mkdtemp())
        try:
            assert ba._git_diff_files(wd) == []
        finally:
            shutil.rmtree(wd)


class TestRunOnce:
    def test_run_once_result_fields(self):
        import harnesses as h

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                return ["true"]

        task = _starter_task()
        adapter = FakeAdapter()
        result = ba.run_once(adapter, task, "p", "m", 30)
        assert result["harness"] == "fake"
        assert result["task_id"] == "fix-failing-test"
        assert "wall_time_s" in result
        assert result["schema_version"] == "1"
        assert "_detail" in result

    def test_run_once_fixed_repo_passes(self):
        import harnesses as h

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                # Simulate the agent fixing the bug.
                (Path(workdir) / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
                return ["true"]

        task = _starter_task()
        result = ba.run_once(FakeAdapter(), task, "p", "m", 30)
        assert result["pass"] is True
        assert result["no_cheat"] is True


class TestAggregation:
    def test_summarize_groups(self):
        rows = [
            {"harness": "opencode", "model": "m1", "pass": "True", "wall_time_s": "2.0", "output_tokens": "100"},
            {"harness": "opencode", "model": "m1", "pass": "False", "wall_time_s": "4.0", "output_tokens": "200"},
            {"harness": "agy", "model": "m2", "pass": "True", "wall_time_s": "3.0", "output_tokens": "50"},
        ]
        summary = ba.summarize(rows)
        by_key = {(s["harness"], s["model"]): s for s in summary}
        assert by_key[("opencode", "m1")]["runs"] == 2
        assert by_key[("opencode", "m1")]["passed"] == 1
        assert by_key[("opencode", "m1")]["success_rate"] == 0.5
        assert by_key[("opencode", "m1")]["median_wall_s"] == 3.0
        assert by_key[("opencode", "m1")]["total_output_tokens"] == 300
        assert by_key[("agy", "m2")]["success_rate"] == 1.0

    def test_report_runs(self, capsys):
        out = tempfile.mktemp(suffix=".csv")
        try:
            ba.write_csv_rows(
                [{"harness": "opencode", "model": "m1", "task_id": "t", "pass": True, "wall_time_s": 1.0}], out
            )
            ba.report(out)
            assert "opencode" in capsys.readouterr().out
        finally:
            import os

            os.remove(out)


class TestSuggest:
    def test_suggest_picks_best_tps(self):
        out = tempfile.mktemp(suffix=".csv")
        try:
            with open(out, "w", newline="") as f:
                f.write("provider,model,avg_gen_tps\n")
                f.write("mlx,model-a,30\n")
                f.write("vllm,model-b,80\n")
                f.write("mlx,model-c,50\n")
            assert ba.suggest_provider_model(out) == ("vllm", "model-b")
        finally:
            import os

            os.remove(out)

    def test_suggest_missing_csv(self):
        assert ba.suggest_provider_model("/nonexistent/csv.csv") is None


class TestModelMap:
    def test_parse_model_map(self):
        m = ba.parse_model_map("opencode=litellm/swift-qwen4-35b-a3b,agy=claude-x")
        assert m == {"opencode": "litellm/swift-qwen4-35b-a3b", "agy": "claude-x"}

    def test_parse_model_map_empty(self):
        assert ba.parse_model_map("") == {}
        assert ba.parse_model_map(None) == {}


class TestParseArgs:
    def test_defaults(self):
        args = ba.parse_args([])
        assert args.timeout == ba.DEFAULT_TIMEOUT
        assert args.out == ba.DEFAULT_OUT
        assert args.harnesses is None

    def test_harnesses_csv(self):
        args = ba.parse_args(["--harnesses", "opencode,agy"])
        assert args.harnesses == "opencode,agy"


class _patched_tasks_dir:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self._orig = ba.TASKS_DIR
        ba.TASKS_DIR = Path(self.path)
        return self

    def __exit__(self, *exc):
        ba.TASKS_DIR = self._orig
        return False
