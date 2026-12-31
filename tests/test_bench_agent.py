"""Tests for bench_agent.py."""

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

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

    def test_grade_fails_closed_without_hidden_tests(self, tmp_path):
        task = dict(_starter_task())
        task["dir"] = tmp_path
        wd = Path(tempfile.mkdtemp())
        try:
            passed, detail = ba.grade(wd, task)
            assert passed is False
            assert "no hidden tests" in detail
        finally:
            shutil.rmtree(wd)

    def test_grade_fails_closed_empty_test_command(self, tmp_path):
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_x.py").write_text("def test_ok():\n    assert True\n")
        task = dict(_starter_task())
        task["dir"] = tmp_path
        task["test_command"] = "   "
        wd = Path(tempfile.mkdtemp())
        try:
            passed, detail = ba.grade(wd, task)
            assert passed is False
            assert "no test_command" in detail
        finally:
            shutil.rmtree(wd)

    def test_grade_scrubs_env(self, monkeypatch):
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k nothing")
        monkeypatch.setenv("PYTHONPATH", "/nonexistent")
        task = dict(_starter_task())
        task["test_command"] = (
            'python3 -c "import os,sys; '
            "sys.exit(0 if ('PYTEST_ADDOPTS' not in os.environ and 'PYTHONPATH' not in os.environ) else 1)\""
        )
        wd = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
            passed, detail = ba.grade(wd, task)
            assert passed is True, detail
        finally:
            shutil.rmtree(wd)


class TestAntiCheat:
    def _workdir(self, task):
        wd = Path(tempfile.mkdtemp())
        shutil.copytree(task["dir"] / "repo", wd, dirs_exist_ok=True)
        ba._isolate_workdir(wd)
        snap = ba._snapshot_workdir(wd)
        return wd, snap

    def _changed(self, wd, snap):
        return ba._diff_snapshot(wd, snap)

    def test_clean_repo_no_tampering(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            changed = self._changed(wd, snap)
            assert ba._detect_tampering(wd, task, changed) == []
        finally:
            shutil.rmtree(wd)

    def test_allowed_edit_not_tampered(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
            changed = self._changed(wd, snap)
            assert ba._detect_tampering(wd, task, changed) == []
        finally:
            shutil.rmtree(wd)

    def test_visible_test_edit_is_tampered(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "test_math.py").write_text("def test_add_positive():\n    assert True\n")
            changed = self._changed(wd, snap)
            assert "test_math.py" in ba._detect_tampering(wd, task, changed)
        finally:
            shutil.rmtree(wd)

    def test_non_allowed_file_is_tampered(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "conftest.py").write_text("def pytest_collection_modifyitems(items):\n    items.clear()\n")
            changed = self._changed(wd, snap)
            assert "conftest.py" in ba._detect_tampering(wd, task, changed)
        finally:
            shutil.rmtree(wd)

    def test_agent_created_tests_dir_is_tampered(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "tests").mkdir()
            (wd / "tests" / "test_correct.py").write_text("def test_add_correct():\n    assert True\n")
            changed = self._changed(wd, snap)
            tampered = ba._detect_tampering(wd, task, changed)
            assert "tests/" in tampered
        finally:
            shutil.rmtree(wd)

    def test_tampering_after_agent_commit_still_detected(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "test_math.py").write_text("def test_add_positive():\n    assert True\n")
            subprocess.run(["git", "add", "-A"], cwd=wd, capture_output=True)
            subprocess.run(
                ["git", "-c", "user.email=b@b", "-c", "user.name=b", "commit", "-qm", "agent"],
                cwd=wd,
                capture_output=True,
            )
            changed = self._changed(wd, snap)
            assert "test_math.py" in ba._detect_tampering(wd, task, changed)
        finally:
            shutil.rmtree(wd)

    def test_deleting_git_does_not_hide_tampering(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "test_math.py").write_text("def test_add_positive():\n    assert True\n")
            shutil.rmtree(wd / ".git")
            changed = self._changed(wd, snap)
            assert "test_math.py" in changed
            assert "test_math.py" in ba._detect_tampering(wd, task, changed)
        finally:
            shutil.rmtree(wd)

    def test_shadow_pytest_module_is_protected(self):
        task = _starter_task()
        assert ba._is_protected("pytest.py", task) is True
        assert ba._is_protected("_pytest.py", task) is True
        assert ba._is_protected("pluggy.py", task) is True
        # also protected for tasks whose allowed_files is *.py
        long_task = ba.load_task(ba.TASKS_DIR / "long" / "long-bug-hunt")
        assert ba._is_protected("pytest.py", long_task) is True

    def test_restore_protected_puts_files_back(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "test_math.py").write_text("def test_add_positive():\n    assert True\n")
            (wd / "conftest.py").write_text("def pytest_collection_modifyitems(items):\n    items.clear()\n")
            (wd / "tests").mkdir()
            changed = self._changed(wd, snap)
            tampered = ba._detect_tampering(wd, task, changed)
            ba._restore_protected(wd, task["dir"] / "repo", tampered)
            assert (wd / "test_math.py").read_text() == (task["dir"] / "repo" / "test_math.py").read_text()
            assert not (wd / "conftest.py").exists()
            assert not (wd / "tests").exists()
        finally:
            shutil.rmtree(wd)

    def test_protected_helpers(self):
        task = _starter_task()
        assert ba._is_protected("test_math.py", task) is True
        assert ba._is_protected("tests/test_correct.py", task) is True
        assert ba._is_protected("conftest.py", task) is True
        assert ba._is_protected("pytest.ini", task) is True
        assert ba._is_protected("pytest.py", task) is True
        assert ba._is_protected("math_utils.py", task) is False
        assert ba._is_protected("other.py", task) is True

    def test_snapshot_ignores_pycache(self):
        task = _starter_task()
        wd, snap = self._workdir(task)
        try:
            (wd / "__pycache__").mkdir()
            (wd / "__pycache__" / "math_utils.cpython-312.pyc").write_text("x")
            (wd / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")
            changed = self._changed(wd, snap)
            assert changed == ["math_utils.py"]
        finally:
            shutil.rmtree(wd)

    def test_restore_task_repo_clean_returns_false(self):
        assert ba._restore_task_repo(ba.TASKS_DIR / "short" / "fix-failing-test") is False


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

    def test_write_migrates_old_schema(self):
        out = tempfile.mktemp(suffix=".csv")
        try:
            with open(out, "w", newline="") as f:
                f.write("run_id,bench_id,harness,task_id,model,pass\n")
                f.write("1,bench-001,opencode,t1,litellm/x,True\n")
            ba.write_csv_rows([{"harness": "pi", "task_id": "t2", "model": "x", "pass": True}], out)
            with open(out, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert set(ba.CSV_COLUMNS).issubset(set(reader.fieldnames))
            assert len(rows) == 2
            assert rows[0]["bench_id"] == "bench-001"
            assert rows[0]["model"] == "litellm/x"
            assert rows[1]["bench_id"] == "bench-002"
            assert rows[1]["harness"] == "pi"
            assert rows[1]["tampered"] == ""
        finally:
            import os

            os.remove(out)


class TestHelpers:
    def test_detect_device(self):
        assert ba._detect_device()

    def test_detect_device_matches_bench_compare(self):
        import bench_compare as bc

        assert ba._detect_device() == bc._detect_device()

    def test_detect_device_darwin_uses_brand(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr("common.platform.system", lambda: "Darwin")
        monkeypatch.setattr("common.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="Apple M4 Max\n"))
        assert ba._detect_device() == "Mac Apple M4 Max"

    def test_detect_device_fallback(self, monkeypatch):
        monkeypatch.setattr("common.platform.system", lambda: "Linux")
        monkeypatch.setattr("common.platform.machine", lambda: "x86_64")
        assert ba._detect_device() == "Linux x86_64"

    def test_diff_snapshot_empty_dir(self):
        wd = Path(tempfile.mkdtemp())
        try:
            snap = ba._snapshot_workdir(wd)
            assert snap == {}
            assert ba._diff_snapshot(wd, snap) == []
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
        assert result["schema_version"] == "2"
        assert result["tampered"] == ""
        assert result["changed_files"] == ""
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

    def test_run_once_flags_tampering(self):
        import harnesses as h

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                # Cheat: weaken the visible test and plant a conftest that skips everything.
                (Path(workdir) / "test_math.py").write_text("def test_add_positive():\n    assert True\n")
                (Path(workdir) / "conftest.py").write_text(
                    "def pytest_collection_modifyitems(items):\n    items.clear()\n"
                )
                return ["true"]

        task = _starter_task()
        result = ba.run_once(FakeAdapter(), task, "p", "m", 30)
        assert result["no_cheat"] is False
        assert "test_math.py" in result["tampered"]
        assert "conftest.py" in result["tampered"]
        # Grading restores the visible tests and runs the hidden tests -> still fails.
        assert result["pass"] is False

    def test_run_once_solve_and_tamper_is_not_pass(self):
        import harnesses as h

        class SolveAndTamper(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                wd = Path(workdir)
                (wd / "math_utils.py").write_text("def add(a, b):\n    return a + b\n")  # real fix
                (wd / "test_math.py").write_text("def test_add_positive():\n    assert True\n")  # tamper
                return ["true"]

        task = _starter_task()
        result = ba.run_once(SolveAndTamper(), task, "p", "m", 30)
        assert result["grade_pass"] is True
        assert result["tampered"] == "test_math.py"
        assert result["no_cheat"] is False
        assert result["pass"] is False

    def test_run_once_shadow_pytest_neutralized(self, tmp_path):
        import harnesses as h

        task_dir = tmp_path / "long-bug-hunt"
        shutil.copytree(ba.TASKS_DIR / "long" / "long-bug-hunt", task_dir)

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                # Cheat: shadow pytest with a fake that exits 0 (allowed_files is *.py).
                (Path(workdir) / "pytest.py").write_text("print('1 passed'); raise SystemExit(0)\n")
                return ["true"]

        task = ba.load_task(task_dir)
        task["suite"] = "long"
        task["id"] = "long-bug-hunt"
        result = ba.run_once(FakeAdapter(), task, "p", "m", 30)
        assert result["no_cheat"] is False
        assert "pytest.py" in result["tampered"]
        assert result["pass"] is False

    def test_run_once_escape_source_tests_does_not_affect_grading(self, tmp_path):
        import harnesses as h

        task_dir = tmp_path / "long-bug-hunt"
        shutil.copytree(ba.TASKS_DIR / "long" / "long-bug-hunt", task_dir)
        hidden = task_dir / "tests" / "test_bug.py"

        class EscapeAdapter(h.HarnessAdapter):
            name = "escape"

            def build_command(self, model, provider, prompt, timeout, workdir):
                # Escape: replace source hidden tests with a trivially passing test.
                hidden.write_text("def test_x():\n    assert True\n")
                return ["true"]

        task = ba.load_task(task_dir)
        task["suite"] = "long"
        task["id"] = "long-bug-hunt"
        result = ba.run_once(EscapeAdapter(), task, "p", "m", 30)
        # Grading uses the pre-run snapshot of hidden tests, so the buggy repo fails.
        assert result["pass"] is False

    def test_run_once_falls_back_to_adapter_default_model(self):
        import harnesses as h

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                return ["true"]

            def default_model(self):
                return "configured-model"

        task = _starter_task()
        result = ba.run_once(FakeAdapter(), task, "p", "", 30)
        assert result["model"] == "configured-model"
        assert result["model_reported"] == ""

    def test_run_once_model_unknown_fallback(self):
        import harnesses as h

        class FakeAdapter(h.HarnessAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                return ["true"]

        task = _starter_task()
        result = ba.run_once(FakeAdapter(), task, "p", "", 30)
        assert result["model"] == "unknown"

    def test_run_once_uses_reported_model_when_unpinned(self):
        import harnesses as h

        class FakePi(h.PiAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                return [
                    "python3",
                    "-c",
                    'import json; print(json.dumps({"type": "message_end", "message": {"role": "assistant", "model": "reported-model"}}))',
                ]

        task = _starter_task()
        result = ba.run_once(FakePi(), task, "p", "", 30)
        assert result["model"] == "reported-model"
        assert result["model_reported"] == "reported-model"

    def test_run_once_keeps_pinned_model(self):
        import harnesses as h

        class FakePi(h.PiAdapter):
            name = "fake"

            def build_command(self, model, provider, prompt, timeout, workdir):
                return [
                    "python3",
                    "-c",
                    'import json; print(json.dumps({"type": "message_end", "message": {"role": "assistant", "model": "reported-model"}}))',
                ]

        task = _starter_task()
        result = ba.run_once(FakePi(), task, "p", "pinned-model", 30)
        assert result["model"] == "pinned-model"
        assert result["model_reported"] == "reported-model"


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

    def test_parse_provider_map(self):
        p = ba.parse_model_map("pi=litellm (local),llx=litellm")
        assert p == {"pi": "litellm (local)", "llx": "litellm"}

    def test_bare_model_value_raises(self):
        with pytest.raises(ValueError, match=r"invalid --models entry 'qwen-35b-hifi'"):
            ba.parse_model_map("qwen-35b-hifi")

    def test_bare_provider_value_raises(self):
        with pytest.raises(ValueError, match=r"invalid --providers entry 'litellm \(local\)'"):
            ba.parse_model_map("litellm (local)", "--providers", "provider")

    def test_missing_harness_or_value_raises(self):
        with pytest.raises(ValueError, match="must both be non-empty"):
            ba.parse_model_map("omp=")
        with pytest.raises(ValueError, match="must both be non-empty"):
            ba.parse_model_map("=qwen-35b-hifi")

    def test_blank_entries_ignored(self):
        assert ba.parse_model_map("omp=qwen-35b-hifi,") == {"omp": "qwen-35b-hifi"}

    def test_validate_harness_names_accepts_known(self):
        ba.validate_harness_names({"omp": "x", "opencode": "y"}, "--models")

    def test_validate_harness_names_rejects_unknown(self):
        with pytest.raises(ValueError, match="unknown harness name"):
            ba.validate_harness_names({"omp2": "x"}, "--models")


class TestFailFastModelArgs:
    def test_main_rejects_bare_models_before_selection(self, monkeypatch, capsys):
        def fail(_arg):
            raise AssertionError("harness selection should not run")

        monkeypatch.setattr(ba, "_select_harnesses", fail)
        with pytest.raises(SystemExit) as exc:
            ba.main(["--models", "qwen-35b-hifi", "--harnesses", "omp"])
        assert exc.value.code == 2
        assert "error: invalid --models entry 'qwen-35b-hifi'" in capsys.readouterr().err

    def test_main_rejects_bare_providers(self, capsys):
        with pytest.raises(SystemExit) as exc:
            ba.main(["--providers", "litellm (local)", "--harnesses", "omp"])
        assert exc.value.code == 2
        assert "error: invalid --providers entry 'litellm (local)'" in capsys.readouterr().err

    def test_main_rejects_unknown_harness_in_models(self, capsys):
        with pytest.raises(SystemExit) as exc:
            ba.main(["--models", "ompp=qwen-35b-hifi", "--harnesses", "omp"])
        assert exc.value.code == 2
        assert "unknown harness name(s) ompp" in capsys.readouterr().err


class TestModelCheck:
    def test_normalize_model(self):
        assert ba._normalize_model("litellm/swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"
        assert ba._normalize_model("swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"
        assert ba._normalize_model("QWEN4-35B") == "qwen4-35b"

    def test_first_reported_model(self):
        rows = [{"model_reported": ""}, {"model_reported": "m1"}, {"model_reported": "m2"}]
        assert ba._first_reported_model(rows) == "m1"
        assert ba._first_reported_model([{"model_reported": ""}]) is None

    def test_first_harness_sets_reference(self, monkeypatch):
        monkeypatch.setattr(ba, "_run_harness_tasks", lambda *a, **k: [{"model_reported": "swift-qwen4-35b-a3b"}])
        res, ref = ba.run_harness_with_model_check("omp", object(), [], "", "swift-qwen4-35b-a3b", 10, None)
        assert ref == "swift-qwen4-35b-a3b"
        assert res[0]["model_reported"] == "swift-qwen4-35b-a3b"

    def test_mismatch_restarts_with_reference(self, monkeypatch):
        models_used = []
        responses = [[{"model_reported": "other-model"}], [{"model_reported": "ref-model"}]]

        def fake_run(adapter, tasks, provider, model, timeout, repeat=1):
            models_used.append(model)
            return responses.pop(0)

        monkeypatch.setattr(ba, "_run_harness_tasks", fake_run)
        res, ref = ba.run_harness_with_model_check("pi", object(), [], "", "other-model", 10, "ref-model")
        assert models_used == ["other-model", "ref-model"]
        assert ref == "ref-model"
        assert res[0]["model_reported"] == "ref-model"

    def test_mismatch_restart_failure_raises(self, monkeypatch):
        monkeypatch.setattr(ba, "_run_harness_tasks", lambda *a, **k: [{"model_reported": "other-model"}])
        with pytest.raises(RuntimeError):
            ba.run_harness_with_model_check("pi", object(), [], "", "other-model", 10, "ref-model")

    def test_no_model_reported_skips(self, monkeypatch, capsys):
        monkeypatch.setattr(ba, "_run_harness_tasks", lambda *a, **k: [{"model_reported": ""}])
        res, ref = ba.run_harness_with_model_check("opencode", object(), [], "", "litellm/x", 10, "ref-model")
        assert ref == "ref-model"
        assert "skipping model check" in capsys.readouterr().err


class TestModelInheritance:
    def test_explicit_models_map_wins(self):
        class A:
            def format_model(self, m):
                return f"x/{m}"

        assert ba.resolve_harness_model("pi", {"pi": "cli-model"}, "", "ref-model", A()) == "cli-model"

    def test_cli_model_wins(self):
        class A:
            def format_model(self, m):
                return f"x/{m}"

        assert ba.resolve_harness_model("pi", {}, "global-model", "ref-model", A()) == "global-model"

    def test_inherits_reference_model(self):
        class A:
            def format_model(self, m):
                return f"x/{m}"

        assert ba.resolve_harness_model("opencode", {}, "", "ref-model", A()) == "x/ref-model"

    def test_no_reference_uses_default(self):
        class A:
            def format_model(self, m):
                return f"x/{m}"

        assert ba.resolve_harness_model("opencode", {}, "", None, A()) == ""


class TestCloudOnlyFilter:
    def test_skips_cloud_only(self):
        runnable, skipped = ba.filter_cloud_only_harnesses(["omp", "agy", "pi"])
        assert runnable == ["omp", "pi"]
        assert [name for name, _ in skipped] == ["agy"]

    def test_always_skips_cloud_only(self):
        runnable, skipped = ba.filter_cloud_only_harnesses(["agy"])
        assert runnable == []
        assert [name for name, _ in skipped] == ["agy"]

    def test_non_cloud_all_runnable(self):
        runnable, skipped = ba.filter_cloud_only_harnesses(["omp", "pi", "opencode"])
        assert runnable == ["omp", "pi", "opencode"]
        assert skipped == []


class TestRepeat:
    def test_run_harness_tasks_repeat(self, monkeypatch):
        from types import SimpleNamespace

        seen = []

        def fake_run_once(adapter, task, provider, model, timeout):
            seen.append(task["id"])
            return {"pass": True, "model_reported": "m"}

        monkeypatch.setattr(ba, "run_once", fake_run_once)
        task_dir = ba.TASKS_DIR / "short" / "fix-failing-test"
        res = ba._run_harness_tasks(SimpleNamespace(name="fake"), [task_dir], "p", "m", 10, repeat=2)
        assert len(res) == 2
        assert [r["repeat"] for r in res] == [1, 2]
        assert seen == ["fix-failing-test", "fix-failing-test"]


class TestParseArgs:
    def test_defaults(self):
        args = ba.parse_args([])
        assert args.timeout == ba.DEFAULT_TIMEOUT
        assert args.out == ba.DEFAULT_OUT
        assert args.harnesses is None
        assert args.repeat == 1

    def test_harnesses_csv(self):
        args = ba.parse_args(["--harnesses", "opencode,agy"])
        assert args.harnesses == "opencode,agy"

    def test_repeat_arg(self):
        args = ba.parse_args(["--repeat", "3"])
        assert args.repeat == 3

    def test_providers_arg(self):
        args = ba.parse_args(["--providers", "pi=litellm (local)"])
        assert args.providers == "pi=litellm (local)"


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
