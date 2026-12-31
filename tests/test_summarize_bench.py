"""Tests for summarize_bench.py."""

import csv
import sys

sys.path.insert(0, "scripts")

import summarize_bench as sb


def _row(
    harness, task="t1", pass_="True", wall="2.0", inp="100", out="50", timed_out="False", no_cheat="True", tampered=""
):
    return {
        "run_id": "1",
        "bench_id": "bench-001",
        "harness": harness,
        "suite": "short",
        "task_id": task,
        "model": "litellm/swift-qwen4-35b-a3b",
        "pass": pass_,
        "wall_time_s": wall,
        "input_tokens": inp,
        "output_tokens": out,
        "timed_out": timed_out,
        "no_cheat": no_cheat,
        "tampered": tampered,
    }


class TestScoreRun:
    def test_ranking_prefers_faster_cheaper(self):
        rows = [
            _row("fast", wall="1.0", inp="100", out="50"),
            _row("slow", wall="4.0", inp="100", out="50"),
        ]
        scores = sb.score_run(rows)
        assert scores["fast"] > scores["slow"]
        assert scores["fast"] == 1.0  # best on every metric

    def test_wall_time_weighted_highest_by_default(self):
        # same cost, differing wall time; wall weight should dominate
        rows = [
            _row("a", wall="1.0", inp="100", out="100"),
            _row("b", wall="2.0", inp="100", out="100"),
        ]
        assert sb.score_run(rows)["a"] > sb.score_run(rows)["b"]

    def test_failed_pass_lowers_score(self):
        rows = [
            _row("ok", pass_="True"),
            _row("fail", pass_="False"),
        ]
        assert sb.score_run(rows)["ok"] > sb.score_run(rows)["fail"]

    def test_tampered_lowers_score(self):
        rows = [
            _row("clean"),
            _row("cheat", tampered="test_math.py", no_cheat="False"),
        ]
        assert sb.score_run(rows)["clean"] > sb.score_run(rows)["cheat"]

    def test_no_cheat_false_lowers_score(self):
        rows = [
            _row("clean"),
            _row("cheat", no_cheat="False"),
        ]
        assert sb.score_run(rows)["clean"] > sb.score_run(rows)["cheat"]

    def test_timed_out_lowers_score(self):
        rows = [
            _row("clean"),
            _row("timeout", timed_out="True"),
        ]
        assert sb.score_run(rows)["clean"] > sb.score_run(rows)["timeout"]

    def test_penalty_multiplies_per_bad_event(self, monkeypatch):
        # force equal metrics so only penalties differ
        monkeypatch.setattr(sb, "_ratios", lambda values: {h: 1.0 for h in values})
        rows = [
            _row("clean"),
            _row("one", timed_out="True"),
            _row("two", timed_out="True", no_cheat="False"),
        ]
        scores = sb.score_run(rows, penalty_factor=0.5)
        assert scores["clean"] == 1.0
        assert scores["one"] == 0.5
        assert scores["two"] == 0.25

    def test_missing_telemetry_not_rewarded(self):
        rows = [
            _row("reported", inp="100", out="100"),
            _row("zero", inp="0", out="0"),
        ]
        scores = sb.score_run(rows)
        assert scores["reported"] > scores["zero"]

    def test_missing_task_scores_zero_for_harness(self):
        rows = [
            _row("a", task="t1"),
            _row("a", task="t2"),
            _row("b", task="t1"),
        ]
        scores = sb.score_run(rows)
        assert scores["a"] > scores["b"]


class TestSummarizeRows:
    def test_groups_by_run_id_and_ranks(self):
        rows = [
            _row("a", wall="1.0"),
            _row("b", wall="2.0"),
            _row("c", wall="3.0"),
        ]
        summary = sb.summarize_rows(rows)
        assert len(summary) == 1
        s = summary[0]
        assert s["run_id"] == "1"
        assert s["model_name"] == "swift-qwen4-35b-a3b"
        assert s["top_harness"] == "a"
        assert s["runner_up"] == "b"
        assert s["losers"] == "c"
        assert s["top_harness_mh_value"] > s["runner_up_mh_value"]

    def test_strips_provider_prefix_in_model_name(self):
        rows = [
            _row("a", wall="1.0"),
            _row("b", wall="2.0"),
        ]
        rows[1]["model"] = "swift-qwen4-35b-a3b"
        summary = sb.summarize_rows(rows)
        assert summary[0]["model_name"] == "swift-qwen4-35b-a3b"

    def test_single_harness_has_no_runner_up(self):
        summary = sb.summarize_rows([_row("a")])
        s = summary[0]
        assert s["top_harness"] == "a"
        assert s["runner_up"] == ""
        assert s["runner_up_mh_value"] == ""
        assert s["losers"] == ""

    def test_multiple_run_ids(self):
        rows = [_row("a"), _row("b")]
        rows2 = [_row("a", task="t2"), _row("b", task="t2")]
        for r in rows2:
            r["run_id"] = "2"
        summary = sb.summarize_rows(rows + rows2)
        assert [s["run_id"] for s in summary] == ["1", "2"]


class TestWriteSummary:
    def test_default_output_name(self):
        assert sb.DEFAULT_OUT.name == "agent-benchmark-summary.csv"

    def test_write_summary_columns(self, tmp_path):
        rows = [_row("a"), _row("b"), _row("c")]
        summary = sb.summarize_rows(rows)
        out = tmp_path / "summary.csv"
        sb.write_summary(summary, out)
        with open(out, newline="") as f:
            reader = csv.DictReader(f)
            got = list(reader)
        assert reader.fieldnames == sb.SUMMARY_COLUMNS
        assert len(got) == 1
        assert got[0]["top_harness"] == "a"
        assert got[0]["runner_up"] == "b"
        assert got[0]["losers"] == "c"


class TestStripProvider:
    def test_strip_single_segment(self):
        assert sb._strip_provider("litellm/swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"
        assert sb._strip_provider("swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"

    def test_keep_multi_segment(self):
        assert (
            sb._strip_provider("openrouter/~deepseek/deepseek-v4-flash-latest")
            == "openrouter/~deepseek/deepseek-v4-flash-latest"
        )
