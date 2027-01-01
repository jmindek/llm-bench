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


class TestExplanation:
    def test_explanation_present_and_within_50_words(self):
        rows = [_row("a", wall="1.0"), _row("b", wall="2.0")]
        s = sb.summarize_rows(rows)[0]
        assert s["explanation"]
        assert len(s["explanation"].split()) <= 50

    def test_fast_prefill_model_speed_and_advice(self):
        rows = [_row("a", wall="1.0"), _row("b", wall="2.0")]
        rows[0]["cache_read"] = "900"  # 90% cached -> high-cache advice applies
        speeds = {"swift-qwen4-35b-a3b": {"ttft_s": 0.05, "decode_tps": 218.0, "pp16k": 50404.0, "pp32k": 97915.0}}
        s = sb.summarize_rows(rows, speeds=speeds)[0]
        assert "Prefill 50404 tok/s" in s["model_speed"]
        assert "Fast prefill makes large system prompts cheap." in s["model_speed"]
        assert "Prefill" not in s["explanation"]
        assert "Prefer fast-prefill, high-cache models" in s["explanation"]

    def test_fast_prefill_without_cache_omits_high_cache_advice(self):
        rows = [_row("a", wall="1.0"), _row("b", wall="2.0")]
        speeds = {"swift-qwen4-35b-a3b": {"ttft_s": 0.05, "decode_tps": 218.0, "pp16k": 50404.0, "pp32k": 97915.0}}
        s = sb.summarize_rows(rows, speeds=speeds)[0]
        assert "Fast prefill makes large system prompts cheap." in s["model_speed"]
        assert "Prefer fast-prefill, high-cache models" not in s["explanation"]

    def test_slow_prefill_model_speed_and_advice(self):
        rows = [_row("a", wall="1.0"), _row("b", wall="2.0")]
        speeds = {"swift-qwen4-35b-a3b": {"ttft_s": 0.03, "decode_tps": 244.0, "pp16k": 2146.0, "pp32k": 0.0}}
        s = sb.summarize_rows(rows, speeds=speeds)[0]
        assert "Slow prefill makes large system prompts costly." in s["model_speed"]
        assert "Slow prefill: keep prompts small or heavily cached." in s["explanation"]

    def test_explanation_without_speed(self):
        rows = [_row("a", wall="1.0"), _row("b", wall="2.0")]
        s = sb.summarize_rows(rows, speeds={})[0]
        assert s["model_speed"] == ""
        assert "Prefill" not in s["explanation"]
        assert s["explanation"]

    def test_single_harness_explanation(self):
        s = sb.summarize_rows([_row("a")])[0]
        assert "only harness" in s["explanation"]

    def test_cache_clause(self):
        rows = [_row("a", wall="1.0", inp="100", out="10"), _row("b", wall="2.0", inp="100", out="10")]
        rows[0]["cache_read"] = "900"
        s = sb.summarize_rows(rows, speeds={})[0]
        assert "a cached 90% of prompt." in s["explanation"]

    def test_cache_clause_when_runner_up_cached_more_but_slower(self):
        rows = [_row("a", wall="1.0", inp="100", out="10"), _row("b", wall="2.0", inp="100", out="10")]
        rows[1]["cache_read"] = "900"  # runner-up b cached 90% but slower
        s = sb.summarize_rows(rows, speeds={})[0]
        assert s["top_harness"] == "a"
        assert "b cached 90% of prompt but ran slower." in s["explanation"]

    def test_explanation_leads_with_winner_and_task_wins(self):
        rows = [
            _row("a", task="t1", wall="1.0"),
            _row("b", task="t1", wall="4.0"),
            _row("a", task="t2", wall="2.0"),
            _row("b", task="t2", wall="1.0"),
        ]
        s = sb.summarize_rows(rows, speeds={})[0]
        assert s["top_harness"] == "a"
        assert s["explanation"].startswith("a beat b on 1/2 tasks")

    def test_task_scores_returns_per_task(self):
        rows = [
            _row("a", task="t1", wall="1.0"),
            _row("b", task="t1", wall="2.0"),
            _row("a", task="t2", wall="2.0"),
            _row("b", task="t2", wall="1.0"),
        ]
        per = sb.task_scores(rows)
        assert [t for t, _ in per["a"]] == ["t1", "t2"]
        assert per["a"][0][1] > per["a"][1][1]
        assert per["b"][1][1] > per["b"][0][1]

    def test_winner_fewer_output_clause(self):
        rows = [
            _row("a", wall="1.0", out="10"),
            _row("b", wall="2.0", out="90"),
        ]
        s = sb.summarize_rows(rows, speeds={})[0]
        assert s["top_harness"] == "a"
        assert "needed fewer output tokens (fewer turns)" in s["explanation"]

    def test_winner_fresh_input_clause_when_more_output(self):
        rows = [
            _row("a", wall="1.0", inp="10", out="100"),
            _row("b", wall="2.0", inp="100", out="10"),
        ]
        s = sb.summarize_rows(rows, speeds={})[0]
        assert s["top_harness"] == "a"
        assert "sent less fresh input" in s["explanation"]

    def test_fit_clauses_enforces_word_budget(self):
        text = sb._fit_clauses(["one two three", "four five", "six seven"], max_words=4)
        assert text == "one two three"

    def test_load_provider_speeds_prefers_highest_pp(self, tmp_path):
        p = tmp_path / "prov.csv"
        p.write_text(
            "provider,model,warm_ttft_s,avg_gen_tps,pp_tokps_16k,pp_tokps_32k\n"
            "omlx,Qwen3.6-35B-A3B-oQ4e-mtp,0.05,217.6,50404,97915\n"
            "llama.cpp,Qwen3.6-35B-A3B-oQ4e-mtp,0.1,50,1000,\n"
        )
        speeds = sb.load_provider_speeds(p)
        assert speeds["qwen3.6-35b-a3b-oq4e-mtp"]["pp16k"] == 50404.0
        assert speeds["qwen3.6-35b-a3b-oq4e-mtp"]["decode_tps"] == 217.6

    def test_load_provider_speeds_missing_file(self, tmp_path):
        assert sb.load_provider_speeds(tmp_path / "missing.csv") == {}

    def test_speed_for_model_exact_only(self):
        speeds = {
            "qwen-35b-hifi": {"ttft_s": 0.052, "decode_tps": 217.6, "pp16k": 50404.0, "pp32k": 97915.0},
            "swift-qwen4-35b-a3b-gsq-rco-q3_k": {"ttft_s": 0.03, "decode_tps": 243.7, "pp16k": 2146.0, "pp32k": 0.0},
        }
        assert sb._speed_for_model("qwen-35b-hifi", speeds)["pp16k"] == 50404.0
        assert sb._speed_for_model("swift-qwen4-35b-a3b-gsq-rco-q3_k", speeds)["pp16k"] == 2146.0
        # Partial names must NOT match: fuzzy matching can attribute another model's speed.
        assert sb._speed_for_model("swift-qwen4-35b-a3b", speeds) is None
        assert sb._speed_for_model("unknown", speeds) is None


class TestStripProvider:
    def test_strip_single_segment(self):
        assert sb._strip_provider("litellm/swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"
        assert sb._strip_provider("swift-qwen4-35b-a3b") == "swift-qwen4-35b-a3b"

    def test_keep_multi_segment(self):
        assert (
            sb._strip_provider("openrouter/~deepseek/deepseek-v4-flash-latest")
            == "openrouter/~deepseek/deepseek-v4-flash-latest"
        )
