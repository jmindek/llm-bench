"""Tests for summarize_provider.py."""

import csv
import sys

sys.path.insert(0, "scripts")

import summarize_provider as sp


def _row(provider, ttft="0.1", decode="100", pp16="1000", pp32="2000", model="model-a", run_id="1"):
    return {
        "run_id": run_id,
        "bench_id": "bench-001",
        "device": "Mac Apple M4 Max",
        "provider": provider,
        "model": model,
        "warm_ttft_s": ttft,
        "avg_gen_tps": decode,
        "pp_tokps_16k": pp16,
        "pp_tokps_32k": pp32,
    }


class TestScoreRun:
    def test_ranking_prefers_lower_ttft_higher_tps(self):
        rows = [
            _row("fast", ttft="0.05", decode="200", pp16="1000", pp32="2000"),
            _row("slow", ttft="0.2", decode="50", pp16="500", pp32="1000"),
        ]
        scores = sp.score_run(rows)
        assert scores["fast"] == 1.0
        assert scores["slow"] < 1.0
        assert scores["fast"] > scores["slow"]

    def test_equal_providers_tie(self):
        rows = [_row("a"), _row("b")]
        scores = sp.score_run(rows)
        assert scores["a"] == scores["b"] == 1.0

    def test_all_zero_row_scores_zero(self):
        rows = [
            _row("ok", ttft="0.1", decode="100", pp16="1000", pp32="2000"),
            _row("failed", ttft="0.0", decode="0.0", pp16="0.0", pp32="0.0"),
        ]
        scores = sp.score_run(rows)
        assert scores["failed"] == 0.0
        assert scores["ok"] == 1.0

    def test_missing_pp32_all_rows_no_penalty(self):
        rows = [
            _row("a", ttft="0.05", decode="100", pp16="1000", pp32=""),
            _row("b", ttft="0.1", decode="100", pp16="1000", pp32=""),
        ]
        scores = sp.score_run(rows)
        assert scores["a"] == 1.0
        assert scores["b"] < 1.0

    def test_missing_pp32_some_rows_treated_worst(self):
        rows = [
            _row("full", ttft="0.05", decode="100", pp16="1000", pp32="2000"),
            _row("missing", ttft="0.05", decode="100", pp16="1000", pp32=""),
        ]
        scores = sp.score_run(rows)
        assert scores["full"] == 1.0
        assert scores["missing"] < 1.0

    def test_ttft_weight_controls_sensitivity(self):
        rows = [
            _row("a", ttft="0.05", decode="100", pp16="1000", pp32="2000"),
            _row("b", ttft="0.1", decode="100", pp16="1000", pp32="2000"),
        ]
        low = sp.score_run(rows, ttft_weight=0.1, decode_weight=0.9)
        high = sp.score_run(rows, ttft_weight=0.9, decode_weight=0.1)
        assert high["b"] < low["b"]

    def test_mismatched_model_name_does_not_affect_ranking(self):
        rows = [
            _row("a", ttft="0.05", model="/Users/x/.omlx/models/model-a"),
            _row("b", ttft="0.1", model="model-a"),
        ]
        scores = sp.score_run(rows)
        assert scores["a"] > scores["b"]

    def test_provider_with_multiple_rows_is_averaged(self):
        rows = [
            _row("p", ttft="0.1", decode="100", pp16="1000", pp32="2000"),
            _row("p", ttft="0.3", decode="300", pp16="3000", pp32="6000"),
            _row("q", ttft="0.2", decode="200", pp16="2000", pp32="4000"),
        ]
        scores = sp.score_run(rows)
        # p's average equals q's metrics -> tie
        assert scores["p"] == scores["q"] == 1.0


class TestSummarizeRows:
    def test_groups_by_run_id_and_ranks(self):
        rows = [
            _row("a", ttft="0.05"),
            _row("b", ttft="0.1"),
            _row("c", ttft="0.2"),
        ]
        summary = sp.summarize_rows(rows)
        assert len(summary) == 1
        s = summary[0]
        assert s["run_id"] == "1"
        assert s["top_provider"] == "a"
        assert s["runner_up"] == "b"
        assert s["losers"] == "c"
        assert s["top_provider_mp_value"] > s["runner_up_mp_value"]

    def test_single_provider_no_runner_up(self):
        summary = sp.summarize_rows([_row("a")])
        s = summary[0]
        assert s["top_provider"] == "a"
        assert s["runner_up"] == ""
        assert s["runner_up_mp_value"] == ""
        assert s["losers"] == ""

    def test_model_name_uses_basename(self):
        rows = [_row("a", model="/Users/x/.omlx/models/Nemotron-Labs-Dory2.0-4B")]
        summary = sp.summarize_rows(rows)
        assert summary[0]["model_name"] == "Nemotron-Labs-Dory2.0-4B"

    def test_multiple_run_ids_sorted(self):
        rows = [_row("a", run_id="10"), _row("b", run_id="2"), _row("c", run_id="1")]
        summary = sp.summarize_rows(rows)
        assert [s["run_id"] for s in summary] == ["1", "2", "10"]

    def test_multiple_models_joined(self):
        rows = [
            _row("a", model="model-a"),
            _row("b", model="model-b"),
        ]
        summary = sp.summarize_rows(rows)
        assert summary[0]["model_name"] == "model-a;model-b"

    def test_excluded_provider_skipped(self):
        rows = [
            _row("litellm", ttft="0.01"),
            _row("omlx", ttft="0.2"),
            _row("llama.cpp", ttft="0.3"),
        ]
        summary = sp.summarize_rows(rows, excluded=["litellm"])
        s = summary[0]
        assert s["top_provider"] == "omlx"
        assert s["runner_up"] == "llama.cpp"
        assert s["losers"] == ""
        assert "litellm" not in s["_scores"]

    def test_run_only_excluded_is_omitted(self):
        rows = [_row("litellm", ttft="0.01")]
        assert sp.summarize_rows(rows, excluded=["litellm"]) == []

    def test_custom_excluded_list(self):
        rows = [
            _row("a", ttft="0.1"),
            _row("b", ttft="0.2"),
        ]
        summary = sp.summarize_rows(rows, excluded=["a"])
        assert summary[0]["top_provider"] == "b"

    def test_load_excluded_providers(self, tmp_path):
        cfg = tmp_path / "providers.json"
        cfg.write_text('{"exclude": ["LiteLLM"]}')
        assert sp.load_excluded_providers(cfg) == ["litellm"]
        assert sp.load_excluded_providers(tmp_path / "missing.json") == []


class TestWriteSummary:
    def test_default_output_name(self):
        assert sp.DEFAULT_OUT.name == "model-provider-benchmark-summary.csv"

    def test_write_summary_columns(self, tmp_path):
        rows = [_row("a"), _row("b"), _row("c")]
        summary = sp.summarize_rows(rows)
        out = tmp_path / "summary.csv"
        sp.write_summary(summary, out)
        with open(out, newline="") as f:
            reader = csv.DictReader(f)
            got = list(reader)
        assert reader.fieldnames == sp.SUMMARY_COLUMNS
        assert len(got) == 1
        assert got[0]["top_provider"] == "a"
        assert got[0]["runner_up"] == "b"
        assert got[0]["losers"] == "c"


class TestParseArgs:
    def test_defaults(self):
        args = sp.parse_args([])
        assert args.ttft_weight == 0.4
        assert args.decode_weight == 0.3
        assert args.pp16k_weight == 0.15
        assert args.pp32k_weight == 0.15

    def test_custom_weights(self):
        args = sp.parse_args(["--ttft-weight", "0.7", "--decode-weight", "0.1"])
        assert args.ttft_weight == 0.7
        assert args.decode_weight == 0.1
