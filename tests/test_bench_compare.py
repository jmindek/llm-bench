"""Tests for bench_compare.py."""

import csv
import json
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, "scripts")

import bench_compare as bc

# ---------------------------------------------------------------------------
# Provider discovery tests
# ---------------------------------------------------------------------------


class TestDiscoverProviders:
    """Tests for provider discovery functions."""

    def test_probe_endpoint_reachable(self):
        """Test probing a reachable endpoint."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"data": [{"id": "model-1"}, {"id": "model-2"}]}

        with patch("bench_compare.requests.get", return_value=mock_resp) as mock_get:
            result = bc.probe_endpoint("localhost", 8080, api_key="sk-test")

        assert result is not None
        assert result["name"] == "localhost:8080"
        assert result["url"] == "http://localhost:8080/v1/chat/completions"
        assert result["discovered"] is True
        assert result["api_key"] == "sk-test"
        assert "model-1" in result["models"]
        assert mock_get.call_args[1]["headers"]["Authorization"] == "Bearer sk-test"

    def test_probe_endpoint_unreachable(self):
        """Test probing an unreachable endpoint returns None."""
        import requests as req

        with patch("bench_compare.requests.get", side_effect=req.RequestException("Connection refused")):
            result = bc.probe_endpoint("localhost", 9999)

        assert result is None

    def test_probe_endpoint_tries_env_keys_on_401(self, monkeypatch):
        """On 401, probe retries with candidate env keys and names provider from owned_by."""
        monkeypatch.setattr(bc, "candidate_api_keys", lambda: ["sk-env-key"])
        unauthorized = MagicMock(status_code=401)
        ok = MagicMock(status_code=200)
        ok.headers = {"Server": "uvicorn"}
        ok.json.return_value = {"data": [{"id": "model-x", "owned_by": "omlx"}]}

        with patch("bench_compare.requests.get", side_effect=[unauthorized, ok]) as mock_get:
            result = bc.probe_endpoint("localhost", 8000)

        assert result is not None
        assert result["name"] == "omlx"
        assert result["api_key"] == "sk-env-key"
        assert result["models"] == ["model-x"]
        assert mock_get.call_count == 2
        assert mock_get.call_args_list[1][1]["headers"]["Authorization"] == "Bearer sk-env-key"

    def test_probe_endpoint_names_mlx_lm_from_server_header(self, monkeypatch):
        monkeypatch.setattr(bc, "candidate_api_keys", lambda: [])
        ok = MagicMock(status_code=200)
        ok.headers = {"Server": "BaseHTTP/0.6 Python/3.13.2"}
        ok.json.return_value = {"data": [{"id": "model-y"}]}

        with patch("bench_compare.requests.get", return_value=ok):
            result = bc.probe_endpoint("localhost", 8080)

        assert result["name"] == "mlx-lm"

    def test_probe_endpoint_names_bionic_from_owned_by(self, monkeypatch):
        monkeypatch.setattr(bc, "candidate_api_keys", lambda: [])
        ok = MagicMock(status_code=200)
        ok.headers = {"Server": "Express"}
        ok.json.return_value = {"data": [{"id": "model-b", "owned_by": "Bionic"}]}

        with patch("bench_compare.requests.get", return_value=ok):
            result = bc.probe_endpoint("localhost", 1234)

        assert result["name"] == "bionic"

    def test_probe_endpoint_names_bionic_from_port_1234(self, monkeypatch):
        monkeypatch.setattr(bc, "candidate_api_keys", lambda: [])
        ok = MagicMock(status_code=200)
        ok.headers = {"X-Powered-By": "Express"}
        ok.json.return_value = {"data": [{"id": "model-b", "owned_by": "organization_owner"}]}

        with patch("bench_compare.requests.get", return_value=ok):
            result = bc.probe_endpoint("localhost", 1234)

        assert result["name"] == "bionic"

    def test_probe_endpoint_names_llama_cpp_from_owned_by(self, monkeypatch):
        monkeypatch.setattr(bc, "candidate_api_keys", lambda: [])
        ok = MagicMock(status_code=200)
        ok.headers = {"Server": "llama.cpp"}
        ok.json.return_value = {"data": [{"id": "model-z", "owned_by": "llamacpp"}]}

        with patch("bench_compare.requests.get", return_value=ok):
            result = bc.probe_endpoint("localhost", 8080)

        assert result["name"] == "llama.cpp"

    def test_candidate_api_keys_order_and_dedupe(self, monkeypatch):
        for name in bc.KNOWN_API_KEY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("OMLX_API_KEY", "k1")
        monkeypatch.setenv("OPTIQ_API_KEY", "k1")
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k2")
        monkeypatch.setattr(bc, "load_env_files", lambda paths=None: {})

        assert bc.candidate_api_keys() == ["k1", "k2"]

    def test_candidate_api_keys_reads_env_file(self, monkeypatch):
        for name in bc.KNOWN_API_KEY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(bc, "load_env_files", lambda paths=None: {"OMLX_API_KEY": "k-file"})

        assert bc.candidate_api_keys() == ["k-file"]

    def test_discover_providers_finds_local(self):
        """Discover providers via mocked port probes (no home scan)."""
        probe_results = {
            8080: {
                "name": "localhost:8080",
                "url": "http://localhost:8080/v1/chat/completions",
                "models": ["m1"],
                "discovered": True,
            },
        }

        with patch("bench_compare.probe_endpoint", side_effect=lambda h, p: probe_results.get(p)):
            providers = bc.discover_providers(ask_permission=False, no_scan=True)

        assert len(providers) == 1
        assert providers[0]["name"] == "localhost:8080"

    def test_discover_providers_skips_scan_without_permission(self):
        """Home dir scan is skipped if permission is denied."""
        with (
            patch("bench_compare.probe_endpoint", return_value=None),
            patch("bench_compare.ask_scan_permission", return_value=False),
            patch("bench_compare.scan_home_dirs") as mock_scan,
        ):
            providers = bc.discover_providers(ask_permission=True)

        assert providers == []
        mock_scan.assert_not_called()

    def test_discover_providers_scans_with_permission(self):
        """Home dir scan runs if permission is granted."""
        scanned = [
            {
                "name": "optiq",
                "url": "http://localhost:9000/v1/chat/completions",
                "models": ["m2"],
                "discovered": False,
            }
        ]
        with (
            patch("bench_compare.probe_endpoint", return_value=None),
            patch("bench_compare.ask_scan_permission", return_value=True),
            patch("bench_compare.scan_home_dirs", return_value=scanned) as mock_scan,
        ):
            providers = bc.discover_providers(ask_permission=True)

        assert len(providers) == 1
        assert providers[0]["name"] == "optiq"
        mock_scan.assert_called_once()

    def test_discover_providers_excludes_litellm(self):
        """litellm (proxy) is excluded from discovery via providers.json."""
        scanned = [
            {
                "name": "litellm",
                "url": "http://127.0.0.1:4000/v1/chat/completions",
                "models": ["m"],
                "discovered": False,
            },
            {"name": "omlx", "url": "http://localhost:8000/v1/chat/completions", "models": ["m2"], "discovered": False},
        ]
        with (
            patch("bench_compare.probe_endpoint", return_value=None),
            patch("bench_compare.ask_scan_permission", return_value=True),
            patch("bench_compare.scan_home_dirs", return_value=scanned),
            patch("bench_compare.load_excluded_providers", return_value=["litellm"]),
        ):
            providers = bc.discover_providers(ask_permission=True)
        assert [p["name"] for p in providers] == ["omlx"]

    def test_discover_providers_filters_non_local(self):
        scanned = [
            {
                "name": "remote",
                "url": "https://api.openai.com/v1/chat/completions",
                "models": ["m"],
                "discovered": False,
            },
            {
                "name": "local",
                "url": "http://localhost:8000/v1/chat/completions",
                "models": ["m2"],
                "discovered": False,
            },
            {
                "name": "lan",
                "url": "http://192.168.1.5:8080/v1/chat/completions",
                "models": ["m3"],
                "discovered": False,
            },
        ]
        with (
            patch("bench_compare.probe_endpoint", return_value=None),
            patch("bench_compare.ask_scan_permission", return_value=True),
            patch("bench_compare.scan_home_dirs", return_value=scanned),
            patch("bench_compare.load_excluded_providers", return_value=[]),
        ):
            providers = bc.discover_providers(ask_permission=True)
        assert [p["name"] for p in providers] == ["local", "lan"]

    def test_is_local_url(self):
        for url in (
            "http://localhost:8000/v1",
            "http://127.0.0.1:4000/v1",
            "http://[::1]:4000/v1",
            "http://192.168.1.5:8080/v1",
            "http://10.0.0.2:8000/v1",
            "http://172.16.5.1:8000/v1",
            "http://mybox.local:8000/v1",
            "http://host.docker.internal:8000/v1",
        ):
            assert bc.is_local_url(url) is True, url
        for url in (
            "https://api.openai.com/v1",
            "https://api.stepfun.com/v1",
            "http://8.8.8.8:8000/v1",
            "",
            "not a url",
        ):
            assert bc.is_local_url(url) is False, url

    def test_load_excluded_providers_and_match(self, tmp_path):
        cfg = tmp_path / "providers.json"
        cfg.write_text('{"exclude": ["LiteLLM", "127.0.0.1:4000"]}')
        patterns = bc.load_excluded_providers(cfg)
        assert patterns == ["litellm", "127.0.0.1:4000"]
        assert bc.is_excluded_provider({"name": "litellm (local)", "url": "http://x/v1"}, patterns) is True
        assert bc.is_excluded_provider({"name": "proxy", "url": "http://127.0.0.1:4000/v1"}, patterns) is True
        assert bc.is_excluded_provider({"name": "omlx", "url": "http://localhost:8000/v1"}, patterns) is False

    def test_load_excluded_providers_missing_file(self, tmp_path):
        assert bc.load_excluded_providers(tmp_path / "missing.json") == []

    def test_ask_scan_permission_yes(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "y")
        assert bc.ask_scan_permission() is True

    def test_ask_scan_permission_default_no(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert bc.ask_scan_permission() is False

    def test_ask_scan_permission_eof(self, monkeypatch):
        def raise_eof(_):
            raise EOFError

        monkeypatch.setattr("builtins.input", raise_eof)
        assert bc.ask_scan_permission() is False

    def test_scan_home_dirs_depth_and_documents_hints(self, tmp_path, monkeypatch):
        config_dir = tmp_path / ".config"
        (config_dir / "app").mkdir(parents=True)
        (config_dir / "app" / "prov.json").write_text(
            json.dumps({"name": "cfg", "url": "http://localhost:8081/v1/chat/completions", "model": "m"})
        )
        deep = config_dir / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "deep.json").write_text(
            json.dumps({"name": "deep", "url": "http://localhost:8082/v1/chat/completions", "model": "m"})
        )

        documents_dir = tmp_path / "Documents"
        (documents_dir / "random-dir").mkdir(parents=True)
        (documents_dir / "random-dir" / "not.json").write_text(
            json.dumps({"name": "ignored", "url": "http://localhost:8083/v1/chat/completions", "model": "m"})
        )
        (documents_dir / "my-providers").mkdir(parents=True)
        (documents_dir / "my-providers" / "p.json").write_text(
            json.dumps({"name": "docsprovider", "url": "http://localhost:8084/v1/chat/completions", "model": "m"})
        )

        monkeypatch.setattr(bc, "CONFIG_DIR", config_dir)
        monkeypatch.setattr(bc, "DOCUMENTS_DIR", documents_dir)
        monkeypatch.setattr(bc, "LLM_PLATFORM_DIR", tmp_path / "missing_llm_platform")

        providers = bc.scan_home_dirs()
        names = {p["name"] for p in providers}
        assert names == {"cfg", "docsprovider"}

    def test_parse_provider_file_json(self, tmp_path):
        """Test parsing a JSON provider config file."""
        config = {
            "name": "test-provider",
            "url": "http://localhost:8000/v1/chat/completions",
            "model": "test-model",
        }
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(config))

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 1
        assert results[0]["name"] == "test-provider"
        assert results[0]["url"] == "http://localhost:8000/v1/chat/completions"
        assert results[0]["models"] == ["test-model"]

    def test_parse_provider_file_ignores_non_v1(self, tmp_path):
        """Test that non-v1 URLs are ignored."""
        config = {"name": "test", "url": "http://localhost:8000/other/endpoint"}
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(config))

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 0

    def test_parse_provider_file_list_format(self, tmp_path):
        """Test parsing a list-format provider config."""
        config = [
            {"name": "provider-a", "url": "http://localhost:8080/v1/chat/completions", "model": "model-a"},
            {"name": "provider-b", "url": "http://localhost:8000/v1/chat/completions", "model": "model-b"},
        ]
        config_file = tmp_path / "providers.json"
        config_file.write_text(json.dumps(config))

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 2
        assert results[0]["name"] == "provider-a"
        assert results[1]["name"] == "provider-b"

    def test_parse_provider_file_invalid_json(self, tmp_path):
        """Test parsing an invalid JSON file."""
        config_file = tmp_path / "bad.json"
        config_file.write_text("not valid json {{{")

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 0

    def test_parse_provider_file_non_dict(self, tmp_path):
        """Test parsing a non-dict/non-list JSON file."""
        config_file = tmp_path / "array.json"
        config_file.write_text('["just", "an", "array"]')

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 0

    def test_parse_provider_file_opencode_jsonc(self, tmp_path):
        """Test parsing an opencode.jsonc-style provider config with comments."""
        content = """{
  // local providers
  "providers": {
    "mlx": {
      "name": "MLX Local",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1"
      },
      "models": {
        "devstral-small-2-24b-instruct-4bit": {
          "name": "Devstral Small 2 24B Instruct 4-bit"
        }
      }
    }
  }
}
"""
        config_file = tmp_path / "opencode.jsonc"
        config_file.write_text(content)

        seen = set()
        results = bc.parse_provider_file(config_file, seen)

        assert len(results) == 1
        assert results[0]["name"] == "mlx"
        assert results[0]["url"] == "http://127.0.0.1:8080/v1/chat/completions"
        assert results[0]["models"] == ["devstral-small-2-24b-instruct-4bit"]

    def test_parse_provider_file_dedupes_urls(self, tmp_path):
        """Same URL in two files is only reported once."""
        config = {"name": "dup", "url": "http://localhost:8080/v1/chat/completions", "model": "m"}
        config_file = tmp_path / "dup.json"
        config_file.write_text(json.dumps(config))

        seen = set()
        first = bc.parse_provider_file(config_file, seen)
        second = bc.parse_provider_file(config_file, seen)

        assert len(first) == 1
        assert len(second) == 0

    def test_parse_provider_file_singular_provider_and_all_models(self, tmp_path, monkeypatch):
        """opencode.json style: singular 'provider', {env:VAR} apiKey, all models discovered."""
        monkeypatch.setenv("TEST_LITELLM_KEY", "sk-test-123")
        monkeypatch.setattr(bc, "load_env_files", lambda paths=None: {})
        config = {
            "model": "litellm/Qwen3.8-27B-Turbo-1M",
            "provider": {
                "litellm": {
                    "name": "LiteLLM",
                    "options": {
                        "apiKey": "{env:TEST_LITELLM_KEY}",
                        "baseURL": "http://127.0.0.1:4000/v1",
                    },
                    "models": {
                        "model-a": {"name": "model-a"},
                        "model-b": {"name": "model-b"},
                        "model-c": {"name": "model-c"},
                    },
                }
            },
        }
        config_file = tmp_path / "opencode.json"
        config_file.write_text(json.dumps(config))

        results = bc.parse_provider_file(config_file, set())

        assert len(results) == 1
        assert results[0]["name"] == "litellm"
        assert results[0]["url"] == "http://127.0.0.1:4000/v1/chat/completions"
        assert results[0]["models"] == ["model-a", "model-b", "model-c"]
        assert results[0]["api_key"] == "sk-test-123"

    def test_resolve_env_refs_from_env_file(self, tmp_path, monkeypatch):
        """${VAR} resolves from .env files when not in os.environ."""
        monkeypatch.delenv("BENCH_TEST_KEY", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("BENCH_TEST_KEY=sk-from-file\n")
        monkeypatch.setattr(bc, "load_env_files", lambda paths=None: bc._load_env_file(env_file))

        assert bc.resolve_env_refs("${BENCH_TEST_KEY}") == "sk-from-file"
        assert bc.resolve_env_refs("{env:BENCH_TEST_KEY}") == "sk-from-file"

    def test_resolve_env_refs_literal_and_missing(self, monkeypatch, capsys):
        monkeypatch.setattr(bc, "load_env_files", lambda paths=None: {})
        monkeypatch.delenv("MISSING_TEST_KEY", raising=False)

        assert bc.resolve_env_refs("sk-literal") == "sk-literal"
        assert bc.resolve_env_refs(None) is None
        assert bc.resolve_env_refs("${MISSING_TEST_KEY}") == ""
        assert "MISSING_TEST_KEY" in capsys.readouterr().err

    def test_probe_endpoint_returns_all_models(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"data": [{"id": f"m{i}"} for i in range(6)]}

        with patch("bench_compare.requests.get", return_value=mock_resp):
            result = bc.probe_endpoint("localhost", 8080)

        assert result["models"] == [f"m{i}" for i in range(6)]

    def test_expand_targets_one_per_model(self):
        providers = [
            {
                "name": "litellm",
                "url": "http://127.0.0.1:4000/v1/chat/completions",
                "models": ["model-a", "model-b"],
                "api_key": "sk-test",
                "discovered": False,
            }
        ]

        targets = bc.expand_targets(providers)

        assert len(targets) == 2
        assert [t["model"] for t in targets] == ["model-a", "model-b"]
        assert all(t["api_key"] == "sk-test" for t in targets)
        assert all(t["models"] == [t["model"]] for t in targets)

    def test_select_by_names_provider_model_and_pair(self):
        candidates = [
            {"name": "litellm", "model": "model-a", "models": ["model-a"]},
            {"name": "litellm", "model": "model-b", "models": ["model-b"]},
            {"name": "mlx", "model": "other", "models": ["other"]},
        ]

        assert len(bc.select_by_names(candidates, {"litellm"})) == 2
        assert [c["model"] for c in bc.select_by_names(candidates, {"model-b"})] == ["model-b"]
        assert [c["model"] for c in bc.select_by_names(candidates, {"mlx:other"})] == ["other"]


# ---------------------------------------------------------------------------
# Benchmark execution tests
# ---------------------------------------------------------------------------


class TestBenchmarkExecution:
    """Tests for benchmark execution functions."""

    @patch("bench_compare.common")
    def test_run_bench_stream_success(self, mock_common):
        """Test successful stream benchmark run."""
        mock_common.WARMUP_REQUESTS = 3
        mock_common.WARMUP_TOKENS = 8
        mock_common.TTFT_MEASURE_REQUESTS = 3
        mock_common.TTFT_MEASURE_TOKENS = 32
        mock_common.MAX_TOKENS = 400
        mock_common.stream_once.return_value = (0.5, 1000, 400, 12.0, 0.5, 11.5)

        provider = {"url": "http://localhost:8080/v1/chat/completions", "models": ["test-model"]}

        results = bc.run_bench_stream(provider)

        assert results["warm_ttft_s"] > 0
        assert results["avg_gen_tps"] > 0

    def test_run_bench_stream_failure(self):
        """Test stream benchmark with failures returns zeros."""
        with patch("bench_compare.common") as mock_common:
            mock_common.stream_once.side_effect = RuntimeError("Failed")
            mock_common.WARMUP_REQUESTS = 3
            mock_common.WARMUP_TOKENS = 8
            mock_common.TTFT_MEASURE_REQUESTS = 3
            mock_common.TTFT_MEASURE_TOKENS = 32
            mock_common.MAX_TOKENS = 400

            provider = {"url": "http://localhost:8080/v1/chat/completions", "models": ["test-model"]}

            results = bc.run_bench_stream(provider)

            assert results["warm_ttft_s"] == 0.0
            assert results["avg_gen_tps"] == 0.0

    @patch("bench_compare.common")
    def test_run_bench_pptg_success(self, mock_common):
        """Test successful prefill benchmark run."""
        mock_common.MAX_TOKENS = 400
        mock_common.stream_once.return_value = (1.0, 16000, 400, 15.0, 1.0, 14.0)

        provider = {"url": "http://localhost:8080/v1/chat/completions", "models": ["test-model"]}

        results = bc.run_bench_pptg(provider, 16000)

        assert results["pp_tokps"] == 16000.0

    def test_run_bench_pptg_failure(self):
        """Test prefill benchmark with failure returns zero."""
        with patch("bench_compare.common") as mock_common:
            mock_common.stream_once.side_effect = RuntimeError("Failed")
            mock_common.MAX_TOKENS = 400

            provider = {"url": "http://localhost:8080/v1/chat/completions", "models": ["test-model"]}

            results = bc.run_bench_pptg(provider, 16000)

            assert results["pp_tokps"] == 0.0

    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.common")
    def test_run_all_tests_returns_metrics(self, mock_common, _mock_reachable, _mock_available):
        """run_all_tests computes TTFT, tps and both prefill metrics."""
        mock_common.WARMUP_REQUESTS = 3
        mock_common.WARMUP_TOKENS = 8
        mock_common.TTFT_MEASURE_REQUESTS = 3
        mock_common.TTFT_MEASURE_TOKENS = 32
        mock_common.MAX_TOKENS = 400
        mock_common.stream_once.return_value = (1.0, 16000, 400, 15.0, 1.0, 14.0)

        provider = {"name": "mlx", "url": "http://localhost:8080/v1/chat/completions", "models": ["m"]}

        result = bc.run_all_tests(provider)

        assert result["provider"] == "mlx"
        assert result["model"] == "m"
        assert "warm_ttft_s" in result
        assert "avg_gen_tps" in result
        assert "pp_tokps_16k" in result
        assert "pp_tokps_32k" in result

    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.run_bench_pptg", return_value={"pp_tokps": 500.0})
    @patch("bench_compare.run_bench_stream", return_value={"warm_ttft_s": 0.1, "avg_gen_tps": 50.0})
    def test_run_all_tests_quick_mode(self, mock_stream, mock_pptg, _mock_reachable, _mock_available):
        """include_pp32=False skips the 32k prefill test and decode_tokens is forwarded."""
        provider = {"name": "mlx", "url": "http://localhost:8080/v1/chat/completions", "models": ["m"]}

        result = bc.run_all_tests(provider, decode_tokens=200, include_pp32=False)

        assert result["pp_tokps_16k"] == 500.0
        assert result["pp_tokps_32k"] is None
        mock_stream.assert_called_once_with(provider, 200)
        assert mock_pptg.call_count == 1
        assert mock_pptg.call_args[0][1] == 16000

    @patch("bench_compare.common")
    def test_run_bench_stream_uses_decode_tokens(self, mock_common):
        mock_common.WARMUP_REQUESTS = 1
        mock_common.WARMUP_TOKENS = 8
        mock_common.TTFT_MEASURE_REQUESTS = 1
        mock_common.TTFT_MEASURE_TOKENS = 32
        mock_common.MAX_TOKENS = 400
        mock_common.stream_once.return_value = (0.1, 1000, 200, 5.0, 0.1, 4.9)

        provider = {"url": "http://localhost:8080/v1/chat/completions", "models": ["m"]}
        bc.run_bench_stream(provider, decode_tokens=200)

        # decode request is the last call and uses the requested token count
        assert mock_common.stream_once.call_args_list[-1][0][0] == 200

    def test_format_table_blank_when_pp32_skipped(self):
        results = [
            {
                "provider": "mlx",
                "model": "m",
                "warm_ttft_s": 0.1,
                "avg_gen_tps": 50.0,
                "pp_tokps_16k": 500.0,
                "pp_tokps_32k": None,
            }
        ]
        table = bc.format_table(results)
        assert "mlx" in table
        assert "-" in table

    @patch("bench_compare.common")
    def test_check_reachable_success(self, mock_common):
        mock_common.build_headers.return_value = {"Authorization": "Bearer sk-test"}
        resp = MagicMock(status_code=200)
        with patch("bench_compare.requests.get", return_value=resp) as mock_get:
            ok, reason = bc.check_reachable({"url": "http://localhost:4000/v1/chat/completions", "api_key": "sk-test"})
        assert ok is True
        assert "200" in reason
        assert mock_get.call_args[0][0] == "http://localhost:4000/v1/models"

    @patch("bench_compare.common")
    def test_check_reachable_auth_failure(self, mock_common):
        mock_common.build_headers.return_value = {}
        resp = MagicMock(status_code=401)
        with patch("bench_compare.requests.get", return_value=resp):
            ok, reason = bc.check_reachable({"url": "http://localhost:4000/v1/chat/completions"})
        assert ok is False
        assert "authentication failed" in reason

    @patch("bench_compare.common")
    def test_check_reachable_unreachable(self, mock_common):
        import requests as req

        mock_common.build_headers.return_value = {}
        with patch("bench_compare.requests.get", side_effect=req.ConnectionError("refused")):
            ok, reason = bc.check_reachable({"url": "http://localhost:4000/v1/chat/completions"})
        assert ok is False
        assert "unreachable" in reason

    @patch("bench_compare.check_reachable", return_value=(False, "unreachable: refused"))
    def test_run_all_tests_unreachable_raises(self, _mock_reachable):
        import pytest

        provider = {"name": "litellm", "url": "http://127.0.0.1:4000/v1/chat/completions", "models": ["m"]}
        with pytest.raises(RuntimeError, match="unreachable"):
            bc.run_all_tests(provider)

    @patch("bench_compare.check_model_available", return_value=(False, "HTTP 400: Failed to load model"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    def test_run_all_tests_model_unavailable_raises(self, _mock_reachable, _mock_available):
        import pytest

        provider = {
            "name": "bionic",
            "model": "nemotron-labs-dory2.0-4b-mlx-3loops",
            "url": "http://127.0.0.1:1234/v1/chat/completions",
            "models": ["nemotron-labs-dory2.0-4b-mlx-3loops"],
        }
        with pytest.raises(RuntimeError, match="Failed to load model"):
            bc.run_all_tests(provider)

    @patch("bench_compare.common")
    def test_check_model_available_success(self, mock_common):
        mock_common.build_headers.return_value = {}
        resp = MagicMock()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=None)
        resp.status_code = 200
        resp.iter_lines.return_value = iter([b'data: {"choices": []}'])
        with patch("bench_compare.requests.post", return_value=resp) as mock_post:
            ok, reason = bc.check_model_available({"url": "http://localhost:1234/v1/chat/completions", "model": "m"})
        assert ok is True
        assert reason == "HTTP 200"
        assert mock_post.call_args[1]["json"]["model"] == "m"

    @patch("bench_compare.common")
    def test_check_model_available_http_error(self, mock_common):
        mock_common.build_headers.return_value = {}
        resp = MagicMock()
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=None)
        resp.status_code = 400
        resp.text = '{"error": {"message": "Failed to load model"}}'
        with patch("bench_compare.requests.post", return_value=resp):
            ok, reason = bc.check_model_available({"url": "http://localhost:1234/v1/chat/completions", "model": "m"})
        assert ok is False
        assert "HTTP 400" in reason
        assert "Failed to load model" in reason

    @patch("bench_compare.common")
    def test_check_model_available_connection_error(self, mock_common):
        import requests as req

        mock_common.build_headers.return_value = {}
        with patch("bench_compare.requests.post", side_effect=req.ConnectionError("refused")):
            ok, reason = bc.check_model_available({"url": "http://localhost:1234/v1/chat/completions", "model": "m"})
        assert ok is False
        assert "unreachable" in reason

    @patch("bench_compare.requests.post")
    def test_unload_model_omlx(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200, text='{"status":"ok"}')
        provider = {
            "name": "omlx",
            "url": "http://127.0.0.1:8000/v1/chat/completions",
            "api_key": "sk-test",
        }

        ok, message = bc.unload_model(provider, "Muse-Glimmer-1.5-30B-oQ4e")

        assert ok is True
        assert "unloaded" in message
        args, kwargs = mock_post.call_args
        assert args[0] == "http://127.0.0.1:8000/admin/api/models/Muse-Glimmer-1.5-30B-oQ4e/unload"
        assert kwargs["headers"]["Authorization"] == "Bearer sk-test"

    @patch("bench_compare.requests.post")
    def test_unload_model_omlx_http_error(self, mock_post):
        mock_post.return_value = MagicMock(status_code=500, text="boom")
        provider = {"name": "omlx", "url": "http://127.0.0.1:8000/v1/chat/completions"}
        ok, message = bc.unload_model(provider, "m")
        assert ok is False
        assert "HTTP 500" in message

    @patch("bench_compare.subprocess.run")
    @patch("bench_compare._find_bionic_lms", return_value="/fake/lms")
    def test_unload_model_bionic(self, _mock_lms, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        provider = {"name": "bionic", "url": "http://localhost:1234/v1/chat/completions"}
        ok, message = bc.unload_model(provider, "my-model")
        assert ok is True
        assert "unloaded" in message
        mock_run.assert_called_once_with(
            ["/fake/lms", "unload", "my-model"], capture_output=True, text=True, timeout=60
        )

    @patch("bench_compare.subprocess.run")
    @patch("bench_compare._find_bionic_lms", return_value="/fake/lms")
    def test_unload_model_bionic_error(self, _mock_lms, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="model not loaded")
        provider = {"name": "bionic", "url": "http://localhost:1234/v1/chat/completions"}
        ok, message = bc.unload_model(provider, "my-model")
        assert ok is False
        assert "exit 1" in message

    def test_unload_model_unsupported(self):
        provider = {"name": "mlx-lm", "url": "http://localhost:8001/v1/chat/completions"}
        ok, message = bc.unload_model(provider, "m")
        assert ok is True
        assert "no unload API" in message

    @patch("bench_compare.unload_model", return_value=(True, "ok"))
    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.run_bench_pptg", return_value={"pp_tokps": 500.0})
    @patch("bench_compare.run_bench_stream", return_value={"warm_ttft_s": 0.1, "avg_gen_tps": 50.0})
    def test_run_all_tests_unloads_after_success(
        self, _mock_stream, _mock_pptg, _mock_reachable, _mock_avail, mock_unload
    ):
        provider = {"name": "omlx", "url": "http://localhost:8000/v1/chat/completions", "model": "m"}
        bc.run_all_tests(provider)
        mock_unload.assert_called_once_with(provider, "m")

    @patch("bench_compare.unload_model", return_value=(True, "ok"))
    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.run_bench_stream", side_effect=RuntimeError("boom"))
    def test_run_all_tests_unloads_after_error(self, _mock_stream, _mock_reachable, _mock_avail, mock_unload):
        import pytest

        provider = {"name": "omlx", "url": "http://localhost:8000/v1/chat/completions", "model": "m"}
        with pytest.raises(RuntimeError, match="boom"):
            bc.run_all_tests(provider)
        mock_unload.assert_called_once_with(provider, "m")

    @patch("bench_compare.unload_model", return_value=(True, "ok"))
    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.run_bench_pptg", return_value={"pp_tokps": 500.0})
    @patch("bench_compare.run_bench_stream", return_value={"warm_ttft_s": 0.1, "avg_gen_tps": 50.0})
    def test_run_all_tests_keep_loaded(self, _mock_stream, _mock_pptg, _mock_reachable, _mock_avail, mock_unload):
        provider = {"name": "omlx", "url": "http://localhost:8000/v1/chat/completions", "model": "m"}
        bc.run_all_tests(provider, unload=False)
        mock_unload.assert_not_called()

    @patch("bench_compare.unload_model", return_value=(True, "ok"))
    @patch("bench_compare.check_model_available", return_value=(True, "HTTP 200"))
    @patch("bench_compare.check_reachable", return_value=(True, "HTTP 200"))
    @patch("bench_compare.run_bench_pptg", return_value={"pp_tokps": 0.0})
    @patch("bench_compare.run_bench_stream", return_value={"warm_ttft_s": 0.0, "avg_gen_tps": 0.0})
    def test_run_all_tests_all_zero_raises_and_unloads(
        self, _mock_stream, _mock_pptg, _mock_reachable, _mock_avail, mock_unload
    ):
        import pytest

        provider = {"name": "bionic", "url": "http://localhost:1234/v1/chat/completions", "model": "m"}
        with pytest.raises(RuntimeError, match="no successful responses"):
            bc.run_all_tests(provider)
        mock_unload.assert_called_once_with(provider, "m")

    def test_build_prompt_defeats_cache(self):
        """Test that build_prompt starts with a random seed to defeat prefix caching."""
        prompt1 = bc.build_prompt(16000)
        prompt2 = bc.build_prompt(16000)

        assert prompt1 != prompt2
        assert prompt1.startswith("-seed-")
        assert prompt2.startswith("-seed-")


# ---------------------------------------------------------------------------
# Output formatting tests
# ---------------------------------------------------------------------------


class TestOutputFormatting:
    """Tests for output formatting functions."""

    def test_format_table_empty(self):
        """Test formatting empty results."""
        result = bc.format_table([])
        assert "No results" in result

    def test_format_table_with_results(self):
        """Test formatting results with data."""
        results = [
            {
                "provider": "mlx",
                "warm_ttft_s": 12.5,
                "avg_gen_tps": 32.4,
                "pp_tokps_16k": 480000,
                "pp_tokps_32k": 240000,
            },
            {
                "provider": "vllm",
                "warm_ttft_s": 8.2,
                "avg_gen_tps": 64.2,
                "pp_tokps_16k": 310000,
                "pp_tokps_32k": 180000,
            },
        ]

        table = bc.format_table(results)

        assert "Provider" in table
        assert "TTFT(s)" in table
        assert "Decode TPS" in table
        assert "PP@16k" in table
        assert "PP@32k" in table
        assert "mlx" in table
        assert "vllm" in table

    def test_format_table_partial_results(self):
        """Test formatting results with missing data."""
        results = [{"provider": "mlx", "warm_ttft_s": 0}]
        table = bc.format_table(results)

        assert "mlx" in table
        assert "-" in table  # Missing values show as dash

    def test_format_table_no_cost_columns(self):
        """Cost columns were explicitly removed per user request."""
        results = [{"provider": "mlx", "warm_ttft_s": 1.0, "avg_gen_tps": 2.0}]
        table = bc.format_table(results)
        assert "Cost" not in table
        assert "$" not in table

    def test_write_csv_row(self, tmp_path):
        """Test writing a CSV row."""
        csv_file = tmp_path / "benchmarks.csv"
        results = [
            {
                "provider": "mlx",
                "model": "test-model",
                "warm_ttft_s": 12.5,
                "avg_gen_tps": 32.4,
                "pp_tokps_16k": 480000,
                "pp_tokps_32k": 240000,
                "duration": 120.0,
            }
        ]

        bc.write_csv_rows(results, str(csv_file))

        assert csv_file.exists()
        with open(csv_file, newline="") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 1
        assert rows[0]["provider"] == "mlx"
        assert rows[0]["model"] == "test-model"
        assert rows[0]["schema_version"] == "1"
        assert rows[0]["run_id"] == "1"
        assert rows[0]["bench_id"] == "bench-001"

    def test_write_csv_multiple_rows(self, tmp_path):
        """Multiple providers in one run share run_id and get sequential bench_ids."""
        csv_file = tmp_path / "benchmarks.csv"
        results = [
            {
                "provider": "mlx",
                "model": "m1",
                "warm_ttft_s": 1,
                "avg_gen_tps": 2,
                "pp_tokps_16k": 3,
                "pp_tokps_32k": 4,
                "duration": 10,
            },
            {
                "provider": "vllm",
                "model": "m2",
                "warm_ttft_s": 5,
                "avg_gen_tps": 6,
                "pp_tokps_16k": 7,
                "pp_tokps_32k": 8,
                "duration": 10,
            },
        ]

        bc.write_csv_rows(results, str(csv_file))

        with open(csv_file, newline="") as f:
            rows = list(csv.DictReader(f))

        assert [r["provider"] for r in rows] == ["mlx", "vllm"]
        assert rows[0]["run_id"] == "1"
        assert rows[1]["run_id"] == "1"
        assert rows[0]["bench_id"] == "bench-001"
        assert rows[1]["bench_id"] == "bench-002"

    def test_write_csv_appends_and_preserves_existing_columns(self, tmp_path):
        """Existing CSV columns are preserved and new rows append with next run_id."""
        csv_file = tmp_path / "benchmarks.csv"
        csv_file.write_text("run_id,device,orphan_column\nbench-005,dev,x\n")

        results = [
            {
                "provider": "mlx",
                "model": "m1",
                "warm_ttft_s": 1,
                "avg_gen_tps": 2,
                "pp_tokps_16k": 3,
                "pp_tokps_32k": 4,
                "duration": 10,
            }
        ]

        bc.write_csv_rows(results, str(csv_file))

        with open(csv_file, newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

        assert "orphan_column" in fieldnames
        assert len(rows) == 2
        assert rows[0]["run_id"] == "bench-005"
        assert rows[1]["run_id"] == "1"
        assert rows[1]["bench_id"] == "bench-006"
        assert rows[1]["provider"] == "mlx"

    def test_write_csv_upsert(self, tmp_path):
        """Two separate runs append with distinct run_ids."""
        csv_file = tmp_path / "benchmarks.csv"

        results1 = [
            {
                "provider": "mlx",
                "model": "test-model",
                "warm_ttft_s": 12.5,
                "avg_gen_tps": 32.4,
                "pp_tokps_16k": 480000,
                "pp_tokps_32k": 240000,
                "duration": 120.0,
            }
        ]
        bc.write_csv_rows(results1, str(csv_file))

        results2 = [
            {
                "provider": "vllm",
                "model": "other-model",
                "warm_ttft_s": 8.2,
                "avg_gen_tps": 64.2,
                "pp_tokps_16k": 310000,
                "pp_tokps_32k": 180000,
                "duration": 90.0,
            }
        ]
        bc.write_csv_rows(results2, str(csv_file))

        with open(csv_file, newline="") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 2
        assert rows[0]["provider"] == "mlx"
        assert rows[1]["provider"] == "vllm"
        assert rows[0]["run_id"] == "1"
        assert rows[1]["run_id"] == "2"
        assert rows[0]["bench_id"] == "bench-001"
        assert rows[1]["bench_id"] == "bench-002"

    def test_write_csv_continues_existing_run_and_bench_ids(self, tmp_path):
        """Existing integer run_id and bench_id are continued."""
        csv_file = tmp_path / "model-provider-benchmarks.csv"
        csv_file.write_text("run_id,bench_id,device,provider,model\n4,bench-007,dev,mlx,m0\n4,bench-008,dev,vllm,m0b\n")

        results = [
            {
                "provider": "mlx",
                "model": "m1",
                "warm_ttft_s": 1,
                "avg_gen_tps": 2,
                "pp_tokps_16k": 3,
                "pp_tokps_32k": 4,
                "duration": 10,
            },
            {
                "provider": "llama.cpp",
                "model": "m2",
                "warm_ttft_s": 5,
                "avg_gen_tps": 6,
                "pp_tokps_16k": 7,
                "pp_tokps_32k": 8,
                "duration": 10,
            },
        ]

        bc.write_csv_rows(results, str(csv_file))

        with open(csv_file, newline="") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 4
        assert [r["run_id"] for r in rows] == ["4", "4", "5", "5"]
        assert [r["bench_id"] for r in rows] == ["bench-007", "bench-008", "bench-009", "bench-010"]

    def test_detect_device(self):
        """Test device detection."""
        device = bc._detect_device()
        assert isinstance(device, str)
        assert len(device) > 0


# ---------------------------------------------------------------------------
# Argument parsing tests
# ---------------------------------------------------------------------------


class TestArgParsing:
    """Tests for argument parsing."""

    def test_default_args(self):
        args = bc.parse_args([])
        assert args.providers is None
        assert args.models is None
        assert args.all is False
        assert args.out == bc.DEFAULT_CSV_PATH
        assert args.out.endswith("model-provider-benchmarks.csv")
        assert args.timeout == bc.common.DEFAULT_TIMEOUT
        assert args.auto_select == bc.DEFAULT_AUTO_SELECT_SECONDS == 0.0
        assert args.no_scan is False
        assert args.yes is False
        assert args.no_csv is False
        assert args.no_progress is False

    def test_custom_args(self):
        args = bc.parse_args(
            [
                "--providers",
                "mlx,vllm",
                "--out",
                "/tmp/out.csv",
                "--timeout",
                "30",
                "--auto-select",
                "0",
                "--no-scan",
                "--yes",
                "--no-csv",
                "--no-progress",
            ]
        )
        assert args.providers == "mlx,vllm"
        assert args.out == "/tmp/out.csv"
        assert args.timeout == 30.0
        assert args.auto_select == 0.0
        assert args.no_scan is True
        assert args.yes is True
        assert args.no_csv is True
        assert args.no_progress is True

    def test_all_flag(self):
        args = bc.parse_args(["--all"])
        assert args.all is True

    def test_models_arg(self):
        args = bc.parse_args(["--models", "Dory2.0-4B"])
        assert args.models == "Dory2.0-4B"

    def test_quick_and_tuning_args(self):
        args = bc.parse_args([])
        assert args.quick is False
        assert args.decode_tokens == bc.common.MAX_TOKENS
        assert args.skip_pp32 is False
        assert args.sequential is False

        args = bc.parse_args(["--quick"])
        assert args.quick is True

        args = bc.parse_args([])
        assert args.keep_loaded is False

        args = bc.parse_args(["--decode-tokens", "200", "--skip-pp32", "--sequential", "--keep-loaded"])
        assert args.decode_tokens == 200
        assert args.skip_pp32 is True
        assert args.sequential is True
        assert args.keep_loaded is True


# ---------------------------------------------------------------------------
# Parallel execution tests
# ---------------------------------------------------------------------------


class TestParallelExecution:
    """Tests for run_all_parallel."""

    def test_results_keep_selection_order(self):
        selected = [
            {"name": "a", "url": "http://localhost:8080/v1/chat/completions", "models": ["ma"]},
            {"name": "b", "url": "http://localhost:8000/v1/chat/completions", "models": ["mb"]},
        ]

        def fake_run(p, decode_tokens=None, include_pp32=True, unload=True):
            return {"provider": p["name"], "model": p["models"][0]}

        with patch("bench_compare.run_all_tests", side_effect=fake_run):
            results, _duration = bc.run_all_parallel(selected, no_progress=True)

        assert [r["provider"] for r in results] == ["a", "b"]
        assert all("duration" in r for r in results)

    def test_failed_provider_is_skipped(self):
        selected = [
            {"name": "a", "url": "http://localhost:8080/v1/chat/completions", "models": ["ma"]},
            {"name": "b", "url": "http://localhost:8000/v1/chat/completions", "models": ["mb"]},
        ]

        def fake_run(p, decode_tokens=None, include_pp32=True, unload=True):
            if p["name"] == "b":
                raise RuntimeError("boom")
            return {"provider": p["name"], "model": p["models"][0]}

        with patch("bench_compare.run_all_tests", side_effect=fake_run):
            results, _duration = bc.run_all_parallel(selected, no_progress=True)

        assert [r["provider"] for r in results] == ["a"]


# ---------------------------------------------------------------------------
# Fallback selection tests
# ---------------------------------------------------------------------------


class TestTuiKeys:
    """Tests for TUI key decoding and selection state."""

    def test_apply_key_space_toggles_cursor_row(self):
        selected = {0, 1}
        action, cursor, selected = bc._apply_key("space", 0, selected, 2)
        assert action == "continue"
        assert cursor == 0
        assert selected == {1}

        action, cursor, selected = bc._apply_key("space", 1, selected, 2)
        assert selected == set()

        action, cursor, selected = bc._apply_key("space", 1, selected, 2)
        assert selected == {1}

    def test_apply_key_navigation_bounds(self):
        selected = {0}
        _, cursor, _ = bc._apply_key("up", 0, selected, 3)
        assert cursor == 0
        _, cursor, _ = bc._apply_key("down", 0, selected, 3)
        assert cursor == 1
        _, cursor, _ = bc._apply_key("up", 1, selected, 3)
        assert cursor == 0
        _, cursor, _ = bc._apply_key("down", 2, selected, 3)
        assert cursor == 2

    def test_apply_key_all_and_none(self):
        selected = {0, 1, 2}
        _, _, selected = bc._apply_key("all", 0, selected, 3)
        assert selected == set()
        _, _, selected = bc._apply_key("all", 0, selected, 3)
        assert selected == {0, 1, 2}
        _, _, selected = bc._apply_key("none", 0, selected, 3)
        assert selected == set()

    def test_apply_key_enter_and_cancel(self):
        action, cursor, selected = bc._apply_key("enter", 1, {0}, 2)
        assert (action, cursor, selected) == ("confirm", 1, {0})
        action, _, _ = bc._apply_key("cancel", 1, {0}, 2)
        assert action == "cancel"

    def test_decode_key_arrows_and_chars(self):
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, b"\x1b[A")
            assert bc._decode_key(read_fd) == "up"
            os.write(write_fd, b"\x1b[B")
            assert bc._decode_key(read_fd) == "down"
            os.write(write_fd, b"j")
            assert bc._decode_key(read_fd) == "down"
            os.write(write_fd, b"k")
            assert bc._decode_key(read_fd) == "up"
            os.write(write_fd, b" ")
            assert bc._decode_key(read_fd) == "space"
            os.write(write_fd, b"a")
            assert bc._decode_key(read_fd) == "all"
            os.write(write_fd, b"n")
            assert bc._decode_key(read_fd) == "none"
            os.write(write_fd, b"q")
            assert bc._decode_key(read_fd) == "cancel"
            os.write(write_fd, b"\r")
            assert bc._decode_key(read_fd) == "enter"
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_decode_key_timeout_returns_none(self):
        read_fd, write_fd = os.pipe()
        try:
            assert bc._decode_key(read_fd, timeout=0.01) is None
        finally:
            os.close(read_fd)
            os.close(write_fd)


class TestFallbackSelection:
    """Tests for fallback provider selection."""

    def test_select_fallback_empty(self):
        """Test fallback selection with no candidates."""
        result = bc.select_providers_fallback([])
        assert result == []

    def test_select_fallback_all(self, monkeypatch):
        """Test fallback selection selecting all."""
        candidates = [
            {"name": "mlx", "url": "http://localhost:8080/v1/chat/completions", "models": ["m1"]},
            {"name": "vllm", "url": "http://localhost:8000/v1/chat/completions", "models": ["m2"]},
        ]
        monkeypatch.setattr("builtins.input", lambda _: "")

        result = bc.select_providers_fallback(candidates)
        assert len(result) == 2

    def test_select_fallback_specific(self, monkeypatch):
        """Test fallback selection with specific indices."""
        candidates = [
            {"name": "mlx", "url": "http://localhost:8080/v1/chat/completions", "models": ["m1"]},
            {"name": "vllm", "url": "http://localhost:8000/v1/chat/completions", "models": ["m2"]},
        ]
        monkeypatch.setattr("builtins.input", lambda _: "0")

        result = bc.select_providers_fallback(candidates)
        assert len(result) == 1
        assert result[0]["name"] == "mlx"
