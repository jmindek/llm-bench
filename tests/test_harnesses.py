"""Tests for harnesses.py."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, "scripts")

import harnesses as h


class TestAdapterRegistry:
    def test_get_adapter_known(self):
        for name in ("opencode", "agy", "aider", "llx", "omp", "pi"):
            assert h.get_adapter(name) is not None

    def test_get_adapter_unknown(self):
        assert h.get_adapter("nope") is None

    def test_adapters_cover_registry(self):
        assert set(h.ADAPTERS) == {"opencode", "agy", "aider", "llx", "omp", "pi"}


class TestCommandBuilding:
    def test_opencode_command(self):
        cmd = h.OpenCodeAdapter().build_command("mlx/devstral", "mlx", "fix it", 60, ".")
        assert cmd[1] == "run"
        assert "--standalone" in cmd
        assert "--model" in cmd and "mlx/devstral" in cmd
        assert "--format" in cmd and "json" in cmd
        assert "--auto" in cmd
        assert cmd[-1] == "fix it"

    def test_agy_command(self):
        cmd = h.AgyAdapter().build_command("claude-opus-5-5-high", "", "fix it", 60, ".")
        assert any(a.startswith("--print=") and "fix it" in a for a in cmd)
        assert "--model" in cmd and "claude-opus-5-5-high" in cmd
        assert "--output-format" in cmd and "json" in cmd
        assert "--print-timeout" in cmd and "60s" in cmd
        assert "--dangerously-skip-permissions" in cmd

    def test_pi_command_with_provider(self):
        cmd = h.PiAdapter().build_command("qwen-35b", "litellm", "fix it", 60, ".")
        assert "--print" in cmd
        assert "--mode" in cmd and "json" in cmd
        assert "--provider" in cmd and "litellm" in cmd
        assert "--model" in cmd and "qwen-35b" in cmd

    def test_pi_command_without_provider(self):
        cmd = h.PiAdapter().build_command("qwen-35b", "", "fix it", 60, ".")
        assert "--provider" not in cmd

    def test_omp_command(self):
        cmd = h.OmpAdapter().build_command("swift-qwen4-35b-a3b", "", "fix it", 60, ".")
        assert "--print" in cmd
        assert "--mode" in cmd and "json" in cmd
        assert "--no-session" in cmd
        assert "--auto-approve" in cmd
        assert "--model" in cmd and "swift-qwen4-35b-a3b" in cmd
        assert cmd[-1] == "fix it"

    def test_omp_command_with_provider(self):
        cmd = h.OmpAdapter().build_command("swift-qwen4-35b-a3b", "litellm", "fix it", 60, ".")
        assert "--provider" in cmd and "litellm" in cmd

    def test_aider_command(self, tmp_path):
        (tmp_path / "math_utils.py").write_text("x = 1\n")
        (tmp_path / "test_math.py").write_text("y = 2\n")
        cmd = h.AiderAdapter().build_command("swift-qwen4-35b-a3b", "", "fix it", 60, str(tmp_path))
        assert "--message" in cmd and "fix it" in cmd
        assert "--model" in cmd and "openai/swift-qwen4-35b-a3b" in cmd
        assert "--yes-always" in cmd
        assert "--no-git" in cmd
        assert "--openai-api-base" in cmd
        assert "--file" in cmd
        files = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--file"]
        assert files == ["math_utils.py", "test_math.py"]
        # hidden/git files excluded
        assert all(not f.startswith(".") for f in files)

    def test_aider_command_keeps_openai_prefix(self, tmp_path):
        cmd = h.AiderAdapter().build_command("openai/m1", "", "fix it", 60, str(tmp_path))
        assert "openai/m1" in cmd
        assert "openai/openai/m1" not in cmd

    def test_aider_workdir_files_excludes_hidden(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.py").write_text("y = 2\n")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "HEAD").write_text("ref\n")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "a.cpython-312.pyc").write_text("z\n")
        (tmp_path / ".aider.chat.history.md").write_text("h\n")
        assert h._workdir_files(tmp_path) == ["a.py", "sub/b.py"]

    def test_llx_command(self):
        cmd = h.LlxAdapter().build_command("swift-qwen4-35b-a3b", "", "fix it", 60, ".")
        assert cmd[1] == "exec"
        assert "--json" in cmd
        assert "-y" in cmd
        assert "--timeout" in cmd and "60" in cmd
        assert "--model" in cmd and "swift-qwen4-35b-a3b" in cmd
        assert "--provider" in cmd and "litellm" in cmd
        assert cmd[-1] == "fix it"

    def test_llx_command_explicit_provider(self):
        cmd = h.LlxAdapter().build_command("m", "myhost", "fix it", 60, ".")
        assert "--provider" in cmd and "myhost" in cmd

    def test_llx_extra_env_writes_host_config(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test")
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        adapter = h.LlxAdapter()
        env = adapter.extra_env(tmp_path)
        cfg = Path(env["XDG_CONFIG_HOME"])
        settings = json.loads((cfg / "llx" / "settings.json").read_text())
        host = settings["hosts"][0]
        assert host["name"] == "litellm"
        assert host["url"] == "http://127.0.0.1:4000/v1"
        assert host["key"] == "sk-test"
        import shutil as _sh

        _sh.rmtree(cfg, ignore_errors=True)

    def test_empty_model_omits_model_flag(self):
        for cls in (h.OpenCodeAdapter, h.AgyAdapter, h.AiderAdapter, h.LlxAdapter, h.OmpAdapter, h.PiAdapter):
            cmd = cls().build_command("", "", "fix it", 60, ".")
            assert "--model" not in cmd


class TestTelemetryParsing:
    def test_extract_usage_flat(self):
        out = '{"input_tokens": 10, "output_tokens": 20}'
        u = h._extract_usage(out)
        assert u["input_tokens"] == 10 and u["output_tokens"] == 20

    def test_extract_usage_nested(self):
        out = '{"result": {"usage": {"prompt_tokens": 5, "completion_tokens": 7}}}'
        u = h._extract_usage(out)
        assert u["input_tokens"] == 5 and u["output_tokens"] == 7

    def test_extract_usage_ndjson(self):
        out = '{"input_tokens": 1}\n{"input_tokens": 2}\n'
        u = h._extract_usage(out)
        assert u["input_tokens"] == 3

    def test_extract_usage_none(self):
        assert h._extract_usage("no json here") == {}

    def test_extract_usage_llx_turns(self):
        out = "\n".join(
            [
                '{"type":"run.started","model":"swift-qwen4-35b-a3b","goal":"g"}',
                '{"type":"turn","input_tokens":100,"output_tokens":10,"cached_tokens":50,"cost_usd":0.0,"first_word_ms":100,"ms":200}',
                '{"type":"turn","input_tokens":40,"output_tokens":5,"cached_tokens":30,"cost_usd":0.0,"first_word_ms":50,"ms":100}',
                '{"type":"run.completed","usage":{"agent":{"input_tokens":140,"output_tokens":15,"cached_tokens":80}},"exit_code":0}',
            ]
        )
        u = h._extract_usage(out)
        # input_tokens normalized to non-cached: (100-50) + (40-30)
        assert u["input_tokens"] == 60
        assert u["output_tokens"] == 15
        assert u["cache_read"] == 80

    def test_extract_usage_agy_keys(self):
        out = '{"status":"SUCCESS","usage":{"input_tokens":17608,"output_tokens":4,"thinking_tokens":0,"cache_read_tokens":9672,"total_tokens":17612}}'
        u = h._extract_usage(out)
        # input_tokens normalized to non-cached: 17608 - 9672
        assert u["input_tokens"] == 7936
        assert u["output_tokens"] == 4
        assert u["cache_read"] == 9672

    def test_input_tokens_normalized_non_cached(self):
        # pi/omp/opencode already exclude cache from input -> unchanged
        pi = '{"type":"message_end","message":{"role":"assistant","usage":{"input":18,"output":15,"cacheRead":8384}}}'
        u = h._extract_usage(pi)
        assert u["input_tokens"] == 18
        assert u["cache_read"] == 8384
        # agy/llx include cache in input -> subtracted
        agy = '{"usage":{"input_tokens":17608,"output_tokens":4,"cache_read_tokens":9672}}'
        u = h._extract_usage(agy)
        assert u["input_tokens"] == 7936
        assert u["cache_read"] == 9672

    def test_extract_usage_pi_omp_message_end(self):
        out = "\n".join(
            [
                '{"type":"message_end","message":{"role":"user","usage":null}}',
                '{"type":"message_end","message":{"role":"assistant","usage":{"input":10,"output":5,"cacheRead":100,"reasoning":2}}}',
                '{"type":"message_end","message":{"role":"assistant","usage":{"input":7,"output":3,"cacheRead":50,"reasoningTokens":4}}}',
                '{"type":"turn_end","message":{"role":"assistant","usage":{"input":10,"output":5,"cacheRead":100,"reasoning":2}}}',
            ]
        )
        u = h._extract_usage(out)
        assert u["input_tokens"] == 17
        assert u["output_tokens"] == 8
        assert u["cache_read"] == 150
        assert u["reasoning_tokens"] == 6

    def test_extract_usage_opencode_step_finish(self):
        out = "\n".join(
            [
                '{"type":"step_start"}',
                '{"type":"step_finish","part":{"type":"step-finish","tokens":{"input":51,"output":25,"reasoning":10,"cache":{"read":14784,"write":0}}}}',
                '{"type":"step_finish","part":{"type":"step-finish","tokens":{"input":4,"output":1,"reasoning":0,"cache":{"read":100,"write":0}}}}',
            ]
        )
        u = h._extract_usage(out)
        assert u["input_tokens"] == 55
        assert u["output_tokens"] == 26
        assert u["cache_read"] == 14884
        assert u["reasoning_tokens"] == 10


class TestModelExtraction:
    def test_extract_model_pi_omp(self):
        out = '{"type":"message_end","message":{"role":"assistant","model":"swift-qwen4-35b-a3b"}}'
        assert h._extract_model(out) == "swift-qwen4-35b-a3b"

    def test_extract_model_none_when_absent(self):
        assert h._extract_model('{"type":"step_finish","part":{"tokens":{"input":1}}}') is None
        assert h._extract_model('{"status":"SUCCESS","usage":{"input_tokens":1}}') is None

    def test_extract_model_llx(self):
        out = '{"type":"run.started","model":"swift-qwen4-35b-a3b","goal":"g"}'
        assert h._extract_model(out) == "swift-qwen4-35b-a3b"
        assert h.LlxAdapter().parse_model(out) == "swift-qwen4-35b-a3b"

    def test_extract_model_llx_turn(self):
        out = '{"type":"turn","input_tokens":1,"output_tokens":2,"model":"m9"}'
        assert h._extract_model(out) == "m9"

    def test_pi_omp_parse_model(self):
        out = '{"type":"message_end","message":{"role":"assistant","model":"m1"}}'
        assert h.PiAdapter().parse_model(out) == "m1"
        assert h.OmpAdapter().parse_model(out) == "m1"

    def test_opencode_agy_parse_model_none(self):
        out = '{"type":"step_finish","part":{"tokens":{"input":1}}}'
        assert h.OpenCodeAdapter().parse_model(out) is None
        assert h.AgyAdapter().parse_model(out) is None

    def test_run_with_telemetry_sets_reported_model(self):
        proc = MagicMock(
            returncode=0,
            stdout='{"type":"message_end","message":{"role":"assistant","model":"m1","usage":{"input":1,"output":2}}}',
            stderr="",
        )
        with patch("harnesses.subprocess.run", return_value=proc):
            res = h.PiAdapter().run_with_telemetry("m1", "", "prompt", ".", 30)
        assert res.reported_model == "m1"


class TestAiderOutput:
    def test_parse_model(self):
        out = "Aider v0.86.2\nModel: openai/swift-qwen4-35b-a3b with whole edit format\n"
        assert h.AiderAdapter().parse_model(out) == "swift-qwen4-35b-a3b"

    def test_parse_model_none(self):
        assert h.AiderAdapter().parse_model("no model line") is None

    def test_parse_telemetry(self):
        out = "Model: openai/m with whole edit format\nTokens: 667 sent, 109 received.\nApplied edit\n"
        u = h.AiderAdapter().parse_telemetry(out)
        assert u["input_tokens"] == 667
        assert u["output_tokens"] == 109

    def test_parse_telemetry_cache_hit(self):
        out = "Tokens: 1.2k sent, 300 cache hit, 45 received.\n"
        u = h.AiderAdapter().parse_telemetry(out)
        assert u["input_tokens"] == 1200
        assert u["cache_read"] == 300
        assert u["output_tokens"] == 45

    def test_parse_telemetry_k_format(self):
        out = "Tokens: 12k sent, 2.5k received.\n"
        u = h.AiderAdapter().parse_telemetry(out)
        assert u["input_tokens"] == 12000
        assert u["output_tokens"] == 2500

    def test_parse_count(self):
        assert h._parse_count("738") == 738
        assert h._parse_count("1.2k") == 1200
        assert h._parse_count("12k") == 12000
        assert h._parse_count("1.5m") == 1500000

    def test_parse_telemetry_none(self):
        assert h.AiderAdapter().parse_telemetry("no token line") == {}


class TestCloudOnly:
    def test_load_cloud_only_from_file(self, tmp_path):
        cfg = tmp_path / "harnesses.json"
        cfg.write_text('{"cloud_only": {"agy": {"reason": "cloud only"}}}')
        assert h.load_cloud_only(cfg) == {"agy": "cloud only"}

    def test_load_cloud_only_missing_file(self, tmp_path):
        assert h.load_cloud_only(tmp_path / "missing.json") == {}

    def test_load_cloud_only_invalid_json(self, tmp_path):
        cfg = tmp_path / "bad.json"
        cfg.write_text("not json")
        assert h.load_cloud_only(cfg) == {}

    def test_split_skips_cloud_only(self, tmp_path):
        cfg = tmp_path / "harnesses.json"
        cfg.write_text('{"cloud_only": {"agy": {"reason": "cloud only"}}}')
        runnable, skipped = h.split_cloud_only(["omp", "agy", "pi"], path=cfg)
        assert runnable == ["omp", "pi"]
        assert skipped == [("agy", "cloud only")]

    def test_split_always_skips_cloud_only(self, tmp_path):
        cfg = tmp_path / "harnesses.json"
        cfg.write_text('{"cloud_only": {"agy": {"reason": "cloud only"}}}')
        runnable, skipped = h.split_cloud_only(["omp", "agy"], path=cfg)
        assert runnable == ["omp"]
        assert skipped == [("agy", "cloud only")]

    def test_repo_config_marks_agy(self):
        cloud = h.load_cloud_only()
        assert "agy" in cloud
        assert "opencode" not in cloud and "pi" not in cloud and "omp" not in cloud


class TestModelFormatting:
    def test_opencode_prefixes_bare_model(self):
        with patch("harnesses._opencode_default_provider", return_value="litellm"):
            assert h.OpenCodeAdapter().format_model("swift-qwen4-35b-a3b") == "litellm/swift-qwen4-35b-a3b"

    def test_opencode_keeps_prefixed_model(self):
        with patch("harnesses._opencode_default_provider", return_value="litellm"):
            assert h.OpenCodeAdapter().format_model("litellm/m1") == "litellm/m1"

    def test_opencode_empty_model(self):
        assert h.OpenCodeAdapter().format_model("") == ""

    def test_other_adapters_unchanged(self):
        for cls in (h.PiAdapter, h.OmpAdapter, h.AgyAdapter):
            assert cls().format_model("m1") == "m1"

    def test_opencode_default_provider_reads_config(self, tmp_path, monkeypatch):
        cfg = tmp_path / ".config" / "opencode" / "opencode.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text('{"model": "myprov/default-model"}')
        monkeypatch.setattr(h.Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.chdir(tmp_path)
        assert h._opencode_default_provider() == "myprov"

    def test_opencode_default_provider_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setattr(h.Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.chdir(tmp_path)
        assert h._opencode_default_provider() == "litellm"

    def test_opencode_default_model_reads_config(self, tmp_path, monkeypatch):
        cfg = tmp_path / ".config" / "opencode" / "opencode.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text('{"model": "myprov/default-model"}')
        monkeypatch.setattr(h.Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.chdir(tmp_path)
        assert h._opencode_default_model() == "myprov/default-model"
        assert h.OpenCodeAdapter().default_model() == "myprov/default-model"

    def test_opencode_default_model_fallback_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(h.Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.chdir(tmp_path)
        assert h._opencode_default_model() is None
        assert h.OpenCodeAdapter().default_model() is None

    def test_other_adapters_default_model_none(self):
        for cls in (h.PiAdapter, h.OmpAdapter, h.AgyAdapter, h.AiderAdapter, h.LlxAdapter):
            assert cls().default_model() is None


class TestRun:
    def test_run_success(self):
        proc = MagicMock(returncode=0, stdout='{"input_tokens": 3}', stderr="")
        with patch("harnesses.subprocess.run", return_value=proc):
            res = h.OpenCodeAdapter().run_with_telemetry("m", "p", "prompt", ".", 30)
        assert res.ok
        assert res.telemetry["input_tokens"] == 3

    def test_run_sets_pwd_env(self):
        proc = MagicMock(returncode=0, stdout="", stderr="")
        with patch("harnesses.subprocess.run", return_value=proc) as m:
            h.OpenCodeAdapter().run("m", "p", "prompt", "/tmp/workdir", 30)
        kwargs = m.call_args.kwargs
        assert kwargs["env"]["PWD"] == "/tmp/workdir"
        assert kwargs["env"]["OLDPWD"] == "/tmp/workdir"
        assert kwargs["cwd"] == "/tmp/workdir"

    def test_opencode_isolates_data_home(self):
        proc = MagicMock(returncode=0, stdout="", stderr="")
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["data_home"] = kwargs["env"]["XDG_DATA_HOME"]
            captured["existed"] = Path(captured["data_home"]).is_dir()
            return proc

        with patch("harnesses.subprocess.run", side_effect=fake_run):
            h.OpenCodeAdapter().run("m", "p", "prompt", "/tmp/workdir", 30)
        assert captured["existed"] is True
        assert not Path(captured["data_home"]).exists()

    def test_run_timeout(self):
        import subprocess

        with patch("harnesses.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=1)):
            res = h.AgyAdapter().run("m", "", "prompt", ".", 1)
        assert res.timed_out
        assert not res.ok
