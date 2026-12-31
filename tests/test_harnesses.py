"""Tests for harnesses.py."""

import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, "scripts")

import harnesses as h


class TestAdapterRegistry:
    def test_get_adapter_known(self):
        for name in ("opencode", "agy", "pi"):
            assert h.get_adapter(name) is not None

    def test_get_adapter_unknown(self):
        assert h.get_adapter("nope") is None

    def test_adapters_cover_registry(self):
        assert set(h.ADAPTERS) == {"opencode", "agy", "pi"}


class TestCommandBuilding:
    def test_opencode_command(self):
        cmd = h.OpenCodeAdapter().build_command("mlx/devstral", "mlx", "fix it", 60, ".")
        assert cmd[1] == "run"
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

    def test_empty_model_omits_model_flag(self):
        for cls in (h.OpenCodeAdapter, h.AgyAdapter, h.PiAdapter):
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

    def test_run_timeout(self):
        import subprocess

        with patch("harnesses.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="x", timeout=1)):
            res = h.AgyAdapter().run("m", "", "prompt", ".", 1)
        assert res.timed_out
        assert not res.ok
