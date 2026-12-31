"""Harness adapters for coding-agent benchmarking.

Each adapter drives one coding-agent harness headlessly with a pinned model and
captures telemetry. Invocations were verified against the installed CLIs:

  agy       agy --print=<prompt> --model <m> --output-format json
            --print-timeout <t>s --dangerously-skip-permissions
  opencode  opencode run --model provider/model --format json --auto <message>
  pi        pi --print --mode json --no-session --no-mcp --no-extensions
            --model <m> [--provider <p>] <prompt>

When the model is empty, --model is omitted so the harness uses its configured
default. Telemetry JSON schemas differ per harness and are parsed defensively; raw
stdout is always retained so the runner can re-parse or archive it.
"""

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field


@dataclass
class HarnessRunResult:
    """Outcome of a single headless harness run."""

    harness: str
    model: str
    provider: str
    exit_code: int
    wall_time_s: float
    stdout: str
    stderr: str
    timed_out: bool = False
    telemetry: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.exit_code == 0 and not self.timed_out


class HarnessAdapter:
    """Base class for a coding-agent harness adapter."""

    name = ""

    def binary(self):
        """Return the harness executable path, or None if not installed."""
        return shutil.which(self.name)

    def build_command(self, model, provider, prompt, timeout, workdir):
        """Build the headless command list. Override per harness."""
        raise NotImplementedError

    def parse_telemetry(self, stdout):
        """Best-effort telemetry extraction. Override per harness."""
        return {}

    def run(self, model, provider, prompt, workdir, timeout):
        cmd = self.build_command(model, provider, prompt, timeout, workdir)
        # subprocess cwd= does not update the inherited PWD env var, and
        # opencode resolves its project root from PWD -- leaving it stale makes
        # opencode operate on the caller's repo instead of the isolated workdir.
        env = dict(os.environ)
        env["PWD"] = str(workdir)
        env["OLDPWD"] = str(workdir)
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            wall = time.perf_counter() - start
            return HarnessRunResult(
                harness=self.name,
                model=model,
                provider=provider,
                exit_code=proc.returncode,
                wall_time_s=round(wall, 3),
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired as e:
            wall = time.perf_counter() - start
            return HarnessRunResult(
                harness=self.name,
                model=model,
                provider=provider,
                exit_code=-1,
                wall_time_s=round(wall, 3),
                stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
                timed_out=True,
            )

    def run_with_telemetry(self, model, provider, prompt, workdir, timeout):
        result = self.run(model, provider, prompt, workdir, timeout)
        result.telemetry = self.parse_telemetry(result.stdout)
        return result


class OpenCodeAdapter(HarnessAdapter):
    name = "opencode"

    def binary(self):
        return shutil.which("opencode") or "/Users/jerrymindek/.opencode/bin/opencode"

    def build_command(self, model, provider, prompt, timeout, workdir):
        # opencode run pins the model as provider/model; --auto approves tools.
        # Omit --model when empty so opencode uses its configured default.
        cmd = [self.binary(), "run"]
        if model:
            cmd += ["--model", model]
        cmd += ["--format", "json", "--auto", prompt]
        return cmd

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)


class AgyAdapter(HarnessAdapter):
    name = "agy"

    def binary(self):
        return shutil.which("agy") or "/Users/jerrymindek/.local/bin/agy"

    def build_command(self, model, provider, prompt, timeout, workdir):
        # agy's --print takes the prompt as its value; attach it so --model is
        # parsed as a separate flag rather than consumed as the prompt.
        cmd = [self.binary(), f"--print={prompt}"]
        if model:
            cmd += ["--model", model]
        cmd += [
            "--output-format",
            "json",
            "--print-timeout",
            f"{int(timeout)}s",
            "--dangerously-skip-permissions",
        ]
        return cmd

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)


class PiAdapter(HarnessAdapter):
    name = "pi"

    def binary(self):
        return shutil.which("pi")

    def build_command(self, model, provider, prompt, timeout, workdir):
        # pi uses --provider/--model; --mode json for structured output.
        # --no-session/--no-mcp/--no-extensions avoid background server/MCP
        # overhead that otherwise keeps the print-mode process alive after the
        # turn settles (observed hang until timeout).
        cmd = [
            self.binary(),
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--no-mcp",
            "--no-extensions",
        ]
        if model:
            cmd += ["--model", model]
        if provider:
            cmd += ["--provider", provider]
        cmd.append(prompt)
        return cmd

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)


ADAPTERS = {
    "opencode": OpenCodeAdapter,
    "agy": AgyAdapter,
    "pi": PiAdapter,
}


def get_adapter(name):
    cls = ADAPTERS.get(name)
    return cls() if cls else None


def _extract_usage(stdout):
    """Defensively pull token usage from a harness JSON/JSONL stdout.

    Schemas vary by harness; this scans for common usage keys and sums them.
    Returns {} when nothing is found. Raw stdout is retained by the caller.
    """
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0, "reasoning_tokens": 0}
    found = False
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        for candidate in _json_candidates(line):
            u = _find_usage(candidate)
            if u:
                found = True
                for k in usage:
                    usage[k] += u.get(k, 0)
    return usage if found else {}


def _json_candidates(line):
    """Yield parsed JSON objects from a line (whole line, or NDJSON items)."""
    try:
        yield json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return


def _find_usage(obj):
    """Search a nested object for a usage dict with token counts."""
    if isinstance(obj, dict):
        if any(k in obj for k in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")):
            return {
                "input_tokens": obj.get("input_tokens", obj.get("prompt_tokens", 0)) or 0,
                "output_tokens": obj.get("output_tokens", obj.get("completion_tokens", 0)) or 0,
                "cache_read": obj.get("cache_read", obj.get("cacheRead", 0)) or 0,
                "reasoning_tokens": obj.get("reasoning_tokens", obj.get("reasoning", 0)) or 0,
            }
        for value in obj.values():
            hit = _find_usage(value)
            if hit:
                return hit
    elif isinstance(obj, list):
        for item in obj:
            hit = _find_usage(item)
            if hit:
                return hit
    return None
