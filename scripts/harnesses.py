"""Harness adapters for coding-agent benchmarking.

Each adapter drives one coding-agent harness headlessly with a pinned model and
captures telemetry. Invocations were verified against the installed CLIs:

  agy       agy --print=<prompt> --model <m> --output-format json
            --print-timeout <t>s --dangerously-skip-permissions
  aider     aider --yes-always --no-git --no-auto-commits ... --openai-api-base
            <url> --openai-api-key <key> --message <prompt>
            --model openai/<m> --file <file> ...
  llx       llx exec --json -y --timeout <t> --model <m> --provider <p> <prompt>
  opencode  opencode run --standalone --model provider/model --format json
            --auto <message>   (with XDG_DATA_HOME isolated per run)
  omp       omp --print --mode json --no-session --no-extensions --no-skills
            --no-rules --no-context-files --auto-approve --model <m>
            [--provider <p>] <prompt>
  pi        pi --print --mode json --no-session --no-mcp --no-extensions
            --model <m> [--provider <p>] <prompt>

When the model is empty, --model is omitted so the harness uses its configured
default. Telemetry JSON schemas differ per harness and are parsed defensively; raw
stdout is always retained so the runner can re-parse or archive it.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path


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
    reported_model: str = ""

    @property
    def ok(self):
        return self.exit_code == 0 and not self.timed_out


def _resolve_binary(name, fallback=None):
    """Return the executable path: PATH lookup first, fallback only if the file exists."""
    path = shutil.which(name)
    if path:
        return path
    if fallback and os.path.isfile(fallback):
        return fallback
    return None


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

    def parse_model(self, stdout):
        """Model id the harness reports it used, or None if it reports none."""
        return None

    def format_model(self, model):
        """Adapt a reference model id to this harness's CLI format. Default: unchanged."""
        return model

    def default_model(self):
        """Model the harness would use with no --model, if known from its own config."""
        return None

    def extra_env(self, workdir):
        """Extra environment variables for this harness. Override per harness."""
        return {}

    def run(self, model, provider, prompt, workdir, timeout):
        cmd = self.build_command(model, provider, prompt, timeout, workdir)
        # subprocess cwd= does not update the inherited PWD env var, and
        # opencode resolves its project root from PWD -- leaving it stale makes
        # opencode operate on the caller's repo instead of the isolated workdir.
        env = dict(os.environ)
        env["PWD"] = str(workdir)
        env["OLDPWD"] = str(workdir)
        env.update(self.extra_env(workdir))
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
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
        result.reported_model = self.parse_model(result.stdout) or ""
        return result


class OpenCodeAdapter(HarnessAdapter):
    name = "opencode"

    def binary(self):
        return _resolve_binary("opencode", "/Users/jerrymindek/.opencode/bin/opencode")

    def build_command(self, model, provider, prompt, timeout, workdir):
        # opencode run pins the model as provider/model; --auto approves tools.
        # --standalone uses a private server (the background one is shared
        # across runs); omit --model when empty so opencode uses its default.
        cmd = [self.binary(), "run", "--standalone"]
        if model:
            cmd += ["--model", model]
        cmd += ["--format", "json", "--auto", prompt]
        return cmd

    def extra_env(self, workdir):
        # Isolate opencode's data dir (session DB, snapshots) per run so repeats
        # cannot reuse state. Config (~/.config/opencode) stays shared.
        self._data_dir = Path(tempfile.mkdtemp(prefix="opencode-data-"))
        return {"XDG_DATA_HOME": str(self._data_dir)}

    def run(self, model, provider, prompt, workdir, timeout):
        self._data_dir = None
        try:
            return super().run(model, provider, prompt, workdir, timeout)
        finally:
            if self._data_dir:
                shutil.rmtree(self._data_dir, ignore_errors=True)
                self._data_dir = None

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)

    def format_model(self, model):
        # opencode requires "provider/model"; prefix a bare reference model with
        # the provider of opencode's configured default model.
        if not model or "/" in model:
            return model
        return f"{_opencode_default_provider()}/{model}"

    def default_model(self):
        return _opencode_default_model()


def _opencode_default_model():
    """opencode's configured default model (e.g. 'litellm/Qwen3.8-27B-Turbo-1M'), or None."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    candidates = []
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "opencode.json")
    candidates.append(Path.home() / ".config/opencode/opencode.json")
    candidates.append(Path.cwd() / "opencode.jsonc")
    candidates.append(Path.cwd() / "opencode.json")
    for p in candidates:
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        model = data.get("model") if isinstance(data, dict) else None
        if isinstance(model, str) and model:
            return model
    return None


def _opencode_default_provider():
    """Provider prefix of opencode's configured default model (fallback 'litellm')."""
    model = _opencode_default_model()
    if model and "/" in model:
        return model.split("/", 1)[0]
    return "litellm"


class AgyAdapter(HarnessAdapter):
    name = "agy"

    def binary(self):
        return _resolve_binary("agy", "/Users/jerrymindek/.local/bin/agy")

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

    def parse_model(self, stdout):
        return _extract_model(stdout)


class OmpAdapter(HarnessAdapter):
    name = "omp"

    def binary(self):
        return _resolve_binary("omp", "/opt/homebrew/bin/omp")

    def build_command(self, model, provider, prompt, timeout, workdir):
        # omp is a pi-family agent: --print --mode json for structured output;
        # disable session/skills/rules/context discovery for a clean run.
        cmd = [
            self.binary(),
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--auto-approve",
        ]
        if model:
            cmd += ["--model", model]
        if provider:
            cmd += ["--provider", provider]
        cmd.append(prompt)
        return cmd

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)

    def parse_model(self, stdout):
        return _extract_model(stdout)


class AiderAdapter(HarnessAdapter):
    name = "aider"
    DEFAULT_API_BASE = "http://127.0.0.1:4000/v1"

    def binary(self):
        return _resolve_binary("aider", "/Users/jerrymindek/.local/bin/aider")

    def build_command(self, model, provider, prompt, timeout, workdir):
        # aider talks to OpenAI-compatible endpoints; we point it at the local
        # litellm proxy (or OPENAI_API_BASE) and prefix the model with openai/.
        api_base = os.environ.get("OPENAI_API_BASE") or self.DEFAULT_API_BASE
        api_key = os.environ.get("LITELLM_MASTER_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        cmd = [
            self.binary(),
            "--yes-always",
            "--no-git",
            "--no-auto-commits",
            "--no-dirty-commits",
            "--no-auto-lint",
            "--no-auto-test",
            "--no-show-model-warnings",
            "--no-check-model-accepts-settings",
            "--no-check-update",
            "--no-show-release-notes",
            "--analytics-disable",
            "--no-pretty",
            "--input-history-file",
            "/dev/null",
            "--chat-history-file",
            "/dev/null",
            "--openai-api-base",
            api_base,
            "--openai-api-key",
            api_key,
            "--message",
            prompt,
        ]
        if model:
            cmd += ["--model", model if model.startswith("openai/") else f"openai/{model}"]
        for rel in _workdir_files(workdir):
            cmd += ["--file", rel]
        return cmd

    def parse_model(self, stdout):
        m = re.search(r"^Model:\s+(\S+)", stdout, re.MULTILINE)
        if not m:
            return None
        model = m.group(1)
        return model.split("/", 1)[1] if model.startswith("openai/") else model

    def parse_telemetry(self, stdout):
        # aider prints: "Tokens: <sent> sent[, <n> cache write][, <n> cache hit], <received> received."
        # Counts are abbreviated by aider's format_tokens (e.g. 1.2k, 12k), and the
        # cache segments only appear when aider's usage object exposes them.
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0, "reasoning_tokens": 0}
        found = False
        for line in stdout.splitlines():
            m = re.search(r"Tokens:\s+([\d.]+[km]?)\s+sent", line)
            if not m:
                continue
            found = True
            usage["input_tokens"] += _parse_count(m.group(1))
            for label, key in (("received", "output_tokens"), ("cache hit", "cache_read")):
                mm = re.search(rf",\s*([\d.]+[km]?)\s+{label}", line)
                if mm:
                    usage[key] += _parse_count(mm.group(1))
        return usage if found else {}


def _parse_count(text):
    """Parse aider's format_tokens output: '738', '1.2k', '12k', '1.5m'."""
    text = text.strip().lower()
    if text.endswith("k"):
        return int(float(text[:-1]) * 1000)
    if text.endswith("m"):
        return int(float(text[:-1]) * 1_000_000)
    return int(float(text))


def _workdir_files(workdir):
    """Relative paths of non-hidden files under workdir (for aider --file)."""
    root = Path(workdir)
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part == ".git" or part == "__pycache__" or part.startswith(".aider") for part in rel.parts):
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue
        out.append(str(rel))
    return out


class LlxAdapter(HarnessAdapter):
    name = "llx"
    DEFAULT_API_BASE = "http://127.0.0.1:4000/v1"
    LOCAL_PROVIDER = "litellm"

    def binary(self):
        return _resolve_binary("llx", "/Users/jerrymindek/.nvm/versions/node/v24.18.0/bin/llx")

    def _write_config(self):
        """Temporary XDG config with a litellm host entry (llx has no --base-url)."""
        api_base = os.environ.get("OPENAI_API_BASE") or self.DEFAULT_API_BASE
        api_key = os.environ.get("LITELLM_MASTER_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        cfg = Path(tempfile.mkdtemp(prefix="llxcfg-"))
        (cfg / "llx").mkdir()
        (cfg / "llx" / "settings.json").write_text(
            json.dumps({"hosts": [{"name": self.LOCAL_PROVIDER, "url": api_base, "key": api_key}]})
        )
        return cfg

    def extra_env(self, workdir):
        self._config_dir = self._write_config()
        return {"XDG_CONFIG_HOME": str(self._config_dir)}

    def run(self, model, provider, prompt, workdir, timeout):
        self._config_dir = None
        try:
            return super().run(model, provider, prompt, workdir, timeout)
        finally:
            if self._config_dir:
                shutil.rmtree(self._config_dir, ignore_errors=True)
                self._config_dir = None

    def build_command(self, model, provider, prompt, timeout, workdir):
        cmd = [self.binary(), "exec", "--json", "-y", "--timeout", str(int(timeout))]
        if model:
            cmd += ["--model", model]
        cmd += ["--provider", provider or self.LOCAL_PROVIDER]
        cmd.append(prompt)
        return cmd

    def parse_telemetry(self, stdout):
        return _extract_usage(stdout)

    def parse_model(self, stdout):
        return _extract_model(stdout)


ADAPTERS = {
    "aider": AiderAdapter,
    "agy": AgyAdapter,
    "llx": LlxAdapter,
    "omp": OmpAdapter,
    "opencode": OpenCodeAdapter,
    "pi": PiAdapter,
}


def get_adapter(name):
    cls = ADAPTERS.get(name)
    return cls() if cls else None


CLOUD_ONLY_CONFIG = Path(__file__).resolve().parent.parent / "harnesses.json"


def load_cloud_only(path=CLOUD_ONLY_CONFIG):
    """Return {harness_name: reason} for harnesses marked cloud-only in the config.

    The config file (harnesses.json) looks like:
        {"cloud_only": {"agy": {"reason": "..."}}}
    Missing/invalid config yields {} (no harnesses treated as cloud-only).
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    entries = data.get("cloud_only", {}) if isinstance(data, dict) else {}
    out = {}
    if isinstance(entries, dict):
        for name, meta in entries.items():
            out[name] = meta.get("reason", "") if isinstance(meta, dict) else str(meta or "")
    elif isinstance(entries, list):
        for name in entries:
            out[name] = ""
    return out


def split_cloud_only(requested, path=CLOUD_ONLY_CONFIG):
    """Split requested harness names into (runnable, skipped).

    Harnesses marked cloud-only in the config are always skipped (with their
    reason), regardless of any model passed on the command line.

    Returns (runnable_names, skipped) where skipped is [(name, reason)].
    """
    cloud_only = load_cloud_only(path)
    runnable, skipped = [], []
    for name in requested:
        if name in cloud_only:
            skipped.append((name, cloud_only[name]))
        else:
            runnable.append(name)
    return runnable, skipped


def _extract_usage(stdout):
    """Defensively pull token usage from a harness JSON/JSONL stdout.

    Handles the observed schemas:
      - pi / omp : ``message_end`` assistant events -> ``message.usage``
      - opencode : ``step_finish`` events -> ``part.tokens``
      - llx      : ``turn`` events -> per-turn token counts
      - generic  : any nested dict with known usage keys (e.g. agy)

    Normalization: ``input_tokens`` is ALWAYS non-cached prompt tokens and
    ``cache_read`` is cached prompt tokens, so total prompt = input_tokens +
    cache_read. pi/omp/opencode report input excluding cache; llx and agy
    include cache in input, so their cache portion is subtracted here.

    Returns {} when nothing is found. Raw stdout is retained by the caller.
    """
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        events.extend(_json_candidates(line))

    # 1. pi / omp: sum assistant message_end usage (avoids turn_end/agent_end
    #    duplicates of the same messages).
    msg_usages = []
    for ev in events:
        if isinstance(ev, dict) and ev.get("type") == "message_end":
            msg = ev.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("usage"), dict):
                msg_usages.append(_norm_usage(msg["usage"]))
    if msg_usages:
        return _sum_usage(msg_usages)

    # 2. opencode: step_finish events carry per-step tokens.
    step_usages = []
    for ev in events:
        if isinstance(ev, dict) and ev.get("type") == "step_finish":
            part = ev.get("part")
            if isinstance(part, dict) and isinstance(part.get("tokens"), dict):
                step_usages.append(_norm_usage(part["tokens"]))
    if step_usages:
        return _sum_usage(step_usages)

    # 3. llx: 'turn' events carry per-turn token counts. input_tokens includes
    #    cached_tokens, so subtract to normalize to non-cached input.
    turn_usages = []
    for ev in events:
        if isinstance(ev, dict) and ev.get("type") == "turn" and "input_tokens" in ev:
            u = _norm_usage(ev)
            u["input_tokens"] = max(0, u["input_tokens"] - u["cache_read"])
            turn_usages.append(u)
    if turn_usages:
        return _sum_usage(turn_usages)

    # 4. generic fallback (agy and plain JSON usage dicts). agy's input_tokens
    #    includes cache reads, so subtract to normalize to non-cached input.
    generic = []
    for ev in events:
        u = _find_usage(ev)
        if u:
            u["input_tokens"] = max(0, u["input_tokens"] - u["cache_read"])
            generic.append(u)
    return _sum_usage(generic) if generic else {}


def _extract_model(stdout):
    """Return the model id reported by harness output.

    Handles pi/omp ``message_end`` (message.model) and llx ``run.started`` /
    ``turn`` (model). opencode and agy do not include a model id, so this
    returns None for them.
    """
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        for ev in _json_candidates(line):
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "message_end":
                msg = ev.get("message")
                if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("model"):
                    return str(msg["model"])
            elif ev.get("type") in ("run.started", "turn") and ev.get("model"):
                return str(ev["model"])
    return None


def _norm_usage(u):
    """Normalize a usage dict to the canonical token keys."""
    cache_read = u.get("cache_read", u.get("cacheRead", u.get("cache_read_tokens", u.get("cached_tokens"))))
    if cache_read is None and isinstance(u.get("cache"), dict):
        cache_read = u["cache"].get("read", 0)
    return {
        "input_tokens": u.get("input_tokens", u.get("input", u.get("prompt_tokens", 0))) or 0,
        "output_tokens": u.get("output_tokens", u.get("output", u.get("completion_tokens", 0))) or 0,
        "cache_read": cache_read or 0,
        "reasoning_tokens": (
            u.get("reasoning_tokens", u.get("reasoningTokens", u.get("reasoning", u.get("thinking_tokens", 0)))) or 0
        ),
    }


def _sum_usage(usages):
    total = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0, "reasoning_tokens": 0}
    for u in usages:
        for k in total:
            total[k] += u.get(k, 0) or 0
    return total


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
            return _norm_usage(obj)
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
