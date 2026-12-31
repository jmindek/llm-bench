#!/usr/bin/env python3
"""Provider comparison benchmark with rich TUI.

Discovers local providers, lets the user select which to benchmark via a TUI,
runs all selected providers in parallel, and outputs a comparison table + CSV rows.

Usage:
    python3 scripts/bench_compare.py                          # interactive TUI
    python3 scripts/bench_compare.py --providers mlx,vllm     # skip TUI
    python3 scripts/bench_compare.py --all                    # benchmark all discovered
    python3 scripts/bench_compare.py --no-progress            # skip TUI progress
"""

import argparse
import csv
import datetime as dt
import ipaddress
import json
import os
import random
import re
import select
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

# Add scripts dir to path so we can import common
sys.path.insert(0, str(Path(__file__).parent))
import common

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WELL_KNOWN_ENDPOINTS = [
    ("localhost", 8080),  # mlx-lm / llama.cpp default
    ("localhost", 8000),  # omlx / vLLM default
    ("localhost", 8001),  # another common port
    ("localhost", 1234),  # Bionic (formerly LM Studio) default
    ("localhost", 9000),
]

KNOWN_API_KEY_ENV_VARS = (
    "OMLX_API_KEY",
    "OPTIQ_API_KEY",
    "LITELLM_MASTER_KEY",
    "OPENAI_API_KEY",
    "LLM_BENCH_API_KEY",
    "BIONIC_API_KEY",
    "LMSTUDIO_API_KEY",
)

CONFIG_DIR = Path.home() / ".config"
DOCUMENTS_DIR = Path.home() / "Documents"
LLM_PLATFORM_DIR = Path.home() / "llm_platform"
PROVIDER_DIR_HINTS = ("provider", "llm", "mlx", "vllm", "optiq", "omlx")
MAX_SCAN_DEPTH = 3

CONFIG_SUFFIXES = (".json", ".jsonc", ".yaml", ".yml", ".toml")

URL_KEYS = ("url", "baseURL", "base_url", "endpoint")

# Provider entries to ignore during discovery / summary (e.g. LiteLLM, which is a
# proxy/router rather than a local inference provider). Config: providers.json
# {"exclude": ["litellm", "127.0.0.1:4000"]} -- case-insensitive substring
# matching against provider name + url.
PROVIDERS_CONFIG = Path(__file__).resolve().parent.parent / "providers.json"


def load_excluded_providers(path=PROVIDERS_CONFIG):
    """Return lowercase exclusion patterns from providers.json (or [])."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return []
    entries = data.get("exclude", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return []
    return [str(e).strip().lower() for e in entries if str(e).strip()]


def is_excluded_provider(provider, patterns=None):
    """True if provider's name or url matches an exclusion pattern."""
    if patterns is None:
        patterns = load_excluded_providers()
    haystack = f"{provider.get('name', '')} {provider.get('url', '')}".lower()
    return any(pat in haystack for pat in patterns)


LOCAL_HOSTNAMES = ("localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal")
LOCAL_SUFFIXES = (".localhost", ".local", ".lan", ".internal", ".home.arpa")


def is_local_url(url):
    """True if the URL host is loopback, a private IP, or a local-only hostname."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    if not host:
        return False
    if host in LOCAL_HOSTNAMES or host.endswith(LOCAL_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def is_local_provider(provider):
    """True if the provider endpoint is on this machine / local network."""
    return is_local_url(provider.get("url", ""))


CSV_COLUMNS = [
    "run_id",
    "bench_id",
    "device",
    "provider",
    "model",
    "warm_ttft_s",
    "avg_gen_tps",
    "pp_tokps_16k",
    "pp_tokps_32k",
    "start_time",
    "end_time",
    "duration",
    "schema_version",
]

SCHEMA_VERSION = "1"
DEFAULT_CSV_PATH = str(Path(__file__).resolve().parent.parent / "model-provider-benchmarks.csv")
DEFAULT_AUTO_SELECT_SECONDS = 0.0
QUICK_DECODE_TOKENS = 200

BIONIC_LMS_CANDIDATES = [
    "/Applications/Bionic.app/Contents/Resources/app/.webpack-bionic/lms",
    "/Applications/LM Studio.app/Contents/Resources/app/.webpack/lms",
]

ENV_REF_RE = re.compile(r"\{env:([^}]+)\}|\$\{([^}]+)\}")
ENV_FILE_PATHS = [
    Path.home() / "llm_platform" / ".env",
    Path.home() / ".env",
]


# ---------------------------------------------------------------------------
# Environment reference resolution
# ---------------------------------------------------------------------------


def _load_env_file(path):
    """Load KEY=VALUE pairs from a single .env file. Returns dict."""
    env = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return env


def load_env_files(paths=None):
    """Load KEY=VALUE pairs from .env files. Returns dict (does not override os.environ)."""
    if paths is None:
        paths = ENV_FILE_PATHS
    env = {}
    for path in paths:
        env.update(_load_env_file(path))
    return env


def resolve_env_refs(value):
    """Resolve {env:VAR} and ${VAR} references using os.environ, then .env files.

    Non-string values and strings without references are returned unchanged.
    Unresolvable references become empty strings (a warning is printed to stderr).
    """
    if not isinstance(value, str) or not ENV_REF_RE.search(value):
        return value
    file_env = load_env_files()

    def _replace(match):
        name = match.group(1) or match.group(2)
        if name in os.environ:
            return os.environ[name]
        if name in file_env:
            return file_env[name]
        print(f"WARNING: unresolved env reference: {name}", file=sys.stderr)
        return ""

    return ENV_REF_RE.sub(_replace, value)


# ---------------------------------------------------------------------------
# Provider discovery
# ---------------------------------------------------------------------------


def candidate_api_keys():
    """Return ordered unique API keys from os.environ and .env files."""
    file_env = load_env_files()
    keys = []
    for name in KNOWN_API_KEY_ENV_VARS:
        value = os.environ.get(name) or file_env.get(name)
        if value and value not in keys:
            keys.append(value)
    return keys


def _provider_name_from_response(resp, data, host, port):
    """Infer a provider name from the /v1/models response."""
    items = data.get("data") if isinstance(data, dict) else None
    if isinstance(items, list) and items and isinstance(items[0], dict):
        owned_by = items[0].get("owned_by")
        if isinstance(owned_by, str) and owned_by:
            low = owned_by.lower()
            if "llama" in low:
                return "llama.cpp"
            if "omlx" in low:
                return "omlx"
            if "lmstudio" in low or "lm studio" in low or "lm-studio" in low or "bionic" in low:
                return "bionic"
            if low not in ("organization_owner", "system", "openai"):
                return owned_by
    try:
        server = str(resp.headers.get("Server", "")).lower()
    except Exception:
        server = ""
    if "basehttp" in server and "python" in server:
        return "mlx-lm"
    if port == 1234:
        return "bionic"
    return f"{host}:{port}"


def probe_endpoint(host, port, timeout=2, api_key=None):
    """Probe an endpoint, trying configured API keys on 401/403.

    Returns provider info dict or None.
    """
    url = f"http://{host}:{port}/v1/chat/completions"
    keys = [api_key] if api_key else [None] + candidate_api_keys()
    for key in keys:
        headers = common.build_headers(key)
        try:
            resp = requests.get(f"http://{host}:{port}/v1/models", headers=headers, timeout=timeout)
        except (requests.RequestException, OSError, ValueError):
            return None
        if resp.status_code == 200:
            try:
                data = resp.json()
            except (json.JSONDecodeError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            return {
                "name": _provider_name_from_response(resp, data, host, port),
                "url": url,
                "models": models if models else [f"model-{port}"],
                "api_key": key,
                "discovered": True,
            }
        if resp.status_code not in (401, 403):
            return None
    return None


def ask_scan_permission():
    """Ask the user for permission to scan home dirs. Returns bool."""
    try:
        answer = input("Scan home directories (~/.config, ~/Documents, ~/llm_platform) for provider configs? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def discover_providers(ask_permission=True, no_scan=False):
    """Discover providers via port scan + home dir scan.

    ask_permission: when True, prompt before scanning home directories.
    no_scan: when True, skip the home directory scan entirely.

    Returns a list of provider dicts.
    """
    providers = []
    seen_urls = set()

    # Port scan
    for host, port in WELL_KNOWN_ENDPOINTS:
        result = probe_endpoint(host, port)
        if result and result["url"] not in seen_urls:
            seen_urls.add(result["url"])
            providers.append(result)

    # Home dir scan (with permission)
    if not no_scan and (not ask_permission or ask_scan_permission()):
        try:
            providers.extend(scan_home_dirs(seen_urls))
        except PermissionError:
            pass

    patterns = load_excluded_providers()
    return [p for p in providers if not is_excluded_provider(p, patterns) and is_local_provider(p)]


def _iter_config_files(root, max_depth=MAX_SCAN_DEPTH):
    """Yield config files under root up to max_depth, ignoring permission errors."""
    root = Path(root)
    if not root.exists():
        return
    root_depth = len(root.parts)

    def _ignore_error(_err):
        return None

    for dirpath, dirnames, filenames in os.walk(root, onerror=_ignore_error):
        current = Path(dirpath)
        depth = len(current.parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for filename in filenames:
            p = current / filename
            if p.suffix in CONFIG_SUFFIXES:
                yield p


def _safe_parse(path, seen_urls):
    """Parse one config file, swallowing errors."""
    try:
        return parse_provider_file(path, seen_urls)
    except Exception:
        return []


def scan_home_dirs(seen_urls=None):
    """Scan known config dirs for provider configurations."""
    if seen_urls is None:
        seen_urls = set()
    providers = []

    # ~/.config: look at config files up to a shallow depth
    for f in _iter_config_files(CONFIG_DIR):
        providers.extend(_safe_parse(f, seen_urls))

    # ~/Documents: only provider-ish directories (avoid walking the whole tree)
    if DOCUMENTS_DIR.exists():
        try:
            for child in DOCUMENTS_DIR.iterdir():
                if child.is_dir() and any(h in child.name.lower() for h in PROVIDER_DIR_HINTS):
                    for f in _iter_config_files(child):
                        providers.extend(_safe_parse(f, seen_urls))
        except (PermissionError, OSError):
            pass

    # ~/llm_platform: existing convention from extract_pipeline_metrics.py
    for f in _iter_config_files(LLM_PLATFORM_DIR):
        providers.extend(_safe_parse(f, seen_urls))

    return providers


def _strip_jsonc_comments(text):
    """Remove // line comments outside of strings from JSONC text."""
    out = []
    in_string = False
    escape = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _load_config_content(content, suffix):
    """Parse config file content into Python data. Returns None on failure."""
    if suffix == ".toml":
        try:
            import tomllib

            return tomllib.loads(content)
        except Exception:
            return None
    if suffix in (".json", ".jsonc"):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            if suffix == ".jsonc":
                try:
                    return json.loads(_strip_jsonc_comments(content))
                except json.JSONDecodeError:
                    pass
    try:
        import yaml

        return yaml.safe_load(content)
    except Exception:
        return None


def _name_from_url(url):
    """Derive a provider name from a URL."""
    m = re.match(r"https?://([^/:]+)(?::(\d+))?", url or "")
    if m:
        return f"{m.group(1)}:{m.group(2)}" if m.group(2) else m.group(1)
    return "unknown"


def _is_v1_url(value):
    """Return True if value looks like an OpenAI-compatible v1 endpoint or base URL."""
    if not isinstance(value, str):
        return False
    return "/v1/" in value or value.rstrip("/").endswith("/v1")


def _normalize_chat_url(url):
    """Normalize a v1 base URL (e.g. http://host:port/v1) to a chat completions URL."""
    stripped = url.rstrip("/")
    if stripped.endswith("/v1"):
        return f"{stripped}/chat/completions"
    return url


def _models_of(data):
    """Extract a list of model names from a config dict."""
    models = []
    raw = data.get("models")
    if isinstance(raw, dict):
        models = [m for m in raw.keys() if isinstance(m, str)]
    elif isinstance(raw, list):
        models = [m for m in raw if isinstance(m, str)]
    single = data.get("model")
    if isinstance(single, str) and single:
        models = [single] + [m for m in models if m != single]
    return models


def _find_provider_entries(data, parent_name=None, inherited_models=None):
    """Recursively yield (name, url, models, api_key) tuples from config data."""
    if isinstance(data, list):
        for item in data:
            yield from _find_provider_entries(item, parent_name, inherited_models)
        return
    if not isinstance(data, dict):
        return

    url = None
    for key in URL_KEYS:
        value = data.get(key)
        if _is_v1_url(value):
            url = value
            break

    if url:
        models = _models_of(data) or list(inherited_models or []) or ["unknown"]
        api_key = data.get("api_key") or data.get("apiKey") or data.get("key")
        name = data.get("name") or data.get("provider") or parent_name or _name_from_url(url)
        yield name, url, models, api_key
        return

    models_here = _models_of(data) or inherited_models
    for key, value in data.items():
        if key in ("provider", "providers") and isinstance(value, dict):
            for provider_name, cfg in value.items():
                if isinstance(cfg, dict):
                    cfg = dict(cfg)
                    cfg_models = _models_of(cfg)
                    if cfg_models:
                        cfg["models"] = cfg_models
                yield from _find_provider_entries(cfg, provider_name, models_here)
        else:
            yield from _find_provider_entries(value, parent_name, models_here)


def parse_provider_file(filepath, seen_urls):
    """Parse a config file for provider endpoints. Returns list of provider dicts."""
    try:
        content = filepath.read_text()
    except OSError:
        return []

    data = _load_config_content(content, filepath.suffix)
    if data is None:
        return []

    providers = []
    for name, url, models, api_key in _find_provider_entries(data):
        url = resolve_env_refs(url)
        api_key = resolve_env_refs(api_key)
        url = _normalize_chat_url(url)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        providers.append(
            {
                "name": name,
                "url": url,
                "models": models,
                "api_key": api_key,
                "discovered": False,
            }
        )
    return providers


def expand_targets(providers):
    """Flatten providers into one benchmark target per (provider, model) pair."""
    targets = []
    for p in providers:
        models = p.get("models") or ["unknown"]
        for model in models:
            targets.append({**p, "model": model, "models": [model]})
    return targets


def select_by_names(candidates, names):
    """Select targets matching provider name, model name, or 'name:model'."""
    selected = []
    for p in candidates:
        provider = p.get("name", "")
        model = p.get("model") or (p.get("models") or ["unknown"])[0]
        if provider in names or model in names or f"{provider}:{model}" in names:
            selected.append(p)
    return selected


# ---------------------------------------------------------------------------
# TUI
# ---------------------------------------------------------------------------


def _display_selection(console, candidates, selected, cursor=0, auto_select_seconds=0.0):
    """Display the current selection state."""
    from rich.markup import escape
    from rich.text import Text

    console.clear()
    console.print(
        Text(
            "Select models to benchmark (Arrows/J/K move, Space toggle, A all, N none, Enter confirm, Q quit):",
            style="bold",
        )
    )
    console.print()

    for i, p in enumerate(candidates):
        pointer = ">" if i == cursor else " "
        marker = "[green](x)[/green]" if i in selected else "[dim]( )[/dim]"
        name = escape(str(p.get("name", "unknown")))
        url = escape(str(p.get("url", "")))
        model = p.get("model") or (p.get("models") or [""])[0]
        model_str = escape(str(model)) if model else ""
        source = " [dim](config)[/dim]" if p.get("discovered") is False else ""
        console.print(f" {pointer} {marker} {name}{source}  {model_str}", highlight=False)
        console.print(f"       {url}", highlight=False)
        console.print()

    console.print(f"[dim]Selected: {len(selected)}/{len(candidates)}[/dim]")
    if auto_select_seconds and auto_select_seconds > 0:
        console.print(f"[dim]Auto-selects all in {auto_select_seconds:g}s if no input.[/dim]")


def _read_char(fd, timeout=None):
    """Read a single character from a raw fd with optional timeout. Returns str or None."""
    ready, _, _ = select.select([fd], [], [], timeout)
    if not ready:
        return None
    try:
        data = os.read(fd, 1)
    except OSError:
        return None
    if not data:
        return None
    return data.decode("utf-8", "replace")


def _decode_key(fd, timeout=None):
    """Read and decode one key press from fd.

    Returns key names ('up', 'down', 'enter', 'space', 'all', 'none', 'cancel')
    or the raw character, or None on timeout/EOF.
    """
    ch = _read_char(fd, timeout)
    if ch is None:
        return None
    if ch == "\x1b":
        seq = ""
        for _ in range(2):
            nxt = _read_char(fd, 0.05)
            if nxt is None:
                break
            seq += nxt
        if seq in ("[A", "OA"):
            return "up"
        if seq in ("[B", "OB"):
            return "down"
        return "escape"
    if ch in ("\r", "\n"):
        return "enter"
    if ch == " ":
        return "space"
    if ch == "\x03":
        return "cancel"
    if ch in ("k", "K"):
        return "up"
    if ch in ("j", "J"):
        return "down"
    if ch in ("a", "A"):
        return "all"
    if ch in ("n", "N"):
        return "none"
    if ch in ("q", "Q"):
        return "cancel"
    return ch


def _apply_key(key, cursor, selected, n_candidates):
    """Apply a decoded key to selection state.

    Returns (action, cursor, selected) where action is 'continue', 'confirm' or 'cancel'.
    """
    if key == "enter":
        return "confirm", cursor, selected
    if key == "cancel":
        return "cancel", cursor, selected
    if key == "space":
        if cursor in selected:
            selected.discard(cursor)
        else:
            selected.add(cursor)
    elif key == "up":
        cursor = max(0, cursor - 1)
    elif key == "down":
        cursor = min(n_candidates - 1, cursor + 1)
    elif key == "all":
        if len(selected) == n_candidates:
            selected = set()
        else:
            selected = set(range(n_candidates))
    elif key == "none":
        selected = set()
    return "continue", cursor, selected


def render_tui(candidates, auto_select_seconds=DEFAULT_AUTO_SELECT_SECONDS):
    """Render a rich TUI for provider selection. Returns selected providers."""
    try:
        from rich.console import Console
    except ImportError:
        print("rich not installed. Falling back to plain text selection.")
        return select_providers_fallback(candidates)

    if not candidates:
        print("No providers discovered.")
        return []

    if not sys.stdin.isatty():
        return select_providers_fallback(candidates)

    console = Console()
    selected = set(range(len(candidates)))
    cursor = 0
    _display_selection(console, candidates, selected, cursor, auto_select_seconds)

    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
    except (AttributeError, OSError, ValueError):
        return select_providers_fallback(candidates)

    timeout = auto_select_seconds if auto_select_seconds and auto_select_seconds > 0 else None
    deadline = time.monotonic() + timeout if timeout else None

    try:
        while True:
            remaining = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break  # auto-select: keep current selection (all by default)
            key = _decode_key(fd, remaining)
            if key is None:
                break  # timeout / EOF
            if timeout:
                deadline = time.monotonic() + timeout
            action, cursor, selected = _apply_key(key, cursor, selected, len(candidates))
            if action == "confirm":
                break
            if action == "cancel":
                return []
            _display_selection(console, candidates, selected, cursor, auto_select_seconds)
    except (EOFError, KeyboardInterrupt):
        return []
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

    return [candidates[i] for i in sorted(selected)]


def select_providers_fallback(candidates):
    """Fallback text-based provider selection."""
    if not candidates:
        print("No providers discovered.")
        return []

    print("\nAvailable providers:")
    for i, p in enumerate(candidates):
        name = p.get("name", "unknown")
        url = p.get("url", "")
        model = p.get("model") or (p.get("models") or [""])[0]
        model_str = str(model) if model else ""
        source = " (config)" if p.get("discovered") is False else ""
        print(f"  [{i}] {name}{source}  {model_str}")
        print(f"      {url}")

    print()
    try:
        indices = input("Enter indices to benchmark (comma-separated, or empty for all): ").strip()
        if not indices:
            return candidates
        selected = [int(i.strip()) for i in indices.split(",") if i.strip().isdigit()]
        return [candidates[i] for i in selected if 0 <= i < len(candidates)]
    except (EOFError, KeyboardInterrupt, ValueError):
        return []


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------


def build_prompt(ctx_tokens):
    """Build a filler prompt approximating ctx_tokens, with a random prefix to defeat prefix caching."""
    filler = "Word. " * (ctx_tokens // 6)
    prefix = f"-seed-{random.randint(0, 100000)}"
    return f"{prefix} Here is a long context: {filler}"


def run_bench_stream(provider, decode_tokens=None):
    """Run warmup + TTFT + sustained decode benchmark.

    Returns dict with warm_ttft_s and avg_gen_tps.
    """
    url = provider["url"]
    model = _target_model(provider)
    api_key = provider.get("api_key")

    # Warmup
    for _ in range(common.WARMUP_REQUESTS):
        try:
            common.stream_once(common.WARMUP_TOKENS, url, model, api_key)
        except Exception:
            pass

    # Measure warm TTFT (3 samples)
    ttfts = []
    for _ in range(common.TTFT_MEASURE_REQUESTS):
        try:
            t, _, _, _, _, _ = common.stream_once(common.TTFT_MEASURE_TOKENS, url, model, api_key)
            if t is not None:
                ttfts.append(t)
        except Exception:
            pass

    warm_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0

    # Sustained decode
    if decode_tokens is None:
        decode_tokens = common.MAX_TOKENS
    try:
        ttft, _, n, total, first_delta, last_delta = common.stream_once(decode_tokens, url, model, api_key)
        if last_delta and first_delta is not None:
            dec = last_delta - first_delta
        else:
            dec = total - (ttft or 0)
        tps = n / dec if dec > 0 else 0.0
    except Exception:
        tps = 0.0

    return {
        "warm_ttft_s": round(warm_ttft, 3),
        "avg_gen_tps": round(tps, 1),
    }


def run_bench_pptg(provider, ctx_tokens):
    """Run prefill + generation benchmark at a given context length.

    Returns dict with pp_tokps key.
    """
    url = provider["url"]
    model = _target_model(provider)
    api_key = provider.get("api_key")
    prompt = build_prompt(ctx_tokens)

    try:
        ttft, pt, _ct, _total, _first_delta, _last_delta = common.stream_once(
            common.MAX_TOKENS, url, model, api_key, prompt
        )
    except Exception:
        return {"pp_tokps": 0.0}

    pp = pt / ttft if ttft and ttft > 0 else 0.0

    return {"pp_tokps": round(pp, 0)}


def _target_model(provider):
    """Resolve the model name for a benchmark target."""
    if provider.get("model"):
        return provider["model"]
    models = provider.get("models") or ["unknown"]
    return models[0]


def check_reachable(provider, timeout=5):
    """Quick reachability/auth probe before running the full benchmark.

    Returns (ok, reason).
    """
    url = provider.get("url", "")
    models_url = url.replace("/chat/completions", "/models")
    headers = common.build_headers(provider.get("api_key"))
    try:
        resp = requests.get(models_url, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        return False, f"unreachable ({type(e).__name__})"
    if resp.status_code in (401, 403):
        return False, f"authentication failed (HTTP {resp.status_code})"
    return True, f"HTTP {resp.status_code}"


def check_model_available(provider, timeout=120):
    """Send a minimal streaming chat request to verify the model loads and responds.

    Returns (ok, reason). On HTTP errors, includes the server's error text.
    """
    url = provider.get("url", "")
    body = {
        "model": _target_model(provider),
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": True,
    }
    try:
        resp = requests.post(url, json=body, headers=common.build_headers(provider.get("api_key")), timeout=timeout)
    except requests.RequestException as e:
        return False, f"unreachable ({type(e).__name__})"
    with resp:
        if resp.status_code != 200:
            detail = ""
            try:
                detail = resp.text.strip().replace("\n", " ")[:300]
            except Exception:
                pass
            return False, f"HTTP {resp.status_code}: {detail}" if detail else f"HTTP {resp.status_code}"
        try:
            for _ in resp.iter_lines():
                break
        except requests.RequestException as e:
            return False, f"stream error ({type(e).__name__})"
    return True, "HTTP 200"


def _find_bionic_lms():
    """Locate the bundled Bionic/LM Studio lms CLI."""
    for path in BIONIC_LMS_CANDIDATES:
        if os.path.exists(path) and os.access(path, os.X_OK):
            return path
    return shutil.which("lms")


def unload_model(provider, model):
    """Best-effort unload of a model from a provider after benchmarking.

    Supports omlx (admin HTTP API) and Bionic/LM Studio (lms CLI).
    Returns (ok, message).
    """
    name = (provider.get("name") or "").lower()
    url = provider.get("url", "")

    if "omlx" in name:
        parsed = urlparse(url)
        admin_url = f"{parsed.scheme}://{parsed.netloc}/admin/api/models/{quote(model, safe='')}/unload"
        try:
            resp = requests.post(admin_url, headers=common.build_headers(provider.get("api_key")), timeout=30)
        except requests.RequestException as e:
            return False, f"omlx unload failed ({type(e).__name__})"
        if resp.status_code == 200:
            return True, f"unloaded {model} from omlx"
        return False, f"omlx unload failed (HTTP {resp.status_code}: {resp.text[:200]})"

    if "bionic" in name or "lm-studio" in name or "lm studio" in name:
        lms = _find_bionic_lms()
        if not lms:
            return False, "bionic unload failed: lms CLI not found"
        try:
            proc = subprocess.run([lms, "unload", model], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            return False, f"bionic unload failed ({type(e).__name__})"
        if proc.returncode == 0:
            return True, f"unloaded {model} from bionic"
        output = (proc.stderr or proc.stdout or "").strip().replace("\n", " ")[:200]
        return False, f"bionic unload failed (exit {proc.returncode}: {output})"

    return True, f"no unload API for provider '{name or url}'"


def run_all_tests(provider, decode_tokens=None, include_pp32=True, unload=True):
    """Run the benchmark tests for a provider.

    Returns a result dict with all metrics. When include_pp32 is False, the
    32k prefill test is skipped and pp_tokps_32k is set to None. When unload
    is True, the model is unloaded from the provider after the run completes.
    """
    ok, reason = check_reachable(provider)
    if not ok:
        raise RuntimeError(
            f"{provider.get('name', 'unknown')} / {_target_model(provider)} at {provider.get('url', '')}: {reason}"
        )
    ok, reason = check_model_available(provider)
    if not ok:
        raise RuntimeError(
            f"{provider.get('name', 'unknown')} / {_target_model(provider)} at {provider.get('url', '')}: {reason}"
        )

    results = {
        "provider": provider.get("name", "unknown"),
        "model": _target_model(provider),
    }

    try:
        # Test 1: TTFT + sustained decode
        results.update(run_bench_stream(provider, decode_tokens))

        # Test 2: prefill @ 16k
        results["pp_tokps_16k"] = run_bench_pptg(provider, 16000).get("pp_tokps", 0.0)

        # Test 3: prefill @ 32k (optional)
        if include_pp32:
            results["pp_tokps_32k"] = run_bench_pptg(provider, 32000).get("pp_tokps", 0.0)
        else:
            results["pp_tokps_32k"] = None

        if not any(results.get(k) for k in ("warm_ttft_s", "avg_gen_tps", "pp_tokps_16k", "pp_tokps_32k")):
            raise RuntimeError("no successful responses (all metrics are zero)")

        return results
    finally:
        if unload:
            ok, message = unload_model(provider, _target_model(provider))
            if not ok:
                print(f"WARNING: {message}", file=sys.stderr)
            elif "no unload API" not in message:
                print(f"Unloaded: {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def format_table(results):
    """Format results as a comparison table string."""
    if not results:
        return "No results to display."

    # Column definitions: (header, key, width, format_fn)
    cols = [
        ("Provider", "provider", 12, lambda v: str(v) if v else "-"),
        ("Model", "model", 24, lambda v: str(v) if v else "-"),
        ("TTFT(s)", "warm_ttft_s", 10, lambda v: f"{v:.3f}" if v else "-"),
        ("Decode TPS", "avg_gen_tps", 12, lambda v: f"{v:.1f}" if v else "-"),
        ("PP@16k", "pp_tokps_16k", 10, lambda v: f"{int(v):,}" if v and v > 0 else "-"),
        ("PP@32k", "pp_tokps_32k", 10, lambda v: f"{int(v):,}" if v and v > 0 else "-"),
    ]

    header = "  ".join(c[0].ljust(c[2]) for c in cols)
    sep = "  ".join("-" * c[2] for c in cols)

    lines = [header, sep]
    for r in results:
        row_parts = []
        for _, key, width, fmt in cols:
            val = r.get(key, 0)
            row_parts.append(fmt(val).ljust(width))
        lines.append("  ".join(row_parts))

    return "\n".join(lines)


def _max_bench_number(rows):
    """Highest numeric suffix among bench-NNN ids (supports legacy run_id values)."""
    max_num = 0
    for r in rows:
        for key in ("bench_id", "run_id"):
            m = re.match(r"bench-(\d+)", str(r.get(key, "") or ""))
            if m:
                max_num = max(max_num, int(m.group(1)))
    return max_num


def _max_run_id(rows):
    """Highest integer run_id (ignores legacy bench-NNN values)."""
    max_id = 0
    for r in rows:
        value = str(r.get("run_id", "") or "").strip()
        if value.isdigit():
            max_id = max(max_id, int(value))
    return max_id


def write_csv_rows(results, csv_path=DEFAULT_CSV_PATH):
    """Append CSV rows to model-provider-benchmarks.csv.

    One call is one benchmark run: every row written by the call shares a new
    integer run_id, and each row gets its own unique bench_id (bench-NNN).
    """
    path = os.path.expanduser(csv_path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    existing_rows = []
    existing_keys = []
    if os.path.exists(path):
        try:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                existing_keys = list(reader.fieldnames or [])
                existing_rows = list(reader)
        except Exception:
            existing_rows = []
            existing_keys = []

    max_bench = _max_bench_number(existing_rows)
    run_id = _max_run_id(existing_rows) + 1

    device = _detect_device()
    now = dt.datetime.now(dt.UTC)

    new_rows = []
    for i, result in enumerate(results):
        duration = result.get("duration", 0) or 0
        new_rows.append(
            {
                "run_id": run_id,
                "bench_id": f"bench-{max_bench + i + 1:03d}",
                "device": device,
                "provider": result["provider"],
                "model": result["model"],
                "warm_ttft_s": result.get("warm_ttft_s", ""),
                "avg_gen_tps": result.get("avg_gen_tps", ""),
                "pp_tokps_16k": result.get("pp_tokps_16k", ""),
                "pp_tokps_32k": result.get("pp_tokps_32k", ""),
                "start_time": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "end_time": (now + dt.timedelta(seconds=duration)).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "duration": duration,
                "schema_version": SCHEMA_VERSION,
            }
        )

    merged_keys = list(existing_keys)
    for row in new_rows:
        for key in row:
            if key not in merged_keys:
                merged_keys.append(key)
    if not merged_keys:
        merged_keys = list(CSV_COLUMNS)

    all_rows = existing_rows + new_rows
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=merged_keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in merged_keys})


def _detect_device():
    """Detect the current device name."""
    return common.detect_device()


# ---------------------------------------------------------------------------
# Parallel execution with progress
# ---------------------------------------------------------------------------


def run_all_parallel(selected, no_progress=False, decode_tokens=None, include_pp32=True, sequential=False, unload=True):
    """Run benchmarks on all selected providers (in parallel or sequentially).

    Returns list of result dicts and the total duration.
    """
    start_time = time.perf_counter()
    results_by_index = {}
    max_workers = 1 if sequential else max(1, len(selected))

    if not no_progress:
        try:
            from rich.console import Console
            from rich.live import Live
            from rich.progress import Progress, SpinnerColumn, TextColumn

            console = Console()
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=False,
            )

            with Live(progress, refresh_per_second=10):
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {}
                    for idx, p in enumerate(selected):
                        task = progress.add_task(f"Running {p.get('name', 'unknown')}...", total=None)
                        future = executor.submit(run_all_tests, p, decode_tokens, include_pp32, unload)
                        futures[future] = (idx, p, task)

                    for future in as_completed(futures):
                        idx, p, task = futures[future]
                        try:
                            results_by_index[idx] = future.result()
                            progress.update(task, description=f"Done: {p.get('name', 'unknown')}")
                        except Exception as e:
                            progress.update(task, description=f"Failed: {p.get('name', 'unknown')} - {e}")
        except ImportError:
            # Fallback: no rich, run sequentially with print
            for idx, p in enumerate(selected):
                print(f"\nRunning {p.get('name', 'unknown')}...")
                try:
                    results_by_index[idx] = run_all_tests(p, decode_tokens, include_pp32, unload)
                    print(f"  Done: {p.get('name', 'unknown')}")
                except Exception as e:
                    print(f"  Failed: {p.get('name', 'unknown')} - {e}")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(run_all_tests, p, decode_tokens, include_pp32, unload): (idx, p)
                for idx, p in enumerate(selected)
            }
            for future in as_completed(futures):
                idx, p = futures[future]
                try:
                    results_by_index[idx] = future.result()
                except Exception as e:
                    print(f"Failed {p.get('name', 'unknown')}: {e}", file=sys.stderr)

    total_duration = time.perf_counter() - start_time
    results = [results_by_index[i] for i in sorted(results_by_index)]
    for r in results:
        r["duration"] = round(total_duration, 1)

    return results, total_duration


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Provider comparison benchmark")
    parser.add_argument("--providers", help="Comma-separated provider names to benchmark (skip TUI)")
    parser.add_argument("--models", help="Comma-separated model name filters (substring, case-insensitive)")
    parser.add_argument("--all", action="store_true", help="Benchmark all discovered providers (skip TUI)")
    parser.add_argument("--out", default=DEFAULT_CSV_PATH, help="CSV output path")
    parser.add_argument(
        "--timeout",
        type=float,
        default=common.DEFAULT_TIMEOUT,
        help=f"Per-request timeout in seconds (default: {common.DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--auto-select",
        type=float,
        default=DEFAULT_AUTO_SELECT_SECONDS,
        help="TUI auto-select timeout in seconds; auto-selects all on no input (0 disables, default 0)",
    )
    parser.add_argument("--no-scan", action="store_true", help="Skip home directory scan for provider configs")
    parser.add_argument("--yes", action="store_true", help="Grant home directory scan permission without prompting")
    parser.add_argument("--no-csv", action="store_true", help="Skip CSV output")
    parser.add_argument("--no-progress", action="store_true", help="Skip TUI progress display")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick preset: decode 200 tokens, skip PP@32k, run providers sequentially",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=common.MAX_TOKENS,
        help=f"Tokens for the sustained decode test (default: {common.MAX_TOKENS})",
    )
    parser.add_argument("--skip-pp32", action="store_true", help="Skip the 32k prefill test")
    parser.add_argument("--sequential", action="store_true", help="Run providers one at a time (avoids GPU contention)")
    parser.add_argument(
        "--keep-loaded",
        action="store_true",
        help="Leave the model loaded after the run (default: unload the model from the provider)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point."""
    args = parse_args(argv)

    # Apply timeout override used by common.stream_once
    common.DEFAULT_TIMEOUT = args.timeout

    # Discover providers
    print("Discovering providers...")
    discovered = discover_providers(ask_permission=not args.yes, no_scan=args.no_scan)

    if not discovered:
        print("No providers discovered. Add endpoints to opencode.jsonc or well-known ports.")
        sys.exit(1)

    # Expand to one target per (provider, model)
    candidates = expand_targets(discovered)

    # Optional model filter (substring, case-insensitive)
    if args.models:
        patterns = [m.strip().lower() for m in args.models.split(",") if m.strip()]
        candidates = [t for t in candidates if any(pat in _target_model(t).lower() for pat in patterns)]
        if not candidates:
            print(f"No models matched: {args.models}")
            sys.exit(1)

    print(f"Found {len(discovered)} provider(s), {len(candidates)} model(s):")
    for p in candidates:
        auth = "bearer" if p.get("api_key") else "no auth"
        print(f"  - {p.get('name', 'unknown')} / {_target_model(p)} ({p.get('url', '')}) [{auth}]")

    # Select providers
    if args.providers:
        names = {n.strip() for n in args.providers.split(",")}
        selected = select_by_names(candidates, names)
        if not selected:
            print(f"No providers matched: {args.providers}")
            sys.exit(1)
    elif args.all:
        selected = candidates
    else:
        print()
        selected = render_tui(candidates, auto_select_seconds=args.auto_select)
        if not selected:
            print("No providers selected. Exiting.")
            sys.exit(0)

    decode_tokens = args.decode_tokens
    include_pp32 = not args.skip_pp32
    sequential = args.sequential
    if args.quick:
        decode_tokens = QUICK_DECODE_TOKENS
        include_pp32 = False
        sequential = True

    unload = not args.keep_loaded
    mode_label = "quick" if args.quick else "full"
    order_label = "sequentially" if sequential else "in parallel"
    unload_label = "unload after run" if unload else "keep loaded"
    print(
        f"\nBenchmarking {len(selected)} provider/model target(s) {order_label} "
        f"({mode_label} mode: decode={decode_tokens} tokens, pp32={'on' if include_pp32 else 'off'}, "
        f"{unload_label})..."
    )
    results, _duration = run_all_parallel(
        selected,
        no_progress=args.no_progress,
        decode_tokens=decode_tokens,
        include_pp32=include_pp32,
        sequential=sequential,
        unload=unload,
    )

    if not results:
        print("No benchmarks completed.", file=sys.stderr)
        sys.exit(1)

    # Format and print table
    print()
    print(format_table(results))
    print()

    # Write CSV
    if not args.no_csv:
        write_csv_rows(results, args.out)
        print(f"Results written to {os.path.expanduser(args.out)}")


if __name__ == "__main__":
    main()
