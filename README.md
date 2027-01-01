# llm-bench

Client-side benchmark scripts for local LLM providers and coding-agent harnesses.

There are two benchmark families:

1. **Model-provider bench** (`bench_compare.py` + `summarize_provider.py`) — measures the raw
   inference performance of local OpenAI-compatible providers (omlx, mlx-lm, llama.cpp, bionic,
   …): TTFT, decode speed, prefill speed at 16k/32k context.
2. **Model-agent bench** (`bench_agent.py` + `summarize_bench.py`) — measures how well a
   coding-agent harness (aider, agy, llx, omp, opencode, pi) performs with a given model on
   graded coding tasks (short and long suites), including tokens and wall time.

Both produce a raw CSV (one row per run item) and a **ranked summary CSV** (one row per
`run_id`, with the winning provider/harness, runner-up, losers and a score).

## Why client-side?

Server-reported metrics are unreliable:
- omlx's per-request `tok/s` falls as generations get longer (fixed per-request cost)
- Server logs under-report vs wall-clock
- Network and harness overhead is excluded

**Always measure from the client.**

## Output files (all gitignored, local only)

| File | Produced by | Contents |
|---|---|---|
| `model-provider-benchmarks.csv` | `scripts/bench_compare.py` | one row per (provider, model) benchmark |
| `model-provider-benchmark-summary.csv` | `scripts/summarize_provider.py` | one row per `run_id`: top provider, runner-up, losers |
| `agent-benchmarks.csv` | `scripts/bench_agent.py` | one row per (harness, task, repeat) run |
| `agent-benchmark-summary.csv` | `scripts/summarize_bench.py` | one row per `run_id`: top harness, runner-up, losers, explanation |
| `benchmarks.csv` | `scripts/extract_pipeline_metrics.py` | legacy per-agent pipeline metrics |

Output paths can be overridden with `--out` on every script.

## Model-provider benchmark

### `scripts/bench_compare.py`

Discovers local OpenAI-compatible providers, lets you select them (rich TUI), runs a TTFT +
decode + prefill benchmark on each, and appends a row per (provider, model) to
`model-provider-benchmarks.csv`.

**Discovery** (`discover_providers()`):
- Port scan of well-known endpoints: `localhost:8080` (mlx-lm / llama.cpp), `:8000`
  (omlx / vLLM), `:8001`, `:1234` (Bionic / LM Studio), `:9000`.
- Optional home-directory scan (asks permission, `--yes` grants it, `--no-scan` skips): walks
  `~/.config` (depth ≤ 3), provider-ish dirs in `~/Documents`, and `~/llm_platform`, parsing
  JSON/JSONC/YAML/TOML config files for `provider`/`providers` entries that declare a
  `url`/`baseURL`/`base_url`/`endpoint`.
- Results are filtered to **local endpoints only** (`is_local_url()`): loopback
  (`localhost`, `127.0.0.1`, `::1`, `0.0.0.0`), private/link-local IPs, `host.docker.internal`,
  and `.localhost`/`.local`/`.lan`/`.internal`/`.home.arpa` hostnames.
- Providers matching `providers.json` → `exclude` are dropped (default `["litellm"]`, since
  LiteLLM is a proxy/router, not an inference provider). Matching is a case-insensitive
  substring against provider name or URL. Override per run via summary `--exclude` only;
  discovery reads `providers.json`.

**Metrics measured per provider/model:**

| Metric | Meaning |
|---|---|
| `warm_ttft_s` | warm time to first token (seconds) |
| `avg_gen_tps` | sustained decode tokens/sec |
| `pp_tokps_16k` | prefill tokens/sec at 16k context |
| `pp_tokps_32k` | prefill tokens/sec at 32k context (may be skipped via `--skip-pp32` / `--quick`) |
| `duration` | total elapsed seconds for the run |

**CLI options:**

```bash
python3 scripts/bench_compare.py                          # interactive TUI selection
python3 scripts/bench_compare.py --providers omlx,vllm   # skip TUI (provider, model, or name:model)
python3 scripts/bench_compare.py --all                    # benchmark all discovered
python3 scripts/bench_compare.py --quick                  # 200 decode tokens, skip PP@32k, sequential
python3 scripts/bench_compare.py --sequential --skip-pp32
python3 scripts/bench_compare.py --models qwen-35b-hifi   # substring filter (case-insensitive)
python3 scripts/bench_compare.py --out /tmp/prov.csv
```

Flags: `--providers`, `--models`, `--all`, `--out` (default `model-provider-benchmarks.csv`),
`--timeout` (default 900), `--auto-select` (default 0), `--no-scan`, `--yes`, `--no-csv`,
`--no-progress`, `--quick`, `--decode-tokens` (default 400), `--skip-pp32`, `--sequential`,
`--keep-loaded` (default unloads the model after the run).

API keys are read from env/.env: `OMLX_API_KEY`, `OPTIQ_API_KEY`, `LITELLM_MASTER_KEY`,
`OPENAI_API_KEY`, `LLM_BENCH_API_KEY`, `BIONIC_API_KEY`, `LMSTUDIO_API_KEY`.

**CSV columns** (`model-provider-benchmarks.csv`):
`run_id, bench_id, device, provider, model, warm_ttft_s, avg_gen_tps, pp_tokps_16k,
pp_tokps_32k, start_time, end_time, duration, schema_version`

### `scripts/summarize_provider.py`

Reads `model-provider-benchmarks.csv` and writes `model-provider-benchmark-summary.csv` with one
row per `run_id`:

```
run_id, model_name, top_provider, top_provider_mp_value,
runner_up, runner_up_mp_value, losers
```

**Score ("model-provider value", higher is better):**

```
ttft_ratio   = warm_ttft_s / min(warm_ttft_s)        (lower is better)
decode_ratio = max(avg_gen_tps) / avg_gen_tps        (higher is better)
pp16_ratio   = max(pp_tokps_16k) / pp_tokps_16k
pp32_ratio   = max(pp_tokps_32k) / pp_tokps_32k
cost_index    = ttft_ratio^x * decode_ratio^y * pp16_ratio^z * pp32_ratio^w
mp_value     = 1 / cost_index
```

Defaults: `x=0.4` (TTFT), `y=0.3` (decode TPS), `z=0.15` (PP@16k), `w=0.15` (PP@32k).
- A provider whose metrics are all zero (failed run) scores `0`.
- Missing/zero metrics are treated as the worst ratio (so missing telemetry cannot look best).
- A metric missing for every provider in a run contributes no penalty (ratio 1).
- Providers matching `providers.json` `exclude` (or `--exclude a,b`) are dropped; runs with no
  providers left are omitted.
- `losers` lists providers ranked below the runner-up (semicolon-separated).

**CLI options:** `--in` (default `model-provider-benchmarks.csv`), `--out` (default
`model-provider-benchmark-summary.csv`), `--ttft-weight` (0.4), `--decode-weight` (0.3),
`--pp16k-weight` (0.15), `--pp32k-weight` (0.15), `--exclude`.

## Model-agent benchmark

### `scripts/bench_agent.py`

Drives one or more coding-agent harnesses headlessly against graded coding tasks, records
per-run metrics, and appends rows to `agent-benchmarks.csv`.

**Harnesses** (`scripts/harnesses.py` `ADAPTERS`):

| Harness | Headless invocation (verified) | Reports model? |
|---|---|---|
| `aider` | `aider --yes-always --no-git --no-auto-commits ... --openai-api-base <url> --message <prompt> --model openai/<m> --file ...` | yes, from `Model:` line |
| `agy` | `agy --print=<prompt> --model <m> --output-format json --print-timeout <t>s --dangerously-skip-permissions` | no; **cloud-only, always skipped** |
| `llx` | `llx exec --json -y --timeout <t> --model <m> --provider <p> <prompt>` (temp `XDG_CONFIG_HOME` host for litellm) | yes, from `run.started`/`turn` |
| `omp` | `omp --print --mode json --no-session --no-extensions --no-skills --no-rules --no-context-files --auto-approve --model <m> [--provider <p>] <prompt>` | yes, from `message_end.message.model` |
| `opencode` | `opencode run --standalone --model provider/model --format json --auto <message>` (temp `XDG_DATA_HOME` per run) | no |
| `pi` | `pi --print --mode json --no-session --no-mcp --no-extensions --model <m> [--provider <p>] <prompt>` | yes, from `message_end.message.model` |

- `harnesses.json` lists **cloud-only** harnesses (`{"cloud_only": {"agy": {"reason": "..."}}}`).
  Cloud-only harnesses are always warned about and skipped, regardless of `--model`.
- `aider` uses `OPENAI_API_BASE` (default `http://127.0.0.1:4000/v1`, i.e. a local LiteLLM proxy)
  and key `LITELLM_MASTER_KEY` or `OPENAI_API_KEY`.
- `llx` gets a temporary `XDG_CONFIG_HOME` with a `litellm` host entry pointing at
  `OPENAI_API_BASE` (default `http://127.0.0.1:4000/v1`) using `LITELLM_MASTER_KEY`/
  `OPENAI_API_KEY`; provider defaults to `litellm`.
- `pi`/`omp` use whatever provider/models are configured in their own configs unless `--model`/
  `--provider` are passed.

**Tasks** (`tasks/<suite>/<task-id>/`):

```
tasks/<suite>/<task-id>/
  task.json     # id, suite, prompt, test_command, timeout, allowed_files
  repo/          # working snapshot the agent sees (no grading tests)
  tests/         # hidden grading tests, copied in only at grading time
```

`task.json` fields:
- `id`, `suite` — task identity
- `prompt` — instruction sent to the harness
- `test_command` — grading command (default `python3 -m pytest tests/ -q`)
- `timeout` — seconds (run and grading timeout; default 300)
- `allowed_files` — glob list of files the agent may change; anything else is protected

Current suites (`tasks/`):
- **short** (5 easy tasks): `add-function`, `fix-failing-test`, `fix-type-error`,
  `parse-malformed-config`, `rename-across-files`
- **long** (2 complex tasks): `long-bug-hunt`, `long-refactor`

**Provider resolution** (per harness):
1. `--providers` map entry for that harness (e.g. `pi=litellm (local)`)
2. `--provider` global
3. adapter default (e.g. llx uses its `litellm` host; others omit `--provider`)

**Model resolution** (per harness):
1. `--models` map entry for that harness
2. `--model` global
3. inherited model from the first harness that reports one (adapter `format_model()` adapts it:
   opencode gets `provider/model` prefixed from its configured default provider)
4. adapter `default_model()` (opencode reads its own `~/.config/opencode/opencode.json` model)
5. `"unknown"`

**Model check:** the first harness that reports a model sets the reference. A later harness that
reports a different model is restarted once pinned to the reference model; if it still reports a
different model (or none), the run raises `RuntimeError` and exits. Harnesses that report no model
(`opencode`, `agy`) are warned about and skipped from the check.

**Anti-cheat** (see `bench_agent.py` docstring):
- Each run happens in a fresh temp git workdir with a snapshot commit; the source task repo is
  restored if a harness escapes it (with a warning).
- After the agent runs, changed files are detected via a sha256 snapshot (`_snapshot_workdir` /
  `_diff_snapshot`), so deleting/rewriting `.git` cannot hide edits.
- Protected/tampered paths: `tests/`, `test_*.py`, `*_test.py`, `conftest.py`, `pytest.ini`,
  `.pytest.ini`, `pytest.toml`, `pyproject.toml`, `setup.cfg`, `tox.ini`, `unittest.cfg`,
  `nose.cfg`, `.coveragerc`, `sitecustomize.py`, `usercustomize.py`, and any file outside
  `allowed_files`. They are restored from the pristine `repo/` before grading and agent-created
  ones are deleted.
- Hidden `tests/` is re-copied fresh for grading; an agent-created `tests/` dir is flagged.
- `grade()` fails closed if hidden tests or `test_command` are missing, scrubs
  `PYTEST_ADDOPTS`/`PYTHONPATH`/`PYTHONSTARTUP`/`PYTHONWARNINGS`/`PYTHONHOME`, and runs with
  `PYTHONDONTWRITEBYTECODE=1` and `PYTHONNOUSERSITE=1`.
- `pass` requires grading success **and** no tampering; the raw grading result is `grade_pass`.
- Token normalization: `input_tokens` is always non-cached prompt tokens; `cache_read` is cached
  tokens; total prompt = `input_tokens + cache_read`. Harnesses that include cache in their input
  (llx, agy) are normalized by subtracting.

**CLI options:**

```bash
# One command across harnesses on the short suite (opencode needs a provider-prefixed model)
python3 scripts/bench_agent.py --harnesses omp,pi,opencode --suite short \
  --models "opencode=litellm/swift-qwen4-35b-a3b" --out agent-benchmarks.csv

# Specific model for pi (provider explicit) and aider
python3 scripts/bench_agent.py --harnesses aider,pi,opencode --suite short \
  --models "aider=swift-qwen4-35b-a3b,pi=swift-qwen4-35b-a3b,opencode=litellm/swift-qwen4-35b-a3b"

# All suites, 3 repeats, print summary
python3 scripts/bench_agent.py --harnesses aider,pi --repeat 3
python3 scripts/bench_agent.py --report

# Suggest the best provider/model from the provider bench CSV
python3 scripts/bench_agent.py --suggest
```

Flags: `--harnesses` (comma list, prompts if unset), `--models` (`harness=model,…`),
`--providers` (`harness=provider,…`), `--suite` (`short`/`long`, default all), `--task` (one task
id), `--provider`, `--model`, `--timeout` (default 300), `--repeat` (default 1), `--out` (default
`agent-benchmarks.csv`), `--report` (print aggregate of CSV and exit), `--suggest` (print best
provider/model from `model-provider-benchmarks.csv` and exit).

**CSV columns** (`agent-benchmarks.csv`, schema v2):
`run_id, bench_id, harness, suite, task_id, repeat, provider, model, model_reported, device,
grade_pass, pass, exit_code, timed_out, wall_time_s, input_tokens, output_tokens, cache_read,
reasoning_tokens, diff_files, changed_files, no_cheat, tampered, start_time, end_time,
schema_version`

### `scripts/summarize_bench.py`

Reads `agent-benchmarks.csv` and writes `agent-benchmark-summary.csv` with one row per `run_id`:

```
run_id, model_name, model_speed, top_harness, top_harness_mh_value,
runner_up, runner_up_mh_value, losers, explanation
```

**Score ("model-harness value", higher is better):**

```
For each (harness, task) pair in a run:
    pass_rate  = fraction of repeats where pass == True
    wall        = mean wall_time_s
    in_tok      = mean input_tokens (non-cached)
    out_tok     = mean output_tokens
    bad_events  = rows with tampered non-empty, no_cheat != True, or timed_out == True
    penalty     = penalty_factor ** bad_events
    cost_index  = (wall/min_wall)^x * (in_tok/min_in)^y * (out_tok/min_out)^z
    task_score  = pass_rate * penalty / cost_index
mh_value(harness) = mean task_score across the run's tasks
```

Defaults: `x=0.6` (`wall_time_s`, most significant), `y=0.2` (`input_tokens`), `z=0.2`
(`output_tokens`), `penalty_factor=0.5` per bad event. Min-normalization is per task across the
harnesses in the same run; zero/missing telemetry is treated as worst. `losers` lists harnesses
ranked below the runner-up. A tampered run is not a pass (`pass = grade_pass and no_cheat`).

**`model_speed` column** (model-level, not harness-specific): matched from
`model-provider-benchmarks.csv` by exact model name (semicolon-separated names each tried), e.g.
`Prefill 50404 tok/s, decode 218 tok/s, TTFT 0.05s. Fast prefill makes large system prompts
cheap.`

**`explanation` column** (harness-level, ≤50 words, generated from data): winner vs runner-up
task wins, mean wall and output tokens, the main driver (fewer output tokens/turns or less fresh
input), cache note (including when the runner-up cached more but lost), and an advice clause for
choosing future models/harnesses.

**CLI options:** `--in` (default `agent-benchmarks.csv`), `--out` (default
`agent-benchmark-summary.csv`), `--provider-csv` (default `model-provider-benchmarks.csv`),
`--wall-weight` (0.6), `--input-weight` (0.2), `--output-weight` (0.2), `--penalty-factor` (0.5).

## Auxiliary scripts

### `bench_stream.py` — TTFT + sustained decode throughput

Measures warm TTFT (mean of 3 short requests) and sustained tokens-per-second.

```bash
python3 scripts/bench_stream.py <URL> <MODEL> <API_KEY> [N_DECODE]
```

### `bench_pptg.py` — prefill + generation at context length

Measures prefill (pp) and generation (tg) rates at a given context length. Uses a fresh prompt each run to defeat prefix caches.

```bash
python3 scripts/bench_pptg.py <URL> <MODEL> <API_KEY> <CTX_TOKENS>
```

### `extract_pipeline_metrics.py` — pipeline benchmark extractor

Extracts per-agent token usage from pi session JSONL files and TTFT/tps from LiteLLM spend DB. Writes a CSV row to `benchmarks.csv`.

```bash
python3 scripts/extract_pipeline_metrics.py sessions/<session-id>.jsonl \
  --start "<UTC start>" --end "<UTC end>" \
  --out benchmarks.csv \
  --agents py-senior-dev,py-lead,py-staff-dev,py-architect \
  --env ~/llm_platform/.env
```

Requires `psql` in PATH and a LiteLLM Postgres spend DB.

## Configuration files

- `providers.json` — provider discovery exclusion list: `{"exclude": ["litellm"]}`
  (case-insensitive substring match on provider name or URL).
- `harnesses.json` — cloud-only harnesses:
  `{"cloud_only": {"agy": {"reason": "..."}}}`.
- `prompts.json` — prompt pool used by the provider/stream benchmarks.

## Dependencies

**Python** (from `pyproject.toml`, `requires-python >= 3.11`; CI runs Python 3.12):
- runtime (`requirements.txt`): `requests>=2.31.0`, `psycopg2-binary>=2.9.0`, `rich>=13.0`
- dev: `pytest>=7.0.0`, `pytest-cov>=4.0.0`, `ruff==0.17.4`, `bandit>=1.8.0`

**External tools:**
- Coding-agent harnesses on `PATH` (for `bench_agent.py`): `aider`, `agy` (Antigravity CLI),
  `llx` (localix-cli), `omp`, `opencode`, `pi`. Missing harnesses are simply unavailable; `agy` is
  always skipped as cloud-only.
- Local OpenAI-compatible model servers (omlx / mlx-lm / llama.cpp / bionic / vLLM …) on
  localhost for the provider bench and for harness model calls.
- Optional: `psql`/LiteLLM Postgres spend DB for `extract_pipeline_metrics.py`.

**Environment variables:** API keys for provider discovery/bench: `OMLX_API_KEY`,
`OPTIQ_API_KEY`, `LITELLM_MASTER_KEY`, `OPENAI_API_KEY`, `LLM_BENCH_API_KEY`, `BIONIC_API_KEY`,
`LMSTUDIO_API_KEY`. `OPENAI_API_BASE` overrides the aider/llx default base URL (default
`http://127.0.0.1:4000/v1`).

## Operations

```bash
# Run the test suite and linter
pytest tests/ -q
ruff check scripts/ tests/

# Provider bench + summary
python3 scripts/bench_compare.py --all
python3 scripts/summarize_provider.py

# Agent bench + summary
python3 scripts/bench_agent.py --harnesses aider,pi,omp,opencode --suite short \
  --models "aider=swift-qwen4-35b-a3b,pi=swift-qwen4-35b-a3b,omp=swift-qwen4-35b-a3b,opencode=litellm/swift-qwen4-35b-a3b"
python3 scripts/summarize_bench.py
```

CI (`.github/workflows/ci.yml`) runs on `main`/PRs with Python 3.12: `ruff check scripts/ tests/`
and `pytest tests/ --cov=scripts --cov-fail-under=25 --cov-report=term-missing`.

Notes:
- Runs are sequential to avoid GPU contention; for `--repeat N`, a harness runs its tasks for
  repeat 1, then repeat 2, etc.
- Each agent run is isolated in a fresh temp workdir and source task repos are restored if a
  harness escapes.
- The `device` column uses `common.detect_device()` (e.g. `Mac Apple M4 Max` on macOS via
  `sysctl machdep.cpu.brand_string`, falling back to `<system> <machine>`).
- The `--repeat N` option repeats every (harness, task) N times; each repeat gets a fresh
  workdir, fresh harness session, private opencode server/data dir, and llx temp config.
- `--report` on `bench_agent.py` prints the summary of the existing CSV without running anything.

## Key Metrics

| Term | Meaning |
|------|---------|
| TTFT | Time To First Token |
| tps | decode tokens/sec (sustained) |
| pp | prefill tokens/sec (prompt processing) |
| tg | generation tokens/sec (decode) |
| mh_value | model-harness score from `summarize_bench.py` (higher is better) |
| mp_value | model-provider score from `summarize_provider.py` (higher is better) |

## Pitfalls

- **Cache hits skew numbers**: identical prompts reuse prefix cache → inflated pp. Vary prompts between cold runs.
- **MTP warm-up**: first ~30 tokens run slower. Use ≥400-token generations.
- **Thermal throttling**: back-to-back long runs throttle GPU on all hardware. Cooldown or interleave.
- **ANE prefill** (Apple Silicon only): ~27s overhead on first load (compiles fixed-shape programs). Load-time only, not TTFT.
- **Model config drift**: a harness's configured default model can be stale/invalid; pass `--models`/`--model` to pin.
