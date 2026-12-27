<div align="center">

# 🧭 Astrolabe

**Precision benchmarking, API validation, and real-time hardware telemetry observatory for [NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Helios + Orbit).**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-f5c242?style=for-the-badge)](LICENSE)
[![Built with Rust](https://img.shields.io/badge/Rust-2024_Edition-38bdf8?style=for-the-badge&logo=rust&logoColor=white)](Cargo.toml)
[![Platforms](https://img.shields.io/badge/Linux_x86__64_%7C_ARM64_%7C_macOS-34d399?style=for-the-badge)](install.sh)

[Quick Install](#-quick-install) · [Screenshots](#-visual-tour) · [Key Features](#-why-astrolabe) · [TUI Hotkeys](#-tui-controls) · [CLI Usage](#-cli-reference) · [Remote SSH & Orbit Telemetry](#-hardware-telemetry-local-ssh--orbit)

---

![Astrolabe Overview Observatory](docs/screenshots/overview.png)

</div>

---

## ⚡ Quick Install

### One-line install (`curl | bash`)

Installs a prebuilt binary from GitHub Releases when available for your platform (`linux-x86_64`, `linux-aarch64` / DGX Spark, `darwin-aarch64`), or automatically falls back to building from source with Cargo:

```bash
curl -fsSL https://raw.githubusercontent.com/original-el8/astrolabe/main/install.sh | bash
```

<details>
<summary>Installer options & alternative install methods</summary>

```bash
# Install to a custom directory (default: ~/.local/bin)
ASTROLABE_INSTALL_DIR=/usr/local/bin curl -fsSL https://raw.githubusercontent.com/original-el8/astrolabe/main/install.sh | bash

# Force building from source
ASTROLABE_FROM_SOURCE=1 curl -fsSL https://raw.githubusercontent.com/original-el8/astrolabe/main/install.sh | bash

# Or install directly via Cargo
cargo install --git https://github.com/original-el8/astrolabe.git

# Or build locally
git clone https://github.com/original-el8/astrolabe.git
cd astrolabe
cargo build --release
install -m 755 target/release/astrolabe ~/.local/bin/astrolabe
```

</details>

### First Launch

Start Hyperflare (`flare serve ...`), then run:

```bash
astrolabe
```

Astrolabe automatically discovers local Flare processes, LAN mDNS gateways (`_ai-gateway._tcp.local.`), and Orbit clusters — no URL required. Press **`r`** to run all suites (or **`s`** / **`p`** / **`e`** / **`m`** for an individual suite), and **`y`** anytime to copy a Discord-ready summary card.

---

## 📸 Visual Tour

### 4-Domain Decode Sweep & Live Concurrency Scaling Curve (`4:Decode`)

Benchmarks **Prose**, **STEM**, **Business**, and **Coding** from `C=1` through `C=16` with live dual waveforms (`tok/s` + raw `steps/s`), side-by-side `AGG:OVL` / `AGG:SUS` and `PER-REQ` columns, content-only (`ANS` / `ANS 1s`) rates excluding `<think>` tokens, `★` peak crowns, and a live concurrency scaling bar chart.

![Astrolabe Decode Tab](docs/screenshots/decode.png)

### Cold-Prefill Sweep, Prefix-Cache & Deep-Context Decode (`3:Prefill`)

Tests powers of 2 (`512` → `128K`, auto-clamped to `max_model_len`), exact Helios `prefill_chunk_size ± 1` and KV `page_tokens ± 1` boundaries, and seeded random prompt lengths — calibrated with `/v1/messages/count_tokens`, **verified genuinely cold** via Helios `Δreused_tokens == 0`, followed by warm prefix-cache speedup + multi-turn branching and deep-context decode degradation.

![Astrolabe Prefill Tab](docs/screenshots/prefill.png)

### Multi-GPU Local, Remote SSH & Orbit Hardware Observatory (`6:Topology`)

Tracks per-GPU utilization, memory (with `/proc/meminfo` fallback for unified-memory GB10 / DGX Spark), temperature, SM clocks, power draw, active throttle limiters (`PWR-CAP` vs `THERMAL`), and live Helios KV page pool utilization across local NVML, remote SSH (`ssh-nvml`), and multi-host Orbit clusters.

![Astrolabe Topology Tab](docs/screenshots/topology.png)

### One-Key Discord Benchmark Card (`y`)

Press **`y`** in the TUI (or run `astrolabe discord report.json --copy`) to copy a tight, mobile-friendly Discord summary card via `wl-copy` / `xclip` / `xsel` / `pbcopy` / OSC-52 — with an instant scrollable preview modal right inside the TUI.

![Astrolabe Discord Summary Modal](docs/screenshots/discord-modal.png)

---

## ✨ Why Astrolabe?

Standard LLM benchmark scripts often get fooled by silent prefix-cache hits, cold GPU clocks, `<think>` token inflation, or speculative-decoding bursts. Astrolabe talks directly to Helios internals to keep every number honest:

- **🔍 Zero-Config 4-Layer Discovery**:
  1. **mDNS / DNS-SD** (`_ai-gateway._tcp.local.`) — finds LAN Flare instances, protocols, auth flags, and per-start run IDs.
  2. **Linux `/proc` + `/proc/net/tcp{,6}`** — catches loopback (`127.0.0.1`) and `--no-advertise` servers + maps PID & `CUDA_VISIBLE_DEVICES`.
  3. **Orbit v6 Encrypted Controller** (`~/.config/flare/orbit.toml`) — discovers multi-host clusters and exact `group → rank → GPU` ownership.
  4. **Instant Loopback Fallback & `--url`** — guarantees local Flare on `:8000` / `:8080` / `:30000` is never missed.
- **🖥️ Isolated Per-Server Views**: Switch between multiple discovered local and remote Flare servers anytime with **`[`** / **`]`** — each server keeps its own results, waveforms, logs, and live hardware telemetry.
- **🔥 Honest Cold-Prefill Verification**: Injects a fresh OS-random `run_nonce` at character 0 on every execution so re-running with `--seed 42` never hits GPU or Selene host prefix caches, and cross-checks every point against Helios `/metrics` (`Δreused_tokens == 0`).
- **⚙️ Raw Forward Cadence Independent of MTP**: Snapshots Helios `GET /metrics?format=json` to separate raw `verify_steps/s` and live **effective weight bandwidth (`GB/s`)** from MTP acceptance % and `tokens/verify_step`.
- **🧠 Smart Thinking-Model Handling**: Automatically detects reasoning models during warm-up and caps `<think>` at 64 tokens (`thinking_token_budget: 64`) so decode suites measure real Prose/STEM/Business/Coding output rather than 100% hidden reasoning — toggleable live with **`t`** (`auto64` → `uncap` → `no-think`).
- **📊 Two Decode Aggregate Window Modes (`a` toggle)**: Every decode cell stores **both** metrics so you can switch retroactively without re-running:
  - **`AGG:OVL` (default)** — strict full-`C` steady-state overlap window `(max_ttft, earliest_finish]` where all `C` streams decode simultaneously (immune to prefill ramp-up and early-EOS stragglers).
  - **`AGG:SUS`** — full batch decode span `[median_ttft, last_token]` (includes straggler tails and aligns closely with Helios `verify_steps/s × tokens/step`).
- **♨️ Dedicated 2-Stage Decode Warm-Up**: Automatically primes the HTTP keep-alive socket pool, multi-slot batch paths, GPU P0 boost clocks, and C1 CUDA graphs before the first timed decode cell (`Prose @ C1`).
- **🧪 Full Multi-API Smoke Validation**: Validates `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (+ `count_tokens`), `/v1/responses`, multi-turn tool calls, strict JSON Schema structured outputs, stop sequences, greedy C1-vs-batched determinism & logprobs, mid-stream cancel + KV page recovery, and vision image inputs.
- **🔁 Replayable Mixed Traffic & A/B Compare**: Save seeded multi-user workloads to deterministic JSONL traces (`--save-trace` / `--replay-trace`), track ITL stall spikes (`p95`/`p99`/`max`) and KV backpressure, and diff two runs with methodology & throttle parity checks (`astrolabe compare` or `7:Compare`).

---

## ⌨️ TUI Controls

| Key | Action |
| :--- | :--- |
| **`1`–`9`**, **`←`/`→`**, **`Tab`** | Switch between Overview, Smoke, Prefill, Decode, Mixed, Topology, Compare, Tetris, and Evals tabs |
| **`[`** / **`]`** (or **`↑`/`↓`** on Overview) | Switch between discovered Flare servers (each keeps isolated live stats & results) |
| **`+`** | Add & save a remote server URL (e.g. `gracie:8000` → `~/.config/astrolabe/servers.txt`) |
| **`↑`** / **`↓`** (on Smoke / Prefill / Decode) | Scroll tables manually (returns to live auto-tail at the bottom) |
| **`r`** | Run **all** suites (`Smoke → Prefill → Decode → Mixed`) on the selected server |
| **`s`** / **`p`** / **`e`** / **`m`** / **`g`** | Run an individual suite: **S**moke, **P**refill, D**e**code, **M**ixed, or **g** (unbounded **Tetris**) |
| **`v`** | Open the opt-in **Evals & SpecDec Launcher** (`hotel`, `estonia`, `estonia-long`, `lavd`, `needle-checksum`, `tool-eval-bench`, `speed-bench`, `speed-bench-throughput`) |
| **`o`** | Open the generated Tetris HTML5 game straight in your browser |
| **`k`** | Cycle benchmark profile (`Quick` → `C1` → `Standard` → `Full`) |
| **`t`** | Cycle thinking mode (`auto64` → `uncap` → `no-think`) |
| **`a`** | Live-toggle aggregate decode window (`AGG:OVL` overlap ↔ `AGG:SUS` sustained) |
| **`d`** | Rescan local / mDNS / Orbit / SSH Flare endpoints |
| **`u`** | Check GitHub Releases, self-update in place, and hot-reload the TUI |
| **`y`** | Copy Discord-ready summary card to clipboard & open preview modal |
| **`w`** | Export full JSON report for the selected server |
| **`c`** | Cancel the active run gracefully (preserving partial results) |
| **`q`** / **`Ctrl+C`** | Quit |

---

## 🛠️ Hardware Telemetry (Local, SSH & Orbit)

| Target Type | Mode Badge | How It Works |
| :--- | :--- | :--- |
| **Local Server** (`127.0.0.1` / same host) | `[local-nvml]` · `[local-amd]` · `[local-hybrid]` | Queries `libnvidia-ml.so.1` via `libloading` and/or Linux `amdgpu` sysfs (`/sys/class/drm/card*/device`) with per-PID compute/DRM `renderD*` attribution (`/dev/kfd` falls back to all AMD cards) and `/proc/meminfo` unified-memory support (GB10 / DGX Spark, Strix Halo APUs) — no `rocm-smi`/`amd-smi` required. |
| **Remote Standalone** (LAN mDNS or `--url`) | `[ssh-nvml]` · `[ssh-amd]` · `[ssh-hybrid]` | Automatically probes SSH (`BatchMode=yes`, `ConnectTimeout=2`, OpenSSH `ControlMaster` multiplexing) using mDNS short hostname (matching `~/.ssh/config`) then host/IP, running `nvidia-smi` + `amdgpu` sysfs in a single POSIX `sh` roundtrip per poll. |
| **Orbit Cluster** (`~/.config/flare/orbit.toml`) | `[orbit]` | Queries the Orbit v6 encrypted controller for multi-host topology and exact `group → rank → GPU` telemetry. |
| **Remote HTTP-only** (no SSH / no Orbit) | `[remote-http-only]` | Still displays full live engine `/metrics` (KV pool/usage, `steps/s`, `MTP%`, `tok/step`). |

Customize SSH telemetry anytime:

```bash
# Override SSH host or ~/.ssh/config alias for a remote server
astrolabe --url http://192.168.1.42:8000 --ssh-host titan

# Poll multiple remote hosts concurrently (comma-separated)
astrolabe --url http://node0:8080 --ssh-host node0,node1

# Apply a specific SSH username when auto-probing discovered LAN hosts
astrolabe --ssh-user ubuntu

# Disable automatic SSH probing
astrolabe --no-ssh-telemetry
```

### Other Supported Engines (`llama.cpp` & `gufo`)

Astrolabe is built primarily for Hyperflare/Helios, but also detects and benchmarks **`llama.cpp`** (`llama-server`) and **`gufo`** (`gufo serve`) out of the box:

- **Auto-discovery & Detection**: Discovers local `llama-server` and `gufo serve` processes and identifies the engine from `/v1/models`, `/props` (`n_ctx`, `total_slots`, default temperature, vision modality), and Prometheus `/metrics` (`llamacpp:*` / `gufo_*`). Probes `/health` first (falling back to `/ready` on `404`/`405`) so `gufo` stays gated while loading with zero extra roundtrips on Flare and `llama.cpp`.
- **Token Calibration & Thinking Controls**: Falls back to `POST /apply-template` + `POST /tokenize` (or text-only `POST /tokenize`) when `/v1/messages/count_tokens` is unavailable, and maps thinking controls to engine-appropriate fields (`reasoning_budget_tokens` and `chat_template_kwargs.enable_thinking`).
- **Optional Endpoint Handling**: Gracefully skips unsupported optional APIs (`/v1/messages`, `count_tokens`, `/v1/responses`) on `llama.cpp` smoke runs when they return `404`/`405`/`501`, and rewrites Anthropic events to OpenAI Chat Completions in mixed-traffic runs.

---

## 💻 CLI Reference

Astrolabe works equally well interactively or headlessly in CI/scripts:

```bash
# 1. Launch interactive TUI (default)
astrolabe

# 2. Discover all reachable Flare endpoints & GPU topology
astrolabe discover
astrolabe discover --as-json

# 3. Dedicated C1 deep-decode profile (2025 tokens across all 4 domains)
astrolabe run --profile c1 --suites decode --json c1.json

# 4. Full headless qualification run with JSON report & replayable mixed trace
astrolabe run --profile standard --json baseline.json --save-trace mixed.jsonl

# 5. Replay the exact trace against a new Flare build & A/B diff with parity checks
astrolabe run --profile standard --replay-trace mixed.jsonl --json candidate.json
astrolabe compare baseline.json candidate.json

# 6. Load a baseline into the interactive TUI for live A/B comparison (Tab 7)
astrolabe tui --baseline baseline.json

# 7. Format any saved JSON report for Discord (and copy straight to clipboard)
astrolabe discord baseline.json --copy
astrolabe discord baseline.json --agg-mode sustained

# 8. Run the unbounded one-shot Tetris visuals + Web Audio benchmark (saves playable HTML)
astrolabe run --suites tetris

# 9. Run opt-in consistency, reasoning, and tool-calling eval profiles (never part of default run)
astrolabe run --suites hotel,lavd --eval-runs 10
astrolabe run --suites estonia,estonia-long,needle-checksum
astrolabe run --suites tool-eval --tool-eval-parallel 4

# 10. Run NVIDIA SPEED-Bench speculative decoding profiles (Qualitative 11-domain τ & Throughput ISL×entropy)
astrolabe run --suites speed-bench --speed-bench-per-category 5
astrolabe run --suites speed-bench-throughput --speed-bench-isls 1k,8k,32k

# 11. Self-update to the latest GitHub Release
astrolabe update
```

### Opt-In Evaluation Profiles (from `local-inference-lab/llm-inference-bench`)

None of these run under default `--suites all`; invoke them explicitly via `--suites` or press **`v`** in the TUI:

| Suite (`--suites`) | Aliases | Default Runs / C | What It Tests |
| :--- | :--- | :---: | :--- |
| **`hotel`** | `hotel-lights`, `lights` | `30` @ `C30` | 100-room RGB cycling lights + cat puzzle (strict numeric scorer, expected `48`, unbounded). |
| **`estonia`** | `estonia-v2` | `30` @ `C30` | ~700K-char long-context vendor-chain task with 1-tok prefix-cache scout (`Estonia` vs `Latvia` decoy / `not_stated` / `truncated`). |
| **`estonia-long`** | — | `30` @ `C30` | Same embedded Estonia packet wrapped with high-reasoning-effort instructions. |
| **`lavd`** | `lavd-test`, `ledger-lavd` | `10` @ `C10` | 167-row CSV ticket ledger consistency & AM/PM fix test (`72, 46.0` ± `4`, unbounded). |
| **`needle-checksum`** | `needle`, `checksum` | `500` @ `C8` | 8K-token synthetic `REC` dataset hiding `ALPHA`/`BETA`/`GAMMA` submitted via `submit_context_check` tool call (`3332` vs `3330` near-miss numerical canary). |
| **`tool-eval`** | `tool-eval-bench` | 92 scenarios @ `P4` | Runs `SeraphimSerapis/tool-eval-bench` (pinned commit, Hard Mode leaderboard settings, auto-cached venv) and parses score, rating, categories, Hard Mode capabilities & safety warnings. |
| **`speed-bench`** | `speedbench`, `speed-qual` | 11 domains (profile-scaled / 880 full) | **NVIDIA SPEED-Bench Qualitative**: multi-turn prompts across 11 domains measuring per-domain & macro Mean Acceptance Length `τ` (`tok/verify_step`), MTP%, decode tok/s, and raw `steps/s`. |
| **`speed-bench-throughput`** | `speed-tp` | `1K`–`100K` × 3 entropies × `C` | **NVIDIA SPEED-Bench Throughput**: ISL buckets (`1k,2k,8k,16k,32k,100k`, auto-clamped to `max_model_len`) × `low_entropy`/`mixed`/`high_entropy` × concurrency sweep (`AGG:OVL`/`AGG:SUS`, `τ`, MTP%, ITL). |

Override any profile's run count, concurrency, or cap with `--eval-runs N`, `--eval-concurrency C`, and `--eval-max-tokens M` (or `--tool-eval-parallel`, `--tool-eval-args`, `--tool-eval-bin`). For NVIDIA SPEED-Bench, data is never bundled (per NVIDIA Evaluation Dataset License) — Astrolabe auto-prepares and caches `nvidia/SPEED-Bench` in `~/.cache/astrolabe/speed-bench/` on first run (or pass `--speed-bench-data <PATH>`); customize with `--speed-bench-per-category N` (`0` = all 880), `--speed-bench-categories`, `--speed-bench-isls`, `--speed-bench-entropies`, `--speed-bench-max-tokens`, and `--speed-bench-skip-gated`.

### Profiles

| Profile | Max Prefill | C1 Decode | Batched Decode (`C>1`) | Concurrency Sweep |
| :--- | :---: | :---: | :---: | :--- |
| **`quick`** | `8K` | `777` tok | `257` tok | `1, 2, 4` |
| **`c1`** | `32K` | `2025` tok | — | `1` |
| **`standard`** *(default)* | `64K` | `2025` tok | `777` tok | `1, 2, 4, 8, 16` |
| **`full`** | `128K` | `2025` tok | `777` tok | `1, 2, 3, 4, 6, 8, 12, 16, 24, 32` *(clamped to server `max_concurrency`)* |

---

## 📋 Sample Discord Paste

```markdown
## 🧭 Astrolabe  ·  `Inkling-2-Mini`
> **NVIDIA RTX Spark N1X** `gb10` — `48W` avg / `60W` pk · `69°C` · `2340 MHz`
-# `Standard` · seed `42` · think `auto64` · agg `ovl` · chunk `8192` · ctx `1024K`

**Smoke** `15/15 ✓`  ·  **Prefill** `4,671 t/s`  ·  **C1** `59.4` *(74.2 pk)*  ·  **C8** `256.2` *(318.4 pk)*
```text
PREFILL · 2^n cold
────────────────────────────────────────────
Len      TTFT       t/s   Rel     Ndl
512     128ms     4,218  ━━━━━─   ✓
1K      234ms     4,496  ━━━━━━   ✓
2K      448ms     4,634  ━━━━━━   ✓
4K      882ms     4,671★ ━━━━━━   ✓
8K      1.78s     4,602  ━━━━━━   ✓
16K     3.78s     4,342  ━━━━━─   ✓
32K     8.12s     4,040  ━━━━━─   ✓
64K     18.4s     3,561  ━━━━──   ✓
128K    44.8s     2,926  ━━━───   ✓
Warm prefix: 6.42× (8,192 tok · branch ✓)

DECODE · C1 (all domains)
────────────────────────────────────────────
Domain     Tok/s  1s-Pk  Stp/s   MTP    ITL
Prose       51.4   59.1   21.8   48%  134ms
STEM        56.8   68.4   18.4   62%  121ms
Business    53.2   63.0   19.2   55%  129ms
Coding   ★  59.4   74.2   18.9   68%  112ms

DECODE · Scaling (best 1s-pk per C)
────────────────────────────────────────────
C    Best    Agg /Req 1s-Pk  Stp   ITL  Rel
C2   Code  106.8 53.4 132.8 15.8 198ms ━━───
C4   Code  178.4 44.6 219.6 12.1 342ms ━━━──
C8★  Code  256.2 32.0 318.4  9.8 540ms ━━━━━
```
```

---

## 📄 License

Licensed under the [Apache License, Version 2.0](LICENSE).
