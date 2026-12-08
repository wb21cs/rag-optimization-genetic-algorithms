# Local inference stack: pin, install, measure

One pinned stack on every machine, and one way to measure it, so a number
from the Windows laptop and a number from the Linux laptop mean the same
thing. Companion to `docs/research/local-runtime-and-free-cloud.md`, which
explains *why* Ollama, *why* these models; this file records *what* is
installed and *what the machines actually did*.

Scope: text generation only. Embeddings, indexing and the RAG pipeline are
measured separately.

## Fleet

| Machine | GPU | Usable for inference | Role |
|---|---|---|---|
| Laptop A | RTX 3050 Ti Laptop, 4 GB | ~4.0 GB, ~30 W cap | GA iteration (1.7B) |
| Laptop B | GTX 1060, **3 GB** | **~1.5 GB for weights+KV** (Ollama reserves the rest) | GA iteration (1.7B + q8_0) |
| Laptop C | Apple M2, **16 GB** unified | ~16 GB shared with CPU | demo (4B, decided in #13) |

The iteration model is the **1.7B** on Windows and Linux: it is the only model
every machine can hold at 4096 ctx, and the GA loop must run the same model
everywhere for its numbers to mean anything. KV dtype is per machine — Linux
fits f16, the 3 GB box needs q8_0 — and that difference has to be stated
wherever the two machines' numbers are compared.

The demo runs on the M2 with the 4B; its rows are recorded below, and #13 fixed
the size.

The 3 GB Windows card is the ceiling, and in practice it is tighter than 3 GB:
Ollama places only ~1.5 GB of weights+KV on it and reserves the rest for the
compute buffer and the desktop. The 4B's weights alone are 2.5 GB, so Linux 4B
rows are capacity evidence for the demo argument, not a training configuration.

## The pin

| Thing | Value |
|---|---|
| Ollama | **v0.40.18** (2026-11-24) |
| Linux archive | `ollama-linux-amd64.tar.zst`, sha256 `b82649006cb5b54ed1237fa2d1a26a7f939a4fd03150033759acbff7ff315adf` |
| Windows installer | `OllamaSetup.exe`, sha256 `ad2bb47aa969b21cf8dd81b2d9f9a6d5030270ed242ef55087118c37c510acc2` |
| macOS archive | `Ollama-darwin.zip`, sha256 `1d990f4a8a76985c9defaa9a6ddd007556d117fd8ed586d7e9cbf25a6e9a4a23` |
| Iteration model (Windows + Linux) | `qwen3:1.7b` → `qwen3:1.7b-q4_K_M` (library digest `8f68893c685c`, 1.4 GB) |
| Demo model (M2) | `qwen3:4b-instruct-2507-q4_K_M` (library digest `0edcdef34593`, 2.5 GB), decided in #13 |
| Context | 4096 tokens, fixed |
| KV cache | f16 unless a row says otherwise |
| Sampling | temperature 0, seed 42, `num_predict` 256 |

Models are pulled **by tag**, not by digest: the research doc flags
`model@sha256:` as documented only in source. The digest each machine gets
back from `/api/tags` is recorded in the row instead. If two machines report
different digests, that is a finding to write down, not a glitch to hide.

Server environment, identical on all machines except `OMP_NUM_THREADS`:

| Variable | Value | Why |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | `1` | one request at a time, so KV cache stays small and numbers are comparable |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | never two models competing for 4 GB |
| `OLLAMA_CONTEXT_LENGTH` | `4096` | matches the per-request `num_ctx` |
| `OLLAMA_KV_CACHE_TYPE` | unset (f16) | set to `q8_0` only via the fallback below |
| `OMP_NUM_THREADS` | physical cores | `lscpu` cores-per-socket × sockets; 8 on Laptop A. Only bites when something spills to CPU, but record it |

## Install

### Laptop A — Linux, RTX 3050 Ti (no sudo)

The tarball installs entirely under `$HOME`. Nothing touches `/usr`.

```bash
mkdir -p ~/.local/opt && cd ~/.local/opt
curl -fL -o ollama-0.40.18.tar.zst \
  https://github.com/ollama/ollama/releases/download/v0.40.18/ollama-linux-amd64.tar.zst
echo "b82649006cb5b54ed1237fa2d1a26a7f939a4fd03150033759acbff7ff315adf  ollama-0.40.18.tar.zst" | sha256sum -c -
mkdir -p ollama-0.40.18
tar --zstd -xf ollama-0.40.18.tar.zst -C ollama-0.40.18
~/.local/opt/ollama-0.40.18/bin/ollama --version
```

`tar --zstd` needs the `zstd` binary; if it is missing, `zstd -dc ollama-0.40.18.tar.zst | tar -x -C ollama-0.40.18`.

Start the server in its own terminal and leave it running:

```bash
export PATH="$HOME/.local/opt/ollama-0.40.18/bin:$PATH"
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096
export OMP_NUM_THREADS=8    # physical cores
ollama serve
```

Then, in a second terminal with the same `PATH`:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3:1.7b
```

Models land in `~/.ollama/models` (~4 GB total).

### Laptop B — Windows, GTX 1060 **3 GB**

Driver must be ≥ 570 on Pascal (it is; confirmed by @sa4fou).

At 3 GB the 4B is at or over the card before KV cache: run the 1.7B as the
machine's model, and run the 4B **once** (`--warm-runs 1`) as evidence that it
spills. Do not spend the full 7-run protocol on a config the card cannot hold;
a heavy spill makes each run minutes long.

On the actual box (i7-6700HQ, 4C/8T): `OMP_NUM_THREADS=4`, not 6. The
installer plus two models is ~5.9 GB, so it went to `E:\` with
`OLLAMA_MODELS=E:\ollama-models`; that path is machine-specific, record it in
the row rather than in this file.

1. Install the pinned build:
   <https://github.com/ollama/ollama/releases/download/v0.40.18/OllamaSetup.exe>
2. **Quit Ollama from the system tray** — otherwise it holds port 11434 with
   default settings and the environment below never reaches the server.
3. From PowerShell, start the server yourself:

```powershell
$env:OLLAMA_NUM_PARALLEL=1; $env:OLLAMA_MAX_LOADED_MODELS=1; $env:OLLAMA_CONTEXT_LENGTH=4096
$env:OMP_NUM_THREADS=4    # physical cores, check Task Manager
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
```

4. In a second PowerShell window:

```powershell
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct-2507-q4_K_M   # evidence only
```

`nvidia-smi` ships in `C:\Windows\System32` and is already on `PATH`, so the
script can sample VRAM without extra setup.

**Cold start is near the bar on this box.** First load from disk after a
reboot took 50.9 s; reloads with a warm page cache take 5–10 s. The measured
rows record the warm-cache case, so treat 50.9 s as the true cold figure.

### Laptop C — Apple M2 (demo machine)

16 GB unified memory shared with the CPU; Ollama runs Metal on M-series, so
there is no `nvidia-smi` and no `OMP_NUM_THREADS`. Residency still comes from
`/api/ps`; VRAM peak/Δ are `n/a` on this machine.

```bash
cd ~/Downloads
curl -fL -o Ollama-darwin.zip \
  https://github.com/ollama/ollama/releases/download/v0.40.18/Ollama-darwin.zip
shasum -a 256 Ollama-darwin.zip
# expect 1d990f4a8a76985c9defaa9a6ddd007556d117fd8ed586d7e9cbf25a6e9a4a23
unzip -q Ollama-darwin.zip -d ~/Applications
xattr -dr com.apple.quarantine ~/Applications/Ollama.app
```

Start the server from the shell with the pinned environment, and keep the
tray app quit so it does not claim port 11434 first:

```bash
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096
~/Applications/Ollama.app/Contents/Resources/ollama serve
```

Then, in a second terminal:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3:1.7b
python3 scripts/measure_stack.py --label "Laptop C - M2 Mac" --out laptop-c.json
```

With 16 GB there is room for larger models than the pin (8B q4_K_M is ~5 GB).
The 4B is the demo model (#13); the 8B row below is the evidence that excluded
it, not a candidate. The demo's latency budget lives under "Demo budget".

The 4B row on this machine is the one that matters for the demo; the 1.7B row
keeps the fleet comparable.

## Measure

```bash
python3 scripts/measure_stack.py --label "Laptop A - Linux RTX 3050 Ti" --out laptop-a.json
```

Windows: `py -3 scripts\measure_stack.py --label "Laptop B - Windows GTX 1060" --out laptop-b.json`.

macOS: `python3 scripts/measure_stack.py --label "Laptop C - M2 Mac" --out laptop-c.json`.

The script prints (a) the machine facts it detected, (b) one markdown table
row per model, (c) fallback commands if a row failed, (d) the full JSON. Paste
all of it into a comment on
[#2](https://github.com/wb21cs/rag-optimization-genetic-algorithms/issues/2);
one person folds the rows into the table below. Do not edit this file from
three branches.

### What the protocol does, and why

* Two fixed prompts, sized to ~512 and ~2450 tokens on the Qwen3 tokenizer.
  The text is identical on every machine, so the same prompt costs the same
  tokens everywhere — that is what makes tok/s comparable.
* Every run gets a **fresh nonce at the front of the prompt**. Ollama caches
  prompt prefixes, so replaying identical bytes turns warm runs into cache
  hits and reports 40,000+ tok/s prefill. The nonce invalidates the cache and
  forces the full prompt to be re-evaluated. A row that still shows a cache
  hit is marked invalid rather than reported.
* Prefill and decode rates come from Ollama's own counters
  (`prompt_eval_count`/`prompt_eval_duration`,
  `eval_count`/`eval_duration`), not from a wall clock.
* Before each model the script **unloads everything and proves the card is
  idle**: `/api/ps` empty and VRAM back within 256 MB of the idle baseline
  measured before any model was loaded. If it cannot get there it aborts —
  a leftover model silently poisons the next model's peak and residency.
* Per model: one cold run at the large prompt (so `load_duration` is real),
  three warm runs at the large prompt, three warm runs at the small one.
  Medians of the warm runs are the reported numbers.
* VRAM is sampled from `nvidia-smi` every 100 ms while runs are in flight.
  Three numbers are reported: idle baseline, absolute peak, and the delta.
* Residency comes from `/api/ps`: `size_vram / size`. Anything below 99% is a
  spill.
* `--stream` reads Ollama's NDJSON instead of one blob and records
  **time-to-first-token** (`ttft_warm_s`, median of warm runs). Off by
  default so existing rows stay comparable; use it for demo candidates,
  where the number the audience feels is how long the answer takes to start,
  not how fast it streams once started. Qwen3-1.7B emits `thinking` tokens
  before `response`; the first of either counts as the first token.

### Verdict bar

| Check | Bar |
|---|---|
| Residency | 100% GPU (≥ 99% `size_vram/size`) |
| Decode | ≥ 15 tok/s |
| Prefill @2048 | ≥ 50 tok/s |
| Cold load | ≤ 60 s |

All four pass → `works`. Anything else → `smoke-only`, with the failing
checks listed. `smoke-only` is a usable result: it says the machine can run
the pipeline but its numbers should not go in the report as representative.

### Demo budget (M2)

Fixed in #13, measured at the demo's worst case (~2.3k prompt tokens: 2000
context + 200 system + 100 question). The prompt caps answers at 3 sentences,
so ~80 output tokens is the realistic case; 256 is the `num_predict` ceiling.

| Check | Bar | 1.7B | 4B | 8B |
|---|---|---|---|---|
| TTFT | ≤ 12 s | 3.9 s | 9.7 s | 24 s |
| One question end-to-end | ≤ 20 s | ~6 s | ~13 s | ~34 s |
| Three questions | ≤ 60 s | ~18 s | ~40 s | ~100 s |

The 4B clears all three with margin; the 8B fails TTFT by 2× and does not
enter the demo. The 1.7B remains the demo-day fallback. TTFT is dominated by
prefill, so a longer prompt eats the margin first.

### Demo timing on the M2 (#24)

Measured 2026-12-08 on Laptop C with the built demo (`ragopt-demo`,
`ragopt-ask`) on the real 512 index, not the estimate above.

| Setting | Value |
|---|---|
| Model | `qwen3:4b-instruct-2507-q4_K_M` (`0edcdef34593`), f16 KV, `num_ctx` 4096 |
| Server | Ollama **0.40.21** (not the 0.40.18 pin), `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_CONTEXT_LENGTH=4096`, on its own port while the tray app stayed open and idle |
| Index | `data/index/512`, **31,925 passages** (M2 corpus build; the Linux reference is 31,939, PostgreSQL 7,108 vs 7,122) |
| Pipeline | `config/pipeline/baseline.toml` on both demo sides (no winner yet): `top_k` 10, `candidate_depth` 100, `alpha` 1.0 |
| Questions | the five in `config/demo/questions.jsonl`, each asked once |

**Cold start** (model unloaded, fresh process): `make demo` reaches the first
streamed token of the hidden warm-up question **20.0 s** after launch (model
load 1.5 s, TTFT 10.3 s) and the page is up at **22.0 s**.

**One question, end to end** (warm process, first time each question is asked):

| Question | Context tokens | Passages used | Retrieval | TTFT | Decode | Total |
|---|---|---|---|---|---|---|
| Python | 1,754 | 6 of 10 | 40 ms | 7.6 s | 27.0 tok/s | 10.9 s |
| Docker | 1,977 | 7 of 10 | 45 ms | 8.7 s | 26.8 tok/s | 12.4 s |
| PostgreSQL | 1,628 | 5 of 10 | 15 ms | 7.1 s | 27.4 tok/s | 9.9 s |
| Git | 1,972 | 6 of 10 | 21 ms | 8.6 s | 27.0 tok/s | 10.7 s |
| Out-of-corpus | 1,881 | 6 of 10 | 18 ms | 8.0 s | 29.7 tok/s | 8.4 s |

Prefill runs at ~250 tok/s, so TTFT tracks the rendered prompt (1.8k–2.1k
tokens). The renderer's 2000-token cap keeps 5–7 of the 10 retrieved passages.
Retrieval is noise next to generation.

**Three-question segment** (Python, Docker, PostgreSQL back to back):
**33.2 s**.

| Check | Bar | Measured |
|---|---|---|
| TTFT | ≤ 12 s | 7.1–8.7 s |
| One question end-to-end | ≤ 20 s (and < 60 s) | 8.4–12.4 s |
| Three questions | ≤ 60 s | 33.2 s |

All three bars pass with margin. Asking the *same* question again in the same
server returns in 0.5–3.9 s because Ollama reuses the cached prompt prefix
(TTFT ~0.1 s); those repeats are not representative and are excluded above.

Before measuring on macOS, the demo and the test suite aborted on the M2:
the torch and faiss-cpu wheels each ship `libomp.dylib`. The fix and the
measured workaround are in `src/ragopt/_faiss.py`.

### Demo on the GA winner (#55)

Measured 2026-12-08 on Laptop C after wiring `config/demo/demo.toml` to the
real baseline and the GA winner. Same model, server settings and index as #24
above.

| Setting | Value |
|---|---|
| Baseline | `config/pipeline/baseline.toml`: `top_k` 10, `candidate_depth` 100, `alpha` 1.0 (precomputed with `make demo-precompute`, no stale warning) |
| Tuned | `config/pipeline/winner.toml`, genome `27fdcd990542` from run `2026-12-08T04-30-46-958461Z` (#43): `top_k` 8, `candidate_depth` 100, `alpha` 0.4012 |

**Cold start**: `make demo` reaches the warm-up's first streamed token
**16.2 s** after launch (model load 0.8 s, TTFT 8.2 s); the page is up right
after.

**One question, end to end** (tuned side, live; first time each question is
asked):

| Question | Context tokens | Retrieval | TTFT | Decode | Total |
|---|---|---|---|---|---|
| Python | 1,877 | 14 ms | 8.0 s | 27.1 tok/s | 11.3 s |
| Docker | 1,859 | 14 ms | 8.0 s | 27.3 tok/s | 11.6 s |
| PostgreSQL | 1,748 | 14 ms | 7.4 s | 27.7 tok/s | 10.7 s |
| Git | 1,914 | 14 ms | 8.2 s | 27.3 tok/s | 10.4 s |
| Out-of-corpus | 1,958 | 14 ms | 8.4 s | 29.5 tok/s | 8.8 s |

**Three-question segment** (Python, Docker, PostgreSQL, sum of first asks):
**33.7 s**. All bars still pass: TTFT 7.4–8.4 s (≤ 12 s), one question
8.8–11.6 s (≤ 20 s, well under the 60 s target of #24), three questions
33.7 s (≤ 60 s). The winner's hybrid retrieval (`alpha` 0.4012) adds no
measurable retrieval time; the out-of-corpus question still refuses.

`ragopt-ask` on the same settings (Docker question, winner): retrieval 21 ms,
TTFT 8.0 s, total 11.7 s, cited answer, no warnings.

**Crash found and fixed while measuring.** The first request segfaulted
inside `faiss.search`: OpenMP's thread count is per thread, so the
single-thread pin set at import only covered the main thread and Gradio's
worker threads searched with 8 threads. `DenseRetriever.search` now re-pins on
the calling thread (`ragopt._faiss.pin_search_thread`). The #24 numbers above
predate this fix; that run did not hit the crash.

### Fallback ladder

Only if a row comes back `smoke-only` because of a spill:

1. **Quantise the KV cache to q8_0.** Restart the server with
   `OLLAMA_FLASH_ATTENTION=1` (KV quantisation needs it) and
   `OLLAMA_KV_CACHE_TYPE=q8_0`, then re-run that model with `--kv q8_0`.
   Keeps the 4B model — the model the report is about.
2. **If q8_0 still spills, try q4_0.** On Laptop A this is the rung that
   actually works (see results). It quarters the KV cache instead of halving
   it, so record the quality caveat next to the row: q4_0 KV degrades
   attention precision, and a number produced with it should not be compared
   against an f16 run without saying so.
3. **Drop to 1.7B on that machine only.** Record it as such. Do not silently
   swap the fleet's model.
4. If neither fits, the machine is a smoke-test box and the weakest
   *working* laptop sets the ceiling — which is a finding the report needs.

## Results

Filled row by row. Numbers are medians of three warm runs at the large
prompt; `Peak` is absolute `nvidia-smi` memory, `Δ` is peak minus that
machine's idle baseline.

| Machine | Model | KV | Prompt tokens | Decode tok/s | Prefill tok/s | Peak VRAM (GB) | Δ VRAM (GB) | Load (s) | Resident | TTFT (s) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Laptop A — Linux, RTX 3050 Ti 4 GB | qwen3:4b-instruct-2507-q4_K_M | f16 | 2449 | 30.0 | 1641 | 2.76 | 2.75 | 3.2 | 87% | n/a | smoke-only |
| Laptop A — Linux, RTX 3050 Ti 4 GB | qwen3:4b-instruct-2507-q4_K_M | q8_0 | 2447 | 38.3 | 1789 | 2.74 | 2.72 | 3.7 | 94% | n/a | smoke-only |
| Laptop A — Linux, RTX 3050 Ti 4 GB | qwen3:4b-instruct-2507-q4_K_M | q4_0 | 2448 | 50.6 | 1983 | 2.70 | 2.68 | 3.4 | 100% | n/a | works |
| Laptop A — Linux, RTX 3050 Ti 4 GB | qwen3:1.7b | f16 | 2450 | 99.8 | 4750 | 1.74 | 1.72 | 2.1 | 100% | n/a | works |
| Laptop B — Windows, GTX 1060 3 GB | qwen3:1.7b | f16 | 2448 | 27.6 | 964 | 1.78 | 1.46 | 5.1 | 77% | n/a | smoke-only |
| Laptop B — Windows, GTX 1060 3 GB | qwen3:1.7b | q8_0 | 2451 | 49.2 | 989 | 1.80 | 1.48 | 7.4 | 100% | n/a | **works** |
| Laptop B — Windows, GTX 1060 3 GB | qwen3:4b-instruct-2507-q4_K_M | f16 | 2448 | 5.2 | 370 | 1.80 | 1.49 | 5.2 | 42% | n/a | smoke-only |
| Laptop B — Windows, GTX 1060 3 GB | qwen3:4b-instruct-2507-q4_K_M | q8_0 | 2447 | 9.2 | 372 | 1.77 | 1.45 | 5.4 | 45% | n/a | smoke-only |
| Laptop B — Windows, GTX 1060 3 GB | qwen3:4b-instruct-2507-q4_K_M | q4_0 | 2447 | 10.1 | 369 | 1.78 | 1.46 | 9.5 | 47% | n/a | smoke-only |
| Laptop C — M2 Mac, 16 GB unified | qwen3:1.7b | f16 | 2449 | 50.3 | 610 | n/a | n/a | 1.5 | 100% | 4.13 | works |
| Laptop C — M2 Mac, 16 GB unified | qwen3:4b-instruct-2507-q4_K_M | f16 | 2448 | 26.6 | 238 | n/a | n/a | 1.8 | 100% | 10.36 | works |
| Laptop C — M2 Mac, 16 GB unified | qwen3:4b-instruct-2507-q4_K_M | q8_0 | 2449 | 23.7 | 232 | n/a | n/a | 2.0 | 100% | 10.61 | works |
| Laptop C — M2 Mac, 16 GB unified | qwen3:4b-instruct-2507-q4_K_M | q4_0 | 2447 | 23.3 | 231 | n/a | n/a | 0.8 | 100% | 10.65 | works |
| Laptop C — M2 Mac, 16 GB unified | qwen3:8b (q4_K_M) | f16 | 2451 | 9.7 | 97 | n/a | n/a | 4.1 | 100% | 25.59 | smoke-only |

### Reading Laptop A

The 4B rows exist to prove a capacity claim, not to configure training: the
fleet iterates on the 1.7B. Idle VRAM is 15 MB, so the card really has ~4.08 GB
free — the research doc's "~3.6 GB usable" guess is a Windows number, not a
Linux one. Even so, the 4B does not fit at f16 KV (87% resident).

* **f16 → q8_0 → q4_0** buys 7, 13, 20 percentage points of residency and
  monotonically more throughput. q8_0, the planned fallback, is *not enough*
  on this card; q4_0 is.
* The 4B at q4_0 KV is the only 4B configuration that clears the bar here,
  and it carries a KV-quality caveat that belongs next to any number taken
  from it.
* **1.7B is clean** in every configuration, at roughly 100 tok/s decode.
  That is the iteration model, and this laptop is fine for it.
* The GPU is capped at ~30 W (1.4 GHz, 47 °C, 98% util during decode), not
  thermally throttled. That cap, not the driver, is what sets these numbers.

Every model loaded in 2–4 s, so cold start is a non-issue on this machine.

### Reading Laptop B

The 3 GB card is the fleet's ceiling, and it is tighter than 3 GB in practice:
Ollama places only **~1.5 GB** of weights+KV there (idle 322 MB, peaks ~1.8 GB
absolute), keeping the rest for compute buffers and the desktop.

* **1.7B at f16 spills** (77% resident, 27.6 tok/s). The same model at **q8_0
  KV is 100% resident and 49.2 tok/s**. B's iteration config is
  `qwen3:1.7b` + `q8_0`, not f16.
* **The 4B is not a KV problem.** f16 → q8_0 → q4_0 moves residency 42 → 45 →
  47% and decode 5.2 → 9.2 → 10.1 tok/s. Its weights alone are 2.5 GB against
  a ~1.5 GB placement budget; no KV dtype closes that gap.
* **Cold start is near the bar**: 50.9 s for the first 1.7B load from disk
  after a reboot, 5–10 s on later loads. Rows record the warm-cache case.
* KV dtype now differs across the fleet (A: f16, B: q8_0). Same model, same
  context, different KV precision — say so wherever numbers from A and B are
  put side by side.

### Reading Laptop C

MacBook Air M2, 8 cores, **16 GB** unified (not 12 GB as first recorded),
macOS 26.3.1. Measured with `--stream`, so these are the fleet's only TTFT
numbers. **Ollama 0.40.19, not the 0.40.18 pin**: one patch release off;
impact on throughput not checked. Peak/Δ VRAM are `n/a` (no `nvidia-smi`);
residency is from `/api/ps`.

* **4B at f16 KV**: 100% resident, 26.6 tok/s decode, 238 tok/s prefill,
  1.8 s load. It is the only machine in the fleet that runs the 4B without KV
  quantisation.
* **TTFT**: ~10.4 s on the ~2.4k-token prompt for the 4B, 4.1 s for the
  1.7B. No bar is defined for it.
* **KV quantisation**: with Flash Attention, q8_0 and q4_0 run the 4B slightly
  *slower* than f16 (23.7 / 23.3 tok/s vs 26.6). Nothing spills on 16 GB.
* **8B**: 5.08 GB, 100% resident, 9.7 tok/s decode (below the ≥ 15 bar) and
  ~25.6 s TTFT; excluded from the demo in #13 (24 s TTFT against a 12 s
  budget). The script's "spilled at f16 KV" fallback hint is generic and does
  not apply here (nothing spilled).
* **MLX (off-protocol, for reference only).** `mlx-lm` 0.32.2 with
  `mlx-community/Qwen3-4B-Instruct-2507-4bit`, same prompts, chat template,
  `num_predict` and greedy decoding: decode 27.8–30.3 tok/s (+10–15%), but
  prefill 152–194 tok/s and TTFT 12.6–16.1 s (slower than Ollama on both).
  Different 4-bit format from Q4_K_M, so not a like-for-like row.
* Digests: `qwen3:1.7b` `8f68893c685c` and the 4B `0edcdef34593` match the
  pin; `qwen3:8b` is `500a1f067a9f…` (not pinned).
* A rerun of the 4B at f16 gave 25.4 tok/s / 235 tok/s / 10.5 s TTFT, so the
  Ollama numbers are stable to within ~5%.

### Environment actually recorded

Per machine, from the script's JSON (`machine` block):

* Ollama version, OS, CPU, physical/logical cores, RAM
* GPU name, driver version, total VRAM
* `/api/tags` digest for each model
* the five environment variables above

A row is only reproducible if that block is in the issue comment with it.

## Known unknowns

* **Mac GPU path.** Confirmed M2 (Metal, 16 GB unified), not an Intel Mac, so
  it is the fastest machine in the fleet and the demo host. Peak/Δ VRAM are
  `n/a` there — unified memory has no separate card to sample.
* **Demo size.** Iteration is fixed at the 1.7B; the M2 demo runs the 4B
  (#13). The 8B was measured, fails the demo TTFT budget by 2×, and is
  excluded; the 1.7B is the demo-day fallback.
* **Fleet ceiling.** The 3 GB Windows box holds the 1.7B and nothing larger at
  4096 ctx. That is now a design constraint, not an open question.
* **Windows VRAM overhead.** Measured: 322 MB idle, ~1.5 GB available for
  weights+KV. The delta column is what to compare across machines; the
  absolute peak is what to compare against the card.
* **Cross-machine KV dtype.** A runs f16, B runs q8_0, because B spills
  otherwise. Same model and context, different KV precision. Fine for
  within-machine baseline-vs-tuned comparisons; not fine to pool A and B
  numbers without saying so. The evaluation protocol (#10) is where this gets
  settled.
* **q4_0 KV quality.** It is the rung that fits on Laptop A, but it changes
  attention precision. No accuracy measurement exists yet, so treat a q4_0
  row as a throughput/feasibility result, not a quality-comparable one.
* **Digest pinning by reference.** Pulling `@sha256:` is untested in the user
  docs; hence tag-pull + recorded digest rather than a digest pull.
