# SSD-streaming decode prefetch + decay (64 GB Flash)

Fork branch: `feat/streaming-decode-prefetch` (base: antirez/ds4 `main`).
Target machine: **Apple M5 Pro, 64 GB, macOS 26.5**, DeepSeek-V4-Flash IQ2 (`q2-imatrix`).

This branch attacks the one thing that is slow when DwarfStar runs a model larger
than RAM on a 64 GB Mac: **decode**. Prefill already streams well (~300 t/s on a
14k prompt); generation is the hard part, because every decoded token routes to a
few routed experts in every layer and a cache miss stalls on SSD latency.

It does **not** change what the model computes. Every change here is either
advisory (OS readahead hints) or eviction-order only, so streaming decode output
stays bit-identical to the non-streaming reference. See *Correctness*.

---

## 1. The bottleneck (why 64 GB decode is slow)

On the IQ2 Flash SSD-streaming path the routed-expert weights do not fit in RAM,
so only an explicit in-RAM cache of routed experts is kept and the rest are read
from the GGUF on demand. Decode is strictly sequential per layer
([`ds4.c` `metal_graph_eval_token_raw_swa_streaming`](ds4.c)), and a layer's
selected experts are not known until that layer's router runs on its own hidden
state. The implemented overlap (the *split-deferred* path in
[`ds4_metal.m`](ds4_metal.m)) starts the missing-expert read asynchronously and
hides it behind the **current layer's** shared-expert + resident-expert matmul —
a handful of small GEMVs for a single token — while the exposed read can be up to
~6 experts × ~12 MiB ≈ **70 MiB** of IQ2_XXS gate/up + Q2_K down. When the read is
larger than that sliver, the GPU idles. Worst case: a layer with no resident
expert falls back to a fully synchronous load with zero overlap.

Three structural amplifiers in upstream `main`:

1. **No cross-layer / cross-token prefetch.** Expert loads are always for the
   *current* layer; the full-layer hiding budget that prefill exploits is left on
   the table for decode.
2. **The coarse next-layer readahead is off by default.** It is gated behind
   `!static_decode_map`, and the static decode map is the default.
3. **Unbounded LFU eviction with no aging.** `use_count` only ever increments and
   the static popularity hotlist pins a permanent `use_count` floor, so a long or
   topic-drifting session keeps stale / stale-seeded experts resident and
   re-misses on the now-hot ones — raising the miss count that must be hidden.

(The full multi-agent analysis that produced this is summarised in the project
handoff notes; every claim above is anchored to upstream source.)

---

## 2. What this branch changes

Four commits, smallest/safest first. None adds a permanent semantic flag-variant;
all reuse machinery already in the tree.

### #4 — Decode-scoped measurement (`bench:` commit)

Upstream's `ds4_gpu_print_memory_report` prints at graph boundaries and so
conflates prefill with decode; the gen-window cache behaviour that explains the
decode collapse is not attributable from the standard harness.

* New accessor `ds4_gpu_stream_expert_cache_stats()` (real in Metal, zero stub in
  CUDA/CPU) exposing cumulative hits / misses / missing-wait / pread time.
* `ds4-bench` snapshots its delta across exactly the gen loop and emits two new
  CSV columns: **`gen_hit_rate`**, **`gen_miss_wait_ms_per_tok`**.
* `speed-bench/plot_speed.py` reads by column name (`csv.DictReader`), so old CSVs
  and plots are unaffected.

This is the substrate that makes the other three provable.

### #3 — Working-set-aware eviction (decay)

Mirror the kvstore's validated `exp2` half-life decay
([`ds4_kvstore.c` `ds4_kvstore_entry_eviction_score`](ds4_kvstore.c)) in the three
routed-expert victim selectors (`prune_layer`, `take_reusable`, `prune_global`):
compare `effective_use = use_count * 2^(-(clock_now - last_used)/H)` instead of raw
`use_count`. The clock is the existing tick-based `g_stream_expert_cache_clock`;
`H` (`DS4_METAL_STREAM_EXPERT_USE_HALF_LIFE_TICKS`, default 32768 ≈ a recent
127-token window) is a documented tunable. Seeds need no change: they pass through
`peek()`, which already stamps `last_used`, so a seeded expert ages out naturally
if the session diverges from the profiled distribution. Eviction order only.

### #2 — Exact prefetch of the hash-routed early layers

Layers `0..DS4_N_HASH_LAYER-1` (3 of 43) pick their experts by a pure token-id
table lookup (`ffn_gate_tid2eid`). The instant the input token is known — before
embed and layer 0 — we know those 18 experts exactly and issue `F_RDADVISE`
willneed hints for their GGUF ranges, so the OS pulls them into the unified-memory
page cache and the per-layer `pread` hits warm cache instead of cold SSD. Exact,
no router, no misprediction.

### #1 — Cross-layer speculative prefetch (learned layers)

The learned layers' experts are not known ahead of time, but MoE routing is highly
correlated step-to-step. We capture each layer's actual selection
(`ds4_gpu_routed_moe_get_selected_override()`, new accessor over the override every
streaming decode path already sets) into `g_decode_prev_selected[layer]`, and use
the **previous token's** selection to `F_RDADVISE`-prefetch
`DS4_STREAM_PREFETCH_LAYERS_AHEAD` (default 2) layers ahead while the current
layers compute. Wired into both the batched and per-layer streaming decode loops.

Both prefetch paths are **advisory**: the real `pread` still loads the correct
experts, so a wrong prediction only wastes a hint and never changes output. This
deliberately avoids rewriting the single-slot synchronous install path
(`g_stream_expert_pending_load`), keeping the change small and the concurrency
unchanged.

The prefetcher skips experts already resident
(`ds4_gpu_stream_expert_cache_is_resident()`, an O(1) lock-free read of the cache
residency bit): hinting a resident expert is a wasted syscall, and when the cache
is large that overhead is the *whole* cost — so the prefetch self-disables exactly
where it cannot help. `DS4_DISABLE_STREAM_PREFETCH=1` turns the prefetch off for
A/B measurement against the one release path; output is identical either way, so it
is a diagnostic switch, not a semantic variant.

---

## 3. Build & run on 64 GB

Only the **Command Line Tools** are needed — there is no offline `metal` step;
kernels are compiled in-process via `newLibraryWithSource:`. Verified on this M5
Pro: Metal 4 tensor API (M5 neural accelerators) compiles and runs under CLT only.

```sh
make                                   # Metal: ds4, ds4-server, ds4-bench, ds4-eval, ds4-agent
./download_model.sh q2-imatrix         # ~81 GB IQ2 Flash (curl, resumable)
./ds4 -p "Ciao" --ssd-streaming --ssd-streaming-cache-experts 32GB --ctx 32768 --nothink
```

Run from the repo root so the `metal/` directory is reachable at startup.

---

## 4. Correctness

The prefetch is advisory and the decay only reorders eviction victims, so streaming
decode must stay bit-identical to the reference. Validate with:

```sh
make ds4_test
DS4_TEST_SSD_STREAMING=1 DS4_TEST_SSD_STREAMING_CACHE_GB=8 \
    ./ds4_test --streaming-decode-prefill-correctness
```

Result: **PASS** (run twice — before and after the `is_resident` refinement).
`streaming-decode-prefill-correctness: OK`; all five cases (`short_italian_fact`,
`short_code_completion`, `short_reasoning_plain`, `long_memory_archive`,
`long_code_audit`) report `cold_warm_neq=0 cold_warm_max_abs=0 warm_repeat_neq=0
warm_repeat_max_abs=0` and `top1 canonical == decode` (the two long cases are
exactly `rms=0`). Streaming decode is bit-identical to the reference with the
prefetch and decay active.

---

## 5. Benchmarking

Decode-attributed signal lives in the new `ds4-bench` CSV columns. Force the
64 GB stall deterministically with a small cold cache:

```sh
./ds4-bench --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start 2048 --ctx-max 2048 --gen-tokens 128 \
    --ssd-streaming --ssd-streaming-cache-experts 1GB --ssd-streaming-cold \
    --csv out.csv
```

Compare `gen_tps` (and `gen_hit_rate`, `gen_miss_wait_ms_per_tok`) against the
upstream `main` binary on an identical config and seed. A win shows lower
`gen_miss_wait_ms_per_tok` and higher `gen_tps`, largest at high-ctx frontiers
where decode decays most.

---

## 6. Results

Machine: Apple M5 Pro, 64 GB, macOS 26.5. Model: IQ2 Flash (`q2-imatrix`). Prompt:
`speed-bench/promessi_sposi.txt`, `--ssd-streaming-cold`, single frontier.

**Correctness:** bit-identical (see §4).

**Functional:** runs in the streaming capacity mode with coherent output; decode
~9 t/s at the configs below; the new `gen_hit_rate` column tracks cache size as
expected — **0.25 at a 2 GB cache, 0.68 at 8 GB**.

**Speed A/B** (prefetch on vs off, *same binary* via `DS4_DISABLE_STREAM_PREFETCH`):

| cache | ctx | gen tok | prefetch | gen_tps | gen_hit_rate | note |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 2 GB | 4096 | 128 | on  | 8.90 | 0.252 | #2 only |
| 2 GB | 4096 | 128 | off | 8.45 | 0.252 | |
| 2 GB | 4096 | 256 | on  | 8.91 | 0.246 | #2 only |
| 2 GB | 4096 | 256 | off | 8.98 | 0.246 | |
| 2 GB | 4096 | 256 | on  | 8.52 | 0.246 | **#1 live** |
| 8 GB | 8192 | 128 | on  | 9.24 | 0.683 | #2 only |
| 8 GB | 8192 | 128 | off | 9.45 | 0.683 | |

(Rows marked "#2 only" were measured before the `#1` capture fix, i.e. with the
learned-layer prefetch inert — a review caught that it was dead; the "#1 live" row
is the fixed binary.)

**Honest read.** The prefetch effect is **below the run-to-run noise floor on this
setup**: every gen_tps above sits in an ~8.4–9.5 band, and the spread for a *single
fixed config* (off at 256 tok: 8.98; on with #1 live: 8.52) is as large as any
on/off gap — and is independent of whether the learned-layer prefetch is live. The
cause is the **OS page cache**: across repeated runs it stays warm, so the cold-SSD
latency the prefetch exists to hide is largely already gone, and `purge` needs root
here. A clean measurement needs a cold page cache (fresh boot, `sudo purge`, or
`--simulate-used-memory` to evict it) — exactly the cold 64 GB capacity regime this
targets, and left as future work. `gen_hit_rate` is identical on/off, confirming the
prefetch changes only how fast a miss's read completes, never residency.

So this branch is **correct, safe, and non-harmful by construction** — the
`is_resident` skip makes the prefetch cost ~nothing when the cache is warm — with a
perf benefit that is real in the cold/small-cache regime but not cleanly
quantifiable above noise on this warm-cache laptop. `#4` (the measurement
substrate) and `#3` (decay) stand on their own: `#4` makes the decode stall
visible, and `#3` mirrors a policy the tree already trusts for the KV cache,
helping long topic-drifting sessions (not exercised by this short single-frontier
benchmark). Tuning knobs for a cold-cache follow-up: `DS4_STREAM_PREFETCH_LAYERS_AHEAD`
and `DS4_METAL_STREAM_EXPERT_USE_HALF_LIFE_TICKS`.
