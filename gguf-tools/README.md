# DS4 GGUF Tools

This directory contains the offline tools used to build and evaluate DeepSeek
V4 Flash GGUF files for `ds4`.

The important pieces are:

- `deepseek4-quantize.c`: C HF-safetensors to GGUF quantizer.
- `quants.[ch]`: the deliberately small local quantization implementation used
  by the quantizer.  It implements the DS4 output formats we actually ship:
  `q8_0`, `q4_K`, `q2_K`, and `iq2_xxs`.
- `imatrix/`: dataset and instructions for collecting routed-MoE activation
  importance with `ds4`.
- `quality-testing/`: prompts and scripts used to compare local GGUF variants
  against official DeepSeek V4 Flash continuations.

## Build

```sh
make -C gguf-tools
```

The quantizer is plain C and does not link GGML.  GGUF metadata handling,
safetensors loading, FP4/FP8 dequantization, and the quantizers used by our Q2
and Q4 recipes live in this directory.

## GLM-DSA Feasibility Planning

`glm_dsa_plan.py` is a read-only inspector for GLM-DSA experiments.  It does not
load model tensors or run inference; it reads a Hugging Face `config.json`, an
optional `model.safetensors.index.json`, and an optional GGUF metadata shard, then
prints the memory and shape constraints that a ds4 port would need to satisfy.

Example using local files:

```sh
python3 gguf-tools/glm_dsa_plan.py \
  --config /tmp/glm52_config.json \
  --index /tmp/glm52_model.safetensors.index.json \
  --gguf-meta /tmp/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
  --ram 64GiB \
  --ctx 32768 \
  --expert-cache 24GiB \
  --matrix
```

The config and index arguments can also be URLs:

```sh
python3 gguf-tools/glm_dsa_plan.py \
  --config https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json \
  --index https://huggingface.co/zai-org/GLM-5.2/raw/main/model.safetensors.index.json \
  --ram 64GiB \
  --ctx 32768 \
  --expert-cache 24GiB \
  --matrix
```

For GLM-5.2 on a 64 GiB target, the important default-plan result is that
routed experts dominate total size.  The Hugging Face safetensors index currently
contains 76 routed expert layers: 75 base MoE layers plus 1 MTP routed layer.
That is about 734.4B routed parameters.  Subtracting those routed experts from
the BF16 safetensors total leaves about 18.9B non-routed parameters, or about
35.2 GiB at BF16.

With 24 GiB reserved for the routed expert cache, a 32k context, and conservative
OS/runtime reserves, the non-routed resident budget is about 19.3 GiB.  That
implies roughly 8.8 bpw or less for non-routed weights before a 64 GiB run
becomes plausible.  This is still only a memory feasibility condition, not
evidence that the quantized model is good enough.

The same run highlights shape work that is separate from memory: GLM-5.2 needs
79 blocks including MTP, a 154880-token vocabulary, top-8 routed experts, and an
indexer top-k of 2048.  Those exceed the current DeepSeek-specific ds4 caps and
Metal assumptions.

The inspector also prints a metadata-only tensor inventory from the Hugging Face
index.  For the current GLM-5.2 index this shows 59585 tensors, layer ids `0..78`,
routed expert layer ids `3..78`, no missing base routed layers, and MTP routed
layer `78`.  This is the check that prevents accidentally counting the MTP
experts as non-routed resident weights.

When `--gguf-meta` points at a GGUF shard, the tool cross-checks `glm-dsa.*`
metadata against the Hugging Face config.  Some split GGUF shards may contain
metadata but no local tensor descriptors; in that case the tool reports the
`split.tensors.count` value and continues without reading tensor payloads.
For tensor-bearing shards it also prints the local GGUF tensor type mix and
routed-expert streaming geometry, including the per-expert cache size classes
found in that shard.  Routed streaming support is reported by tensor role, so a
quant type can be supported for `down` without being supported for `gate`/`up`.
For pruned GGUF variants, the local `glm-dsa.expert_count` metadata is used for
the local routed tensor geometry.

The main `ds4` binary can also read GLM-DSA metadata in inspection mode:

```sh
./ds4 --inspect -m /tmp/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf
```

This is intentionally read-only.  It prints the GLM-DSA architecture, layer
count, leading dense / MTP layout, MLA dimensions, indexer shape, and routed
expert counts.  When the inspected shard includes a tensor directory, it also
prints the local quant type mix and a routed-expert summary showing which
routed quant types currently have ds4 streaming kernels.  The routed summary
also breaks each quant type down by tensor role (`gate`, `up`, or `down`), so
the next missing kernel family is visible from the GGUF directory alone.  Header
slices that contain the GGUF tensor directory but not the tensor payloads are
accepted in `--inspect` mode and report `tensor payloads outside this file`.
For `glm-dsa` metadata, the same report also prints a runtime compatibility
block.  That block lists ds4 compile-time shape caps exceeded by the inspected
model, such as layer count, vocabulary size, MLA dimensions, selected routed
experts, and indexer top-k.  Tensor-bearing GLM shards also print layer-role
coverage for the GLM-specific tensor names used by attention, indexer, dense
FFN, and MoE blocks.  They also print a resident kernel support summary for
non-routed tensor families such as embeddings, attention, indexer, dense FFN,
routers, norms, and shared experts.  This keeps routed expert streaming support
separate from the generic resident tensor kernels needed before the complete GLM
generation path can run.

Normal generation still rejects GLM-DSA GGUFs early instead of falling through to
DeepSeek tensor binding.  For usable short generations, run the explicit preview
mode:

```sh
./ds4 --metal --glm-dsa-preview \
  -m misc/glm52-model/glm52-ds4-native-64g.gguf \
  -p "The capital of France is" \
  --temp 0 -n 8
```

`--glm-dsa-preview` uses the same rendered chat prompt path as ordinary `ds4 -p`,
streams generated token text through the normal CLI token printer, stops before
emitting the next chat role marker, supports `--temp`, `--top-p`, `--min-p`, and
`--seed`, and uses `--ctx` as the total short-context token budget.  The preview
is backed by a local `ds4_session` with an incremental GLM KV cache, so one-shot
generation and the interactive prompt use the same session-facing primitives.  If
no prompt is supplied, it starts an interactive `glm-dsa>` prompt with `/clear`,
`/ctx`, and `/read` commands.  Ctrl-C interrupts the active preview turn between
GLM layers and returns to the prompt without keeping that partial turn in the
local transcript.  Preview mode defaults to direct no-thinking replies unless
`--think` or `--think-max` is passed; Think Max still follows the normal CLI rule
and downgrades to normal thinking below 393216 context tokens.  Its default
budget is 64 total prompt plus generated tokens, and any requested context is
clamped to `indexer.top_k` because this path does not implement the long-context
DSA indexer graph yet.  The GLM session does not yet support session payload
snapshots, MTP, or the full backend graph.  In practice, `--ctx 64` is the
conservative 64 GiB preview setting; larger values are experimental memory
tests.

The same local session path is also available through the server with an
explicit preview flag:

```sh
./ds4-server --metal --glm-dsa-preview --ctx 64 --tokens 8 \
  -m misc/glm52-model/glm52-ds4-native-64g.gguf
```

That server path uses the existing OpenAI/Anthropic-compatible parser, sampler,
streaming code, and one in-memory `ds4_session`.  It also installs GLM chat
marker strings as default stop sequences so protocol markers do not leak into
JSON responses.  It rejects disk KV checkpoints, MTP, distributed inference, and
SSD streaming for GLM-DSA.

Narrow CPU diagnostic paths are still available.  `--first-token-test` validates
the GLM-5.2 ds4-native metadata profile, binds the 78 base layers, runs the
single causal token through MLA value projection, dense/sparse FFN, top-8 routed
MoE, and the output head, then prints the final logits.
`--glm-dsa-prompt-test` runs a short-prompt causal prefill path capped at 64
tokens.  For those prompts, DSA top-k selection is not sparse because GLM-5.2
uses `indexer.top_k=2048`, so all causal prompt tokens are visible while Q/K
RoPE attention is still exercised.  `--glm-dsa-greedy-test` adds a cached greedy
diagnostic over the same short-prompt path: prompt prefill fills a per-layer GLM
K-nope/K-rot/V cache, later generated tokens run incrementally, `-n` is capped at
4 generated tokens, and the total prefix remains capped at 64 tokens.  The
diagnostic caps can be raised for controlled experiments with
`DS4_GLM_DSA_PROMPT_TEST_MAX_TOKENS` and
`DS4_GLM_DSA_GREEDY_TEST_MAX_TOKENS`; values are still clamped to
`indexer.top_k`, because the diagnostic path only represents prefixes where all
causal tokens remain visible without the long-context DSA indexer graph.  Raised
caps are correctness aids, not 64 GiB guarantees: cache-check runs recompute full
prefixes and can use substantially more memory than the default diagnostic
settings.  On an AWS `g6e.4xlarge` CUDA host, the same `-n 6` raised-cap run
without cache-check still reached about 75.9 GiB max RSS, so the larger memory
footprint is in the diagnostic inference path itself rather than only in the
cache-check reference recomputation.  These paths intentionally do not implement
production session integration, MTP policy, server reuse, or full Metal/CUDA/ROCm
GLM graph execution.  On CUDA builds, `--cuda` initializes the CUDA backend for
GLM preview/diagnostics and runs the final GLM RMSNorm plus Q8_0 vocabulary
projection on CUDA.  On Metal builds, `--metal` initializes the Metal backend for
GLM preview/diagnostics and uses the same GPU RMSNorm plus Q8_0 vocabulary
projection path.  The GLM layer driver, attention softmax, cache maintenance,
and FFN/MoE work still use the CPU diagnostic kernels by default.
`DS4_GLM_DSA_ENABLE_BACKEND_Q8_2D=1` opts in to the first mixed layer tranche:
resident GLM Q8_0 2D projections (`attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`,
`attn_output`, dense FFN, and shared-expert gate/up/down) run through the
existing backend Q8_0 matmul API, while GLM 3D projections, attention softmax,
cache maintenance, routing, and routed Q2_K experts remain in the CPU diagnostic
driver.  This maps substantially more model spans and is deliberately off by
default.  Set `DS4_GLM_DSA_DISABLE_BACKEND_Q8_2D=1` to force these projections
back to CPU.  `DS4_GLM_DSA_BACKEND_Q8_2D_CHECK=1` compares each opted-in 2D
projection against the CPU projection; `DS4_GLM_DSA_BACKEND_Q8_2D_CHECK_TOL`
overrides the default tolerance (`1e-3` on CUDA, `1e-1` on Metal).
`DS4_GLM_DSA_ENABLE_BACKEND_MOE=1` is an even narrower routed-MoE probe.  The
GLM router remains CPU-side because GLM uses sigmoid probabilities plus bias for
top-8 selection, not the existing DeepSeek router math.  The selected expert ids
and weights are then written to the backend routed-MoE entry point.  This path is
diagnostic only and is off by default.  On the current 244.14 GiB ds4-native
Q2_K artifact, an Apple M5 Pro / 64 GiB Metal run with
`DS4_METAL_NO_RESIDENCY=1 DS4_METAL_NO_MODEL_WARMUP=1` mapped `227767.77 MiB` of
routed tensor spans, completed `--first-token-test -p x` in `92.85s`, and spent
`77.74s` in routed MoE.  That proves the existing generic backend entry point can
execute the GLM top-8 shape, but it is slower than the CPU routed diagnostic on
this 64 GiB setup because it binds broad mmap-backed routed tensors.  A usable
Metal path needs top-8 selected-expert streaming/cache support.  Set
`DS4_GLM_DSA_BACKEND_MOE_CHECK=1` to compare against the CPU routed-MoE reference;
`DS4_GLM_DSA_BACKEND_MOE_CHECK_TOL` overrides the default tolerance (`5e-2` on
CUDA, `1.0` on Metal).
`DS4_GLM_DSA_ENABLE_CUDA_3D_Q8=1` opts in to CUDA execution for the cache-clean
GLM `attn_k_b` transposed Q8_0 3D projection.  The non-transposed `attn_v_b`
projection is still more numerically sensitive in the cached diagnostic path and
therefore remains disabled unless `DS4_GLM_DSA_ENABLE_CUDA_3D_Q8_V=1` is also
set.  Set `DS4_GLM_DSA_DISABLE_CUDA_3D_Q8=1` to force all GLM Q8_0 3D
projections back to CPU, `DS4_GLM_DSA_DISABLE_CUDA_3D_Q8_K=1` or
`DS4_GLM_DSA_DISABLE_CUDA_3D_Q8_V=1` to isolate one side, and
`DS4_GLM_DSA_DISABLE_CUDA_OUTPUT_HEAD=1` or
`DS4_GLM_DSA_DISABLE_METAL_OUTPUT_HEAD=1` to force the old CPU output head.  Set
`DS4_GLM_DSA_CUDA_3D_CHECK=1` to compare every opted-in CUDA GLM Q8_0 3D
projection against the CPU projection, or `DS4_GLM_DSA_CUDA_CHECK=1` to enable
all current CUDA diagnostic checks, including the output head.  Set
`DS4_GLM_DSA_METAL_CHECK=1` to compare the Metal output head against the CPU
output head; `DS4_GLM_DSA_METAL_CHECK_TOL` overrides the default `1e-1`
maximum-logit-difference tolerance.  For deeper CUDA 3D projection triage,
`DS4_GLM_DSA_CUDA_3D_LAYER_CHECK=1` compares each prompt layer output against
the CPU layer output while running the opted-in CUDA projection path.  Set
`DS4_GLM_DSA_CACHE_CHECK=1` to make the cached greedy diagnostic recompute each
checked prefix through the full short-prompt CPU path and compare logits;
`DS4_GLM_DSA_CACHE_CHECK_TOL` overrides the default `1e-3`
maximum-logit-difference tolerance.  Use `--expert-profile FILE`, or
`DS4_EXPERT_PROFILE=FILE`, on GLM preview/diagnostic runs to write the same routed
expert locality JSON used by the existing Metal decode profiler.  GLM profiles
record CPU router selections from the primary diagnostic pass, simulate
per-layer latest-N expert caches, and can also write a hotlist with
`DS4_EXPERT_HOTLIST=FILE`.  Cache-check and CUDA layer-check reference passes
are intentionally excluded from the profile so validation reruns do not double
count routing events.
Run `make glm-dsa-inspect-test` from the repository root for a small generated
GGUF regression test of the inspect and reject paths.

Use `--matrix` to print a context/non-routed-bpw table.  This estimates the
maximum routed expert cache left after OS, runtime, KV, and non-routed resident
weights are subtracted.  For example, at 32k context, non-routed 8 bpw leaves
roughly 25.7 GiB for routed experts at the default reserves, enough for about
11% of base layer-expert entries with the default routed 2.625 bpw Q2_K byte
accounting.  A 64 GiB run therefore depends on route locality and
profile-guided hot expert seeding, not just on having an SSD-backed cache.
When a ds4 diagnostic expert profile is available, pass it back into the
planner with `--expert-profile FILE`; the report maps the current
`--expert-cache` byte budget to total cache entries, entries per active sparse
layer, and the nearest measured latest-N hit-rate point from the JSON profile.

Use `--tensor-sizes` when an exact family-size manifest is needed:

```sh
python3 gguf-tools/glm_dsa_plan.py \
  --config https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json \
  --index https://huggingface.co/zai-org/GLM-5.2/raw/main/model.safetensors.index.json \
  --tensor-sizes \
  --quant-policy 64g-capacity \
  --non-routed-bpw 8
```

This mode reads safetensors headers only.  For remote Hugging Face URLs it uses
HTTP byte ranges and aborts if the server does not honor ranged reads, so it
does not download tensor payloads.  It is slower than the default planner
because GLM-5.2 is split across many shards, but it prints exact source bytes
and a configured-size estimate for each classified tensor family.

`--quant-policy 64g-capacity` is a dry-run accounting preset, not a quality
recipe.  It leaves routers and norms at 16 bpw, uses the global `--routed-bpw`
for routed experts, and accounts the other resident families at 8 bpw.  The
default `--routed-bpw` is 2.625, matching GGUF Q2_K's 84-byte block for 256
values.  Pass `--routed-bpw 2` only when intentionally modeling an idealized
2-bit format.  Use repeatable `--family-bpw family=bpw` overrides to try
variants without changing the tool.

Use `--runtime-recipe` with `--tensor-sizes` when a concrete PTQ target-type
plan is needed:

```sh
python3 gguf-tools/glm_dsa_plan.py \
  --config https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json \
  --index https://huggingface.co/zai-org/GLM-5.2/raw/main/model.safetensors.index.json \
  --tensor-sizes \
  --expert-cache 23GiB \
  --runtime-recipe ds4-native-64g-iq2gateup \
  --dump-runtime-recipe /tmp/glm52-ds4-native-64g-iq2gateup.tsv \
  --dump-runtime-gguf-plan /tmp/glm52-ds4-native-64g-iq2gateup-gguf-plan.tsv \
  --gguf-meta gguf/glm52/UD-IQ2_M/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
  --write-runtime-gguf-template /tmp/glm52-ds4-native-64g-iq2gateup-template.gguf
```

This is still read-only.  It chooses ds4-native GGUF types for each HF tensor
family and reports whether the selected types match current ds4 kernel
categories, current quantizer output targets, GGUF block alignment, and the
HF-to-GGUF tensor-name mapping needed by a writer.  The TSV includes the source
HF name, target GGUF name, optional routed expert id, mapping status, source
shape, target type, and support flags.  The optional GGUF-plan TSV reports the
post-transform output tensors after routed expert packing and `kv_b_proj`
splitting.  The first `ds4-native-64g` recipe keeps resident 2D tensors in
runtime-supported types (`q8_0`, `f16`, or `f32`) and uses `q2_k` for all routed
experts.  Its byte accounting uses the real GGUF block sizes, so `q2_k` is
reported as 2.625 bpw rather than an idealized 2.0 bpw.

`ds4-native-64g-iq2gateup` is the current preferred experimental recipe for the
64 GiB target.  It keeps routed expert down projections in `q2_k`, but switches
routed expert gate/up projections to `iq2_xxs`, matching the asymmetric
quantization style used by ds4's DeepSeek Flash Q2 path.  On the current GLM-5.2
headers this reduces the post-transform GGUF tensor payload estimate from
244.13 GiB to 212.07 GiB.  More importantly for the 64 GiB runtime plan, routed
expert bytes drop from 224.44 GiB to 192.38 GiB and resident non-routed bytes
drop to 19.70 GiB, leaving about 0.56 GiB of margin under the current 23 GiB
expert-cache budget model.  The recipe has zero current ds4 kernel-type,
quantizer-target, and block-alignment blockers after the existing GGUF
transforms.

On the current GLM-5.2 headers, the 23 GiB expert-cache run has no current
type/kernel, quantizer-target, or block-alignment blockers.  It still reports 79
HF-to-GGUF mapping blockers: one `self_attn.kv_b_proj.weight` tensor for each
block.  Those tensors need an explicit split transform before a ds4-native GLM
GGUF can be emitted because the HF checkpoint stores the K/V B projection as one
matrix while the GGUF layout stores separate `attn_k_b.weight` and
`attn_v_b.weight` tensors.

After applying the planned transforms, the full GLM-5.2 header manifest becomes
1524 GGUF output tensors: 1138 direct copies, 228 packed routed expert tensors,
79 split K-B tensors, and 79 split V-B tensors.  That post-transform manifest has
zero current ds4 type/kernel, quantizer-target, and block-alignment blockers for
both the baseline `ds4-native-64g` recipe and the smaller
`ds4-native-64g-iq2gateup` recipe.

`--write-runtime-gguf-template` copies metadata and tokenizer records from a
source GLM GGUF, drops `split.*` keys, and writes a header-only single-file GGUF
with the post-transform tensor directory and offsets.  It does not write tensor
payloads.  The generated template is useful for `--inspect` validation and as
the metadata/tensor-order contract for a future GLM writer.  A template generated
from the current full GLM-5.2 headers is accepted by `./ds4 --inspect`, which
reports 1524 tensor descriptors, 244.13 GiB of described tensor bytes, complete
attention and MoE tensor-role coverage, and no current resident-kernel or routed
streaming type blockers.

`deepseek4-quantize` also has a narrow GLM source profile:

```sh
gguf-tools/deepseek4-quantize \
  --arch glm-dsa \
  --hf /path/to/GLM-5.2-hf \
  --template /tmp/glm52-ds4-native-64g-template.gguf \
  --out /tmp/glm52-ds4-native-64g.gguf \
  --threads 8
```

The GLM profile uses the same template-driven writer as the DeepSeek path but
changes tensor-name mapping, reads BF16/F16/F32 safetensors directly for routed
experts, packs per-expert HF tensors into GGUF `*_exps` tensors, and splits HF
`self_attn.kv_b_proj.weight` into GGUF `attn_k_b.weight` and
`attn_v_b.weight`.  This writer output is sufficient for the GLM
CPU diagnostics when tensor payloads are present.  The runtime binder validates
the explicit GLM indexer tensor layers as part of the ds4-native layout;
shared-indexer layers intentionally do not carry their own indexer tensors.
Complete generation still needs the long-context indexer graph, production
session integration, MTP policy, and release-backend routed execution.

The first full baseline `ds4-native-64g` GLM-5.2 artifact was generated from the public
HF safetensors with that command shape and a header-only runtime template.  The
resulting single-file GGUF is 244.14 GiB on disk and describes 244.13 GiB of
tensors: 17.56 GiB of `q8_0`, 2.14 GiB of `f16`, and 224.44 GiB of routed
expert `q2_k`.  `./ds4 --inspect` accepts the file and reports 1524/1524
recognized tensors matching the ds4-native layout.  On a 64 GiB `c7i.8xlarge`
CPU instance, `./ds4 --cpu --first-token-test` traversed all 78 base GLM layers
and produced finite logits in 37.15 seconds with a maximum resident set of about
20.1 GiB and no swap.  That is a first inference diagnostic, not chat
generation.  Short-prompt CPU prefill now also exercises Q/K RoPE attention for
small prompts, and the cached greedy diagnostic can emit a few argmax tokens
without replaying the whole prompt after prefill.  Long-context indexer/cache
behavior remains future work.  On the same 64 GiB instance,
`--glm-dsa-prompt-test -p "Hi"`
processed the 10-token rendered chat prompt in 1:55.04 with 57.43 GiB max RSS
and no swap; its top logit was `Hello`.  A second 14-token rendered prompt,
`"The capital of France is"`, completed in 1:08.86 with 60.08 GiB max RSS and no
swap; its top logit was `Paris`.  The original no-cache greedy diagnostic
generated the single argmax token `Paris` for the same France prompt in 1:44.00
with 62.56 GiB max RSS and no swap.  The incremental-cache greedy diagnostic
then generated `Paris` in 1:00.19 with 63.08 GiB max RSS and no swap for `-n 1`,
and `Paris.` in 1:45.69 with 63.22 GiB max RSS and no swap for `-n 2`.

A CUDA build was also verified on AWS `g6e` instances with one NVIDIA L40S.
The default CUDA GLM tranche initializes the CUDA backend and runs the GLM output
head on CUDA while keeping the GLM layers on the CPU diagnostic path.  With
`DS4_GLM_DSA_CUDA_CHECK=1`, `--cuda --first-token-test -p "Hello from ds4"`
matched the CPU output head with `logits_max=1.14441e-05`, unchanged argmax, and
completed in 48.12 seconds.  With `DS4_GLM_DSA_CUDA_CHECK=1
DS4_GLM_DSA_CACHE_CHECK=1`, the default `--cuda --glm-dsa-greedy-test -n 1`
France prompt completed with `Paris`, output-head and cache checks below
`8e-06`, 67.8 GiB max RSS, zero swap, and exit status 0.  The opt-in
`DS4_GLM_DSA_ENABLE_CUDA_3D_Q8=1` path exercised CUDA `attn_k_b` Q8_0 3D
projections, matched the checked projection to the CPU path exactly on the
France sample, and remained cache-check clean end-to-end
(`logits_max=7.62939e-06`, unchanged top token, `Paris`, 67.7 GiB max RSS,
zero swap, 1:18.51 wall time, exit status 0).
The same ds4-native GGUF was then run on a real 64 GiB CUDA host by resizing the
AWS instance to `g6e.2xlarge` (one L40S, 61 GiB visible RAM, no swap) and using
the K-only CUDA 3D diagnostic path:

```sh
DS4_GLM_DSA_ENABLE_CUDA_3D_Q8=1 \
  ./ds4 --cuda --glm-dsa-greedy-test -n 1 \
  -m /mnt/ds4-glm52/out/glm52-ds4-native-64g.gguf \
  -p "The capital of France is"
```

That run generated `Paris`, exited with status 0, and reported 62,623,984 kB
max RSS, zero swap, and 2:23.91 wall time.  The same host generated `Paris.`
with `-n 2` at 62,034,396 kB max RSS and zero swap.  With
`DS4_GLM_DSA_GREEDY_TEST_MAX_TOKENS=8`, the raised-cap diagnostic generated
eight greedy tokens at 62,431,552 kB max RSS, zero swap, and 2:17.97 wall time.
This is the current positive 64 GiB CUDA envelope result for the GLM diagnostic
path: CUDA is active for backend initialization, the output head, and the
opt-in cache-clean K projection, while the GLM layer driver and routed experts
still execute through the CPU diagnostic kernels.
The transferred GGUF was also run locally on an Apple M5 Pro MacBook Pro with
64 GiB RAM.  The Metal build mapped only the GLM diagnostic output-head spans
as Metal model views (`964.25 MiB`) and generated `Paris` with:

```sh
./ds4 --metal --glm-dsa-greedy-test -n 1 \
  -m misc/glm52-model/glm52-ds4-native-64g.gguf \
  -p "The capital of France is"
```

That run exited with status 0, reported 47,871,590,400 bytes max RSS, zero
process swaps, and 51.36 seconds wall time.  The same machine generated
`Paris.` with `-n 2` at 47,911,092,224 bytes max RSS, zero process swaps, and
62.11 seconds wall time.  With `DS4_GLM_DSA_GREEDY_TEST_MAX_TOKENS=8`, the
raised-cap diagnostic completed eight greedy tokens at 47,920,578,560 bytes max
RSS, zero process swaps, and 68.08 seconds wall time.  The Metal output-head
check on the `-n 1` France prompt observed the same top token as CPU with
`logits_max=0.0885763` and `logits_rms=0.0100301`; this is why the Metal check
uses a looser default tolerance than the CUDA output-head check.  With the
default `tol=0.1`, `DS4_GLM_DSA_METAL_CHECK=1` passes on that prompt.
After the preview CLI was promoted from the diagnostic harness, the same local
Metal machine generated a clean user-facing answer with:

```sh
./ds4 --metal --glm-dsa-preview -n 8 --temp 0 \
  -m misc/glm52-model/glm52-ds4-native-64g.gguf \
  -p "The capital of France is"
```

That command printed `Paris.`, stopped before emitting the next `<|user|>` role
marker, exited with status 0, and reported 46,099,660,800 bytes max RSS, zero
process swaps, and 62.91 seconds wall time.  A later post-guard run through the
same session path reported 45,976,141,824 bytes max RSS, zero process swaps, and
63.34 seconds wall time.  Without `-p`, the same flag started
the interactive `glm-dsa>` prompt; a manual France turn printed `Paris.`, returned
to the prompt, and `/quit` exited cleanly at 47,677,816,832 bytes max RSS, zero
process swaps, and 89.68 seconds wall time including startup and the single turn.

The backend Q8_0 2D projection tranche is intentionally opt-in:
`DS4_GLM_DSA_ENABLE_BACKEND_Q8_2D=1` maps the GLM Q8_0 2D tensors and routes
those projections through the active Metal/CUDA backend while the GLM layer
driver and routed MoE remain on the CPU diagnostic path.  Reusable backend
scratch reduced the local Metal first-token diagnostic from 8.32 seconds to
2.87 seconds with the same top token and no swap.  The full short-preview France
prompt still stayed around 73.13 seconds, even after batched prompt-path Q8_0
projection checks passed.  `DS4_GLM_DSA_STAGE_PROFILE=1` explains why: a profiled
first-token run spent about 4.91 seconds of 5.99 seconds in routed MoE, while
attention took about 0.88 seconds.  The next speed target is therefore top-8
routed MoE on the release backends, not more Q8_0 projection plumbing.
With `DS4_GLM_DSA_ENABLE_BACKEND_Q8_2D=1`, the Metal build mapped 16.03 GiB of
GLM 2D/output-head model spans and completed `--first-token-test -p x` in 7.12
seconds with 8.44 GiB max RSS and zero swaps.  The stricter 2D projection check
started cleanly but exceeded the default Metal `0.1` tolerance by layer 9, so the
mixed path remains opt-in.  The same opt-in preview still generated `Paris.` for
the France prompt and stopped on the GLM role marker at step 3, but the full
short-prompt preview remained 73.76 seconds because each GLM token/layer still
round-trips through CPU-owned attention, cache, routing, and routed expert code.
This is useful backend bring-up evidence, not a full GLM graph.
This is the current smallest end-user command for the 64 GiB Metal preview path.
The matching short-context server path was smoke-tested with:

```sh
./ds4-server --metal --glm-dsa-preview --ctx 64 --tokens 8 \
  --port 18084 -m misc/glm52-model/glm52-ds4-native-64g.gguf
curl -sS -X POST http://127.0.0.1:18084/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"glm-dsa-preview","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":4,"temperature":0,"think":false}'
```

That request returned a normal Chat Completions JSON response with
`content:"Paris"` and `finish_reason:"stop"` after 75.99 seconds of prefill and
21.43 seconds of decode on the same 64 GiB Metal machine.  The output is
functionally correct but still far too slow for Flash-like use because GLM layers
remain on the CPU preview driver.
The same CUDA K-3D path now also supports GLM routed-expert profiling.  On the
full 244 GiB GGUF, `--cuda --glm-dsa-greedy-test -n 1 --expert-profile` for the
France prompt generated `Paris`, wrote a JSON profile and hotlist, and recorded
1050 layer records / 8400 expert selections across the 75 sparse GLM layers.
That short prompt's simulated latest-N per-layer expert cache reached about
23.4% hit rate at 8 experts, 38.5% at 16, 45.9% at 32, and 49.2% at 64
experts; weighted hit rate at 64 experts was about 53.0%, with no meaningful
gain at 128 or 256 experts for this prompt.  This is a locality measurement,
not a production cache policy: it suggests the next 64 GiB work should prefer
profile-guided hotlist seeding and narrower selected-expert streaming over a
large blind LRU alone.
The additional `DS4_GLM_DSA_ENABLE_CUDA_3D_Q8_V=1` experiment exercises
`attn_v_b` as well and can still generate the expected first token, but it is not
cache-check clean yet (`logits_max` about `3.5` on the France prefill, unchanged
top token).  A raised-cap CUDA diagnostic run with
`DS4_GLM_DSA_PROMPT_TEST_MAX_TOKENS=80`,
`DS4_GLM_DSA_GREEDY_TEST_MAX_TOKENS=6`, K-only CUDA 3D projection, output-head
checks, and cache-checks generated six tokens with every cache check below
`1e-05`, but used 75.9 GiB max RSS and is therefore a larger-memory correctness
run rather than a 64 GiB feasibility run.  This is real CUDA execution inside
the diagnostic path, but it is not a full GLM GPU graph.  A true GLM GPU path
still needs GLM-specific
attention/KV/indexer graph work rather than reuse of the current DeepSeek graph.

Use `--dump-gguf-tensors` to write the parsed GGUF tensor directory as TSV:

```sh
python3 gguf-tools/glm_dsa_plan.py \
  --config https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json \
  --index https://huggingface.co/zai-org/GLM-5.2/raw/main/model.safetensors.index.json \
  --gguf-meta /tmp/GLM-5.2-UD-IQ2_M-00002-of-00006.gguf \
  --dump-gguf-tensors /tmp/glm52-ud-iq2-m-00002.tsv
```

The TSV contains tensor name, classified family, quant type, dimensions, logical
elements, described bytes, relative GGUF tensor offset, and absolute file offset.
This is enough to audit routed-expert slicing without loading tensor payloads.

`glm_dsa_hotlist_locality.py` performs the same offset audit for a strict
selected-id hotlist and can write a compact sidecar expert pack without changing
the source GGUF:

```sh
python3 gguf-tools/glm_dsa_hotlist_locality.py \
  --gguf misc/glm52-model/glm52-ds4-native-64g.gguf \
  --hotlist misc/glm52-metal64-logs/2026-06-22-glm52-selected-hotlist-n32.txt \
  --limit 2600 \
  --write-pack-data misc/glm52-expert-pack/selected-hotlist-pack.bin \
  --write-pack-index misc/glm52-expert-pack/selected-hotlist-pack.index
```

The report compares current GGUF physical span, task-to-task distance, and
per-expert gate/up/down triplet span against the ideal packed sidecar span.  The
pack is a runtime locality probe, not a quantizer output format.

The public Unsloth GLM-5.2 split GGUFs are useful for this audit, but they are
not automatically ds4-runtime-ready.  Current ds4 routed-expert streaming kernels
handle the routed role combinations needed by the existing DS4 recipes plus
`q3_k` down projections.  Inspected public 2-bit GLM shards also use types such
as `iq3_xxs`, `iq2_s`, `iq2_xs`, and `iq4_xs`.  Treat those files as staging
inputs until either the missing quant kernels exist or a ds4-compatible quant is
generated.

A pruned public candidate such as
`pipenetwork/GLM-5.2-REAP50-Q2_K-GGUF` can also be inspected from a ranged
header slice.  Its first shard uses routed `q2_k` tensors, which ds4 can stream,
and routed `q3_k` down-projection tensors, which now have generic ds4 CPU and
Metal routed kernels.  This makes it a useful adaptation target, but not a
plug-and-play runtime input: its pruned geometry and resident tensor quant types
do not match the full GLM-5.2 ds4-native first-token diagnostic profile.  On the
inspected first shard, the resident kernel summary still reports unsupported
resident `q2_k`, `q3_k`, `q4_0`, and `q6_k` tensors in embedding/output,
attention, indexer, dense FFN, and shared-expert families.

## Generate An Imatrix

First regenerate or inspect the calibration dataset:

```sh
python3 gguf-tools/imatrix/dataset/build_ds4_imatrix_dataset.py
```

Then collect activation statistics with the DS4 runtime:

```sh
./ds4 \
  -m gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --imatrix-dataset gguf-tools/imatrix/dataset/rendered_prompts.txt \
  --imatrix-out gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat \
  --ctx 32768
```

The imatrix file is useful immediately with this DS4 quantizer.  Generic GGUF
tools need DS4-specific tensor-name mapping and per-expert slicing before they
can use it correctly.  The accepted imatrix format is the legacy llama.cpp
binary `.dat` file emitted by `ds4 --imatrix-out`.

Generating this `.dat` file locally is possible, but slow: it runs the DS4
prefill graph over the full calibration corpus and reads routed-MoE activation
statistics back from the GPU.  The latest published imatrix-generated GGUF files
are available in the antirez Hugging Face repository:

```text
https://huggingface.co/antirez/deepseek-v4-gguf/tree/main
```

## Generate Q2 And Q4 GGUFs

The template GGUF supplies metadata, tokenizer, tensor order, and logical
shapes.  Tensor bytes are regenerated from the Hugging Face safetensors.  Full
generation is intentionally offline and heavy: expect roughly 80-90 GB outputs
for the 2-bit template family and roughly 150-170 GB for the 4-bit routed-expert
family, plus enough free disk for the temporary output.  Use `--dry-run` and
`--compare-tensor` before starting a full write, and use `--overwrite` only when
you really mean to replace an existing GGUF.

Q2 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

Q4 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

You can override tensor families:

```sh
--experts iq2_xxs
--routed-w2 q2_k
--attention-proj q8_0
--shared q8_0
--output q8_0
```

Useful checks before writing a full model:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template MODEL.gguf \
  --compare-tensor blk.0.attn_q_a.weight
```

`--compare-tensor` regenerates a single tensor and byte-compares it against the
template or `--compare-gguf`.  `--threads N` controls routed-expert workers.

## When No Imatrix Is Given

`iq2_xxs` requires an importance vector.  If `--imatrix` is not provided and
the target type requires one, `deepseek4-quantize` computes a synthetic fallback
from the dequantized weight itself:

```text
importance[column] = sum(row[column]^2) over all rows
```

This is a weight-energy heuristic.  It is not as good as measuring real DS4
activations, but it gives the quantizer a stable column weighting and was good
enough for the first working 2-bit GGUFs.

## Quality Testing

See `quality-testing/README.md`.  The short version is:

```sh
python3 gguf-tools/quality-testing/collect_official.py
make -C gguf-tools quality-score
gguf-tools/quality-testing/score_official MODEL.gguf gguf-tools/quality-testing/data/manifest.tsv /tmp/model.tsv 4096
python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv
```
