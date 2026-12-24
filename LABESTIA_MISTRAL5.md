# Mistral 5 Nano on La Bestia (Ryzen 9 7940HS, Radeon 780M, 64 GB)

Measured on 2026-12-24, ROCm 6.3.1, branch `labestia/mistral5` on antirez/ds4 `dd23541`.

## Build

rocWMMA 1.6.0 rejects gfx1103: build for gfx1100 and run with the override.

```sh
export ROCM_PATH=/opt/rocm-6.3.1
F="-O3 -ffast-math -g -fno-finite-math-only -pthread -D__HIP_PLATFORM_AMD__ -Wno-unused-command-line-argument --offload-arch=gfx1100 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"
make ds4 ds4-server ds4-bench HIPCC=$ROCM_PATH/bin/hipcc ROCM_ARCH=gfx1100 ROCM_CFLAGS="$F" \
  CORE_OBJS="ds4.o ds4_image.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_rocm.o ds4_rocm_compat.o ds4_rocm_unavailable.o ds4_layer_pack.o ds4_engram.o cuda/mmq/ds4_ggml_stubs.rocm.o cuda/mmq/ds4_mmq.rocm.o cuda/mmq/quantize.rocm.o cuda/mmq/mmid.rocm.o cuda/mmq/mmvq.rocm.o cuda/mmq/d2r_stubs.rocm.o" \
  CFLAGS="-O3 -ffast-math -g -march=native -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -fPIC -DDS4_ROCM_BUILD" \
  DS4_LINK="$ROCM_PATH/bin/hipcc $F" \
  DS4_LINK_LIBS="-L$ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lm -pthread -lhipblas -lhipblaslt -lrocblas -lamdhip64"
```

## Run

Qwen must be off. The automatic expert cache asks for too much; 9,900 slots fit with about 42 GB available.

```sh
HSA_OVERRIDE_GFX_VERSION=11.0.0 ./ds4 --rocm --ctx 2048 --mtp --think-low \
  --ssd-streaming --ssd-streaming-cache-experts 9900 \
  -m ~/.local/share/ds4/gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf
```

## Results

| File | Mode | Decode t/s | With MTP | avg_nll on redis.txt (upstream) | Lowest free RAM |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2_XXS-Q2_K, 33.8 GiB | resident | 8.4 | 7.6 | 0.6061 (0.6058) | 4.7 GB |
| MXFP4-Q2_K, 45.7 GiB | SSD, 9,900 slots | 9.6 | 10.1 | 0.4354 (0.4342) | 3.1 GB |

Decode: first 921 bytes of redis.txt, 128 greedy tokens, single runs.

## Q2_K decode kernel (24/12)

The profile showed the Q2_K expert down projection at 14 GB/s of weights, against 75-81 GB/s for the Q8 products (GPU read limit measured here: 82 GB/s). `moe_down_accum_q2k_kernel` reads one 32-bit code word per lane instead of one word per 4 weights. `matmul_f32_pair_kernel` reads each router weight once for the two tokens of an MTP check.

| Measure | Before | After |
| --- | ---: | ---: |
| Q2_K down, one token (`make test-mistral5-q2k-rocm`) | 724 us | 160 us |
| Decode with MTP, 192 tokens, 3 alternating runs each | 10.61 / 10.12 / 9.95 t/s | 14.08 / 13.86 / 13.90 t/s |
| avg_nll on redis.txt, 2,016 targets | 0.4354 | 0.4360 |

The greedy text of the 192-token run is identical. `DS4_ROCM_M5_Q2K_DECODE=0` selects the generic kernel.

SSD: with 9,200 slots the decode part of that run had no cache misses; with 4,600 slots it had about 6,200 and fell to 9.9 t/s.

## Prompt reading kernels (24/12)

The rocBLAS half product, the MXFP4 expert product and the Q2_K expert product had no matrix-instruction path outside gfx1151. On gfx110x they now use `half_product_wmma`, `expert_mx_wmma` and `expert_q2k_wmma`.

| 1,272-token prompt, `--mtp`, 160 tokens | Before | After |
| --- | ---: | ---: |
| Prefill, 4 runs before, 3 after | 68.1 / 62.2 / 61.8 / 62.4 t/s | 92.3 / 95.6 / 100.5 t/s |
| Decode | 10.1 / 9.7 / 9.6 / 9.8 t/s | 14.6 / 14.4 / 14.5 t/s |

KL of the next-token distribution against `--quality`, three prompts: before 0.0012 / 0.0037 / 0.0001, after 0.0013 / 0.0050 / 0.0002. A first Q2_K version that dropped the product of the two remainders gave 0.0234 on the longest prompt, so keep all four products. Greedy text can differ from the old kernels; the old kernels also gave two different texts over repeated runs.

Switches, 0 selects the old path: `DS4_ROCM_HALF_WMMA`, `DS4_ROCM_M5_MX_WMMA`, `DS4_ROCM_M5_Q2K_WMMA`.

ROCm 10.2 built for gfx1103 gave the same prefill speed as 6.3.1.

## Open

- `ds4-bench` fails at the first snapshot: "failed to write session payload". Cause not investigated.
- Image input not tried. Contexts above 4,096 not tried.
