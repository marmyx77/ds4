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

## Open

- `ds4-bench` fails at the first snapshot: "failed to write session payload". Cause not investigated.
- Image input not tried. Contexts above 4,096 not tried.
