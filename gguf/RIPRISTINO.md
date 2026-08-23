# I GGUF di Qwen3.6-35B-A3B sono stati rimossi il 2026-08-23

Motivo: sul nodo il modello locale e' ora `Huihui-Qwen3.6-35B-A3B-abliterated-Q4_K`,
servito da llama-server su `127.0.0.1:8080` (vedi ADR-32). I due file non abliterati
occupavano 41,7 GB senza essere piu' usati da nulla.

## Cosa e' stato rimosso

| file | dimensione | SHA-256 |
|---|---|---|
| `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` | 20.893.015.008 B | `a8138f183e3993f12cdc23afd2babb8cdb084e64088ce4a256d49101d47b949c` |
| `Qwen3.6-35B-A3B-ds4-Q4_K_S.gguf` | 20.808.563.424 B | `c33efb67bde86c9ba1f9e79c2dc42627170963bef0e915ab9b91a55cfb6d0fcd` |

## Come riaverli

**1. Il sorgente UD** (input pinnato del PREREG_QWEN36_35B_A3B_20260714.md):

```bash
cd gguf
aria2c -x8 -o Qwen3.6-35B-A3B-UD-Q4_K_S.gguf \
  "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
sha256sum -c <<< "a8138f183e3993f12cdc23afd2babb8cdb084e64088ce4a256d49101d47b949c  Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
```

**2. L'artefatto ds4**, derivato dal precedente:

```bash
tests/qwen/normalize_qwen36_gguf.py \
  gguf/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf \
  gguf/Qwen3.6-35B-A3B-ds4-Q4_K_S.gguf \
  --ggml-lib /home/marco/Development/llama.cpp/build-rocm/bin/libggml-base.so \
  --gguf-py /home/marco/Development/llama.cpp/gguf-py \
  --chat-template tests/qwen/qwen36_chat_template.jinja
```

Nota: al momento della rimozione `libggml-base.so` esisteva gia' (compilato il
2026-08-22 con la build HIP di llama.cpp). Prima di quella data l'artefatto ds4
NON era rigenerabile, ed e' il motivo per cui questi file erano stati conservati.

La provenienza completa resta in `tests/qwen/README.md` e nel PREREG.
