#!/usr/bin/env python3
import subprocess
import struct
import sys
import tempfile
from pathlib import Path


GGUF_STRING = 8
GGUF_UINT32 = 4
GGUF_UINT64 = 10
GGML_TYPE_F32 = 0
GGML_TYPE_Q2_K = 10


def pack_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)


def kv_u64(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT64) + struct.pack("<Q", value)


def tensor_desc(name, type_id=GGML_TYPE_F32):
    return (
        pack_string(name)
        + struct.pack("<I", 1)
        + struct.pack("<Q", 1)
        + struct.pack("<I", type_id)
        + struct.pack("<Q", 0)
    )


def write_minimal_glm_dsa(path, tensor_names=()):
    kv = [
        kv_string("general.name", "GLM-DSA inspect fixture"),
        kv_string("general.architecture", "glm-dsa"),
        kv_u32("general.alignment", 32),
        kv_u32("glm-dsa.block_count", 79),
        kv_u32("glm-dsa.embedding_length", 6144),
        kv_u32("glm-dsa.vocab_size", 154880),
        kv_u64("glm-dsa.context_length", 1048576),
        kv_u32("glm-dsa.attention.head_count", 64),
        kv_u32("glm-dsa.attention.head_count_kv", 1),
        kv_u32("glm-dsa.attention.key_length", 576),
        kv_u32("glm-dsa.attention.sliding_window", 0),
        kv_u32("glm-dsa.attention.key_length_mla", 256),
        kv_u32("glm-dsa.attention.value_length", 512),
        kv_u32("glm-dsa.attention.value_length_mla", 256),
        kv_u32("glm-dsa.attention.q_lora_rank", 2048),
        kv_u32("glm-dsa.attention.kv_lora_rank", 512),
        kv_u32("glm-dsa.attention.indexer.head_count", 32),
        kv_u32("glm-dsa.attention.indexer.key_length", 128),
        kv_u32("glm-dsa.attention.indexer.top_k", 2048),
        kv_u32("glm-dsa.expert_count", 256),
        kv_u32("glm-dsa.expert_used_count", 8),
        kv_u32("glm-dsa.expert_group_count", 1),
        kv_u32("glm-dsa.expert_group_used_count", 1),
        kv_u32("glm-dsa.expert_shared_count", 1),
        kv_u32("glm-dsa.expert_feed_forward_length", 2048),
        kv_u32("glm-dsa.leading_dense_block_count", 3),
        kv_u32("glm-dsa.nextn_predict_layers", 1),
    ]
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensor_names), len(kv)))
        for entry in kv:
            f.write(entry)
        for desc in tensor_names:
            if isinstance(desc, tuple):
                name, type_id = desc
            else:
                name, type_id = desc, GGML_TYPE_F32
            f.write(tensor_desc(name, type_id))


def run(cmd, expected_code):
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output = proc.stdout + proc.stderr
    if proc.returncode != expected_code:
        print(output, file=sys.stderr)
        raise AssertionError(
            f"{' '.join(cmd)} exited {proc.returncode}, expected {expected_code}"
        )
    return output


def require(text, needle):
    if needle not in text:
        print(text, file=sys.stderr)
        raise AssertionError(f"missing expected output: {needle}")


def main():
    root = Path(__file__).resolve().parents[1]
    ds4 = root / "ds4"
    if not ds4.exists():
        raise AssertionError("build ./ds4 before running this test")

    with tempfile.TemporaryDirectory(prefix="ds4-glm-dsa-") as tmp:
        model = Path(tmp) / "glm-dsa-minimal.gguf"
        write_minimal_glm_dsa(model)

        inspect = run([str(ds4), "--inspect", "-m", str(model)], 0)
        require(inspect, "arch:  glm-dsa")
        require(inspect, "runtime compatibility:")
        require(inspect, "block_count=79 exceeds DS4_MAX_LAYER=61")
        require(inspect, "expert_used_count=8 exceeds DS4_MAX_EXPERT_USED=6")
        require(inspect, "next-token prediction layers: 1 require GLM-specific binding")

        reject = run([str(ds4), "-m", str(model), "-p", "test", "-n", "1", "--cpu"], 1)
        require(reject, "GLM-DSA GGUFs are currently supported only by --inspect")
        require(reject, "normal inference still needs GLM-DSA tensor binding")

        coverage_model = Path(tmp) / "glm-dsa-coverage.gguf"
        write_minimal_glm_dsa(
            coverage_model,
            tensor_names=(
                "token_embd.weight",
                "output_norm.weight",
                ("output.weight", GGML_TYPE_Q2_K),
                "blk.0.attn_norm.weight",
                "blk.0.attn_q_a.weight",
                "blk.0.attn_q_a_norm.weight",
                "blk.0.attn_q_b.weight",
                "blk.0.attn_kv_a_mqa.weight",
                "blk.0.attn_kv_a_norm.weight",
                "blk.0.attn_k_b.weight",
                "blk.0.attn_v_b.weight",
                "blk.0.attn_output.weight",
                "blk.0.indexer.attn_k.weight",
                "blk.0.indexer.attn_q_b.weight",
                "blk.0.indexer.k_norm.bias",
                "blk.0.indexer.k_norm.weight",
                "blk.0.indexer.proj.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            ),
        )
        coverage = run([str(ds4), "--inspect", "-m", str(coverage_model)], 0)
        require(coverage, "tensor payloads outside this file: 21")
        require(coverage, "glm-dsa tensor role coverage:")
        require(coverage, "global tensors: token_embd=yes output_norm=yes output=yes")
        require(coverage, "attention-complete layers: 0 (1)")
        require(coverage, "indexer-complete layers: 0 (1)")
        require(coverage, "dense-ffn-complete layers: 0 (1)")
        require(coverage, "glm-dsa resident kernel support:")
        require(coverage, "unsupported resident tensor types: 1 tensors")
        require(coverage, "embed_or_lm_head: q2_k 1 /")
        require(coverage, "current ds4 resident kernel support: incomplete")

    print("GLM-DSA inspect/reject test: PASS")


if __name__ == "__main__":
    main()
