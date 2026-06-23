#!/usr/bin/env python3
import os
import subprocess
import struct
import sys
import tempfile
from pathlib import Path


GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_UINT32 = 4
GGUF_UINT64 = 10
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_IQ2_XXS = 16


def pack_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)


def kv_u64(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT64) + struct.pack("<Q", value)


def kv_f32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_FLOAT32) + struct.pack("<f", value)


def kv_bool(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_BOOL) + struct.pack("<?", value)


def kv_string_array(key, values):
    raw = pack_string(key) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(values))
    for value in values:
        raw += pack_string(value)
    return raw


def tensor_desc(name, type_id=GGML_TYPE_F32, dims=(1,)):
    raw = pack_string(name) + struct.pack("<I", len(dims))
    for dim in dims:
        raw += struct.pack("<Q", dim)
    return raw + struct.pack("<I", type_id) + struct.pack("<Q", 0)


def write_minimal_glm_dsa(path, tensor_names=(), include_tokenizer=False):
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
        kv_u32("glm-dsa.attention.key_length_mla", 256),
        kv_u32("glm-dsa.attention.value_length", 512),
        kv_u32("glm-dsa.attention.value_length_mla", 256),
        kv_u32("glm-dsa.attention.q_lora_rank", 2048),
        kv_u32("glm-dsa.attention.kv_lora_rank", 512),
        kv_u32("glm-dsa.attention.indexer.head_count", 32),
        kv_u32("glm-dsa.attention.indexer.key_length", 128),
        kv_u32("glm-dsa.attention.indexer.top_k", 2048),
        kv_u32("glm-dsa.attention.indexer.top_k_freq", 4),
        kv_u32("glm-dsa.attention.indexer.skip_top_k_offset", 3),
        kv_bool("glm-dsa.attention.indexer.share_for_mtp_iteration", True),
        kv_bool("glm-dsa.attention.indexer.rope_interleave", True),
        kv_u32("glm-dsa.rope.dimension_count", 64),
        kv_f32("glm-dsa.rope.freq_base", 8000000.0),
        kv_bool("glm-dsa.rope.interleave", True),
        kv_u32("glm-dsa.expert_count", 256),
        kv_u32("glm-dsa.expert_used_count", 8),
        kv_u32("glm-dsa.expert_group_count", 1),
        kv_u32("glm-dsa.expert_group_used_count", 1),
        kv_u32("glm-dsa.expert_shared_count", 1),
        kv_u32("glm-dsa.expert_feed_forward_length", 2048),
        kv_u32("glm-dsa.feed_forward_length", 12288),
        kv_u32("glm-dsa.leading_dense_block_count", 3),
        kv_u32("glm-dsa.nextn_predict_layers", 1),
        kv_f32("glm-dsa.expert_weights_scale", 2.5),
        kv_bool("glm-dsa.expert_weights_norm", True),
        kv_f32("glm-dsa.attention.layer_norm_rms_epsilon", 1.0e-5),
    ]
    if include_tokenizer:
        kv.extend([
            kv_string("tokenizer.ggml.pre", "gpt2"),
            kv_string_array("tokenizer.ggml.tokens", [
                "<|endoftext|>",
                "<sop>",
                "<|user|>",
                "<|assistant|>",
                "<think>",
                "</think>",
            ]),
            kv_string_array("tokenizer.ggml.merges", []),
        ])
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensor_names), len(kv)))
        for entry in kv:
            f.write(entry)
        for desc in tensor_names:
            if isinstance(desc, tuple):
                if len(desc) == 2:
                    name, type_id = desc
                    dims = (1,)
                else:
                    name, type_id, dims = desc
            else:
                name, type_id, dims = desc, GGML_TYPE_F32, (1,)
            f.write(tensor_desc(name, type_id, dims))


def run(cmd, expected_code):
    env = os.environ.copy()
    env.setdefault("DS4_LOCK_FILE", f"/tmp/ds4-test-{os.getpid()}.lock")
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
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
        require(inspect, "GLM-DSA short-context strict Metal session and CPU diagnostics are implemented")
        require(inspect, "    none in inspected metadata")
        require(inspect, "next-token prediction layers: 1 are outside the diagnostic paths")

        reject = run([str(ds4), "-m", str(model), "-p", "test", "-n", "1", "--cpu"], 1)
        require(reject, "GLM-DSA GGUFs are currently supported only by --inspect or explicit GLM session/diagnostic modes")
        require(reject, "use DS4_GLM_DSA_REQUIRE_METAL_FULL_GRAPH=1 with --metal")

        tokenizer_model = Path(tmp) / "glm-dsa-tokenizer.gguf"
        write_minimal_glm_dsa(tokenizer_model, include_tokenizer=True)
        first_token = run(
            [str(ds4), "--cpu", "--first-token-test", "-m", str(tokenizer_model), "-p", "test"],
            1,
        )
        require(first_token, "required tensor is missing: token_embd.weight")
        if "required tokenizer token is missing" in first_token:
            print(first_token, file=sys.stderr)
            raise AssertionError("GLM first-token path did not accept GLM special tokens")
        if "glm-dsa.attention.sliding_window" in first_token:
            print(first_token, file=sys.stderr)
            raise AssertionError("GLM first-token path did not default missing sliding_window to 0")

        prompt_test = run(
            [str(ds4), "--cpu", "--glm-dsa-prompt-test", "-m", str(tokenizer_model), "-p", "test"],
            1,
        )
        require(prompt_test, "required tensor is missing: token_embd.weight")
        if "GLM-DSA GGUFs are currently supported only" in prompt_test:
            print(prompt_test, file=sys.stderr)
            raise AssertionError("GLM prompt test did not pass the GLM diagnostic load gate")

        greedy_test = run(
            [str(ds4), "--cpu", "--glm-dsa-greedy-test", "-n", "1", "-m", str(tokenizer_model), "-p", "test"],
            1,
        )
        require(greedy_test, "required tensor is missing: token_embd.weight")
        if "GLM-DSA GGUFs are currently supported only" in greedy_test:
            print(greedy_test, file=sys.stderr)
            raise AssertionError("GLM greedy test did not pass the GLM diagnostic load gate")

        preview = run(
            [str(ds4), "--cpu", "--glm-dsa-preview", "-n", "1", "-m", str(tokenizer_model), "-p", "test"],
            1,
        )
        require(preview, "required tensor is missing: token_embd.weight")
        if "GLM-DSA GGUFs are currently supported only" in preview:
            print(preview, file=sys.stderr)
            raise AssertionError("GLM preview did not pass the GLM load gate")

        preview_repl = run(
            [str(ds4), "--cpu", "--glm-dsa-preview", "-m", str(tokenizer_model)],
            1,
        )
        require(preview_repl, "required tensor is missing: token_embd.weight")
        if "--glm-dsa-preview requires -p" in preview_repl:
            print(preview_repl, file=sys.stderr)
            raise AssertionError("GLM preview REPL still requires a one-shot prompt")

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

        layout_tensors = (
                ("token_embd.weight", GGML_TYPE_F16, (6144, 154880)),
                ("output_norm.weight", GGML_TYPE_F32, (6144,)),
                ("output.weight", GGML_TYPE_Q8_0, (6144, 154880)),
                ("blk.0.attn_norm.weight", GGML_TYPE_F32, (6144,)),
                ("blk.0.attn_q_a.weight", GGML_TYPE_Q8_0, (6144, 2048)),
                ("blk.0.attn_q_a_norm.weight", GGML_TYPE_F32, (2048,)),
                ("blk.0.attn_q_b.weight", GGML_TYPE_Q8_0, (2048, 16384)),
                ("blk.0.attn_kv_a_mqa.weight", GGML_TYPE_Q8_0, (6144, 576)),
                ("blk.0.attn_kv_a_norm.weight", GGML_TYPE_F32, (512,)),
                ("blk.0.attn_k_b.weight", GGML_TYPE_Q8_0, (192, 512, 64)),
                ("blk.0.attn_v_b.weight", GGML_TYPE_Q8_0, (512, 256, 64)),
                ("blk.0.attn_output.weight", GGML_TYPE_Q8_0, (16384, 6144)),
                ("blk.0.indexer.attn_k.weight", GGML_TYPE_Q8_0, (6144, 128)),
                ("blk.0.indexer.attn_q_b.weight", GGML_TYPE_Q8_0, (2048, 4096)),
                ("blk.0.indexer.k_norm.bias", GGML_TYPE_F32, (128,)),
                ("blk.0.indexer.k_norm.weight", GGML_TYPE_F32, (128,)),
                ("blk.0.indexer.proj.weight", GGML_TYPE_Q8_0, (6144, 32)),
                ("blk.0.ffn_norm.weight", GGML_TYPE_F32, (6144,)),
                ("blk.0.ffn_gate.weight", GGML_TYPE_Q8_0, (6144, 12288)),
                ("blk.0.ffn_up.weight", GGML_TYPE_Q8_0, (6144, 12288)),
                ("blk.0.ffn_down.weight", GGML_TYPE_Q8_0, (12288, 6144)),
                ("blk.3.ffn_norm.weight", GGML_TYPE_F32, (6144,)),
                ("blk.3.ffn_gate_inp.weight", GGML_TYPE_F16, (6144, 256)),
                ("blk.3.exp_probs_b.bias", GGML_TYPE_F32, (256,)),
                ("blk.3.ffn_gate_exps.weight", GGML_TYPE_Q2_K, (6144, 2048, 256)),
                ("blk.3.ffn_up_exps.weight", GGML_TYPE_Q2_K, (6144, 2048, 256)),
                ("blk.3.ffn_down_exps.weight", GGML_TYPE_Q2_K, (2048, 6144, 256)),
                ("blk.3.ffn_gate_shexp.weight", GGML_TYPE_Q8_0, (6144, 2048)),
                ("blk.3.ffn_up_shexp.weight", GGML_TYPE_Q8_0, (6144, 2048)),
                ("blk.3.ffn_down_shexp.weight", GGML_TYPE_Q8_0, (2048, 6144)),
                ("blk.78.eh_proj.weight", GGML_TYPE_F16, (12288, 6144)),
                ("blk.78.enorm.weight", GGML_TYPE_F32, (6144,)),
                ("blk.78.hnorm.weight", GGML_TYPE_F32, (6144,)),
                ("blk.78.shared_head.norm.weight", GGML_TYPE_F32, (6144,)),
        )
        layout_model = Path(tmp) / "glm-dsa-layout.gguf"
        write_minimal_glm_dsa(
            layout_model,
            tensor_names=layout_tensors,
        )
        layout = run([str(ds4), "--inspect", "-m", str(layout_model)], 0)
        require(layout, "glm-dsa ds4-native tensor layout:")
        require(layout, "status: recognized tensors match ds4-native layout")

        iq2_layout_tensors = tuple(
            (name, GGML_TYPE_IQ2_XXS, dims)
            if name in ("blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight")
            else (name, type_id, dims)
            for name, type_id, dims in layout_tensors
        )
        iq2_layout_model = Path(tmp) / "glm-dsa-layout-iq2gateup.gguf"
        write_minimal_glm_dsa(
            iq2_layout_model,
            tensor_names=iq2_layout_tensors,
        )
        iq2_layout = run([str(ds4), "--inspect", "-m", str(iq2_layout_model)], 0)
        require(iq2_layout, "glm-dsa ds4-native tensor layout:")
        require(iq2_layout, "status: recognized tensors match ds4-native layout")

    print("GLM-DSA inspect/reject test: PASS")


if __name__ == "__main__":
    main()
