#!/usr/bin/env python3
import importlib.util
import sys
from pathlib import Path


def load_planner():
    root = Path(__file__).resolve().parents[1]
    path = root / "gguf-tools" / "glm_dsa_plan.py"
    spec = importlib.util.spec_from_file_location("glm_dsa_plan", path)
    if spec is None or spec.loader is None:
        raise AssertionError("could not import glm_dsa_plan.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def require_equal(actual, expected):
    if actual != expected:
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def main():
    planner = load_planner()

    mapping_cases = (
        ("model.embed_tokens.weight", ("token_embd.weight", None)),
        ("model.norm.weight", ("output_norm.weight", None)),
        ("lm_head.weight", ("output.weight", None)),
        ("model.layers.3.mlp.experts.42.gate_proj.weight", ("blk.3.ffn_gate_exps.weight", 42)),
        ("model.layers.3.mlp.experts.42.up_proj.weight", ("blk.3.ffn_up_exps.weight", 42)),
        ("model.layers.3.mlp.experts.42.down_proj.weight", ("blk.3.ffn_down_exps.weight", 42)),
        ("model.layers.7.self_attn.q_a_proj.weight", ("blk.7.attn_q_a.weight", None)),
        ("model.layers.7.self_attn.indexer.weights_proj.weight", ("blk.7.indexer.proj.weight", None)),
        ("model.layers.7.mlp.gate.e_score_correction_bias", ("blk.7.exp_probs_b.bias", None)),
        ("model.layers.78.shared_head.norm.weight", ("blk.78.shared_head.norm.weight", None)),
        ("model.layers.7.self_attn.kv_b_proj.weight", ("UNMAPPED", None)),
    )
    for hf_name, expected in mapping_cases:
        require_equal(planner.gguf_name_for_hf_tensor(hf_name), expected)

    tensors = (
        planner.HFTensorSize(
            name="model.layers.3.mlp.experts.42.gate_proj.weight",
            dtype="BF16",
            shape=(2048, 6144),
            elements=2048 * 6144,
            bytes=2048 * 6144 * 2,
            family="base_routed_expert",
        ),
        planner.HFTensorSize(
            name="model.layers.7.self_attn.kv_b_proj.weight",
            dtype="BF16",
            shape=(28672, 512),
            elements=28672 * 512,
            bytes=28672 * 512 * 2,
            family="base_attention",
        ),
    )
    rows = planner.build_runtime_recipe(tensors, "ds4-native-64g")
    require_equal(rows[0].gguf_name, "blk.3.ffn_gate_exps.weight")
    require_equal(rows[0].gguf_expert, 42)
    require_equal(rows[0].mapping_ok, True)
    require_equal(rows[1].gguf_name, "UNMAPPED")
    require_equal(rows[1].gguf_expert, None)
    require_equal(rows[1].mapping_ok, False)

    print("GLM-DSA planner test: PASS")


if __name__ == "__main__":
    main()
