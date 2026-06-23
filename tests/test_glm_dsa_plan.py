#!/usr/bin/env python3
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path


GGUF_STRING = 8
GGUF_UINT32 = 4


def pack_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)


def write_source_gguf(path):
    kvs = [
        kv_string("general.architecture", "glm-dsa"),
        kv_u32("general.alignment", 32),
        kv_u32("split.count", 6),
        kv_u32("split.no", 0),
        kv_u32("split.tensors.count", 1809),
    ]
    with path.open("wb") as fp:
        fp.write(b"GGUF")
        fp.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for kv in kvs:
            fp.write(kv)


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


def fake_shape(planner):
    return planner.GLMShape(
        hidden_size=256,
        vocab_size=320,
        num_hidden_layers=8,
        nextn_layers=0,
        attention_heads=2,
        first_dense_layers=3,
        intermediate_size=512,
        moe_intermediate_size=64,
        routed_experts=2,
        active_experts=2,
        shared_experts=1,
        index_heads=2,
        index_head_dim=16,
        index_topk=32,
        index_topk_freq=4,
        index_skip_topk_offset=3,
        index_share_for_mtp_iteration=True,
        indexer_rope_interleave=True,
        max_position_embeddings=1024,
        q_lora_rank=128,
        kv_lora_rank=32,
        qk_head_dim=96,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=32,
        rope_theta=8000000,
        rope_interleave=True,
    )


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

    profile = planner.summarize_expert_profile({
        "source": "ds4 GLM-DSA diagnostic expert profile",
        "layers": 8,
        "experts": 16,
        "expert_used": 2,
        "layer_records": 12,
        "selections": 24,
        "cache_summary": [
            {"n": 1, "hit_rate": 0.10, "weighted_hit_rate": 0.20},
            {"n": 4, "hit_rate": 0.40, "weighted_hit_rate": 0.50},
            {"n": 8, "hit_rate": 0.60, "weighted_hit_rate": 0.70},
        ],
        "layers_detail": [
            {"layer": 0, "records": 0},
            {"layer": 3, "records": 4},
            {"layer": 4, "records": 4},
            {"layer": 5, "records": 4},
        ],
    })
    require_equal(profile.active_layers, 3)
    require_equal(profile.first_active_layer, 3)
    require_equal(profile.last_active_layer, 5)
    budget = planner.budget_expert_profile(profile, 1500, 100.0)
    if budget is None:
        raise AssertionError("expected expert profile budget")
    require_equal(budget.cache_entries, 15)
    require_equal(budget.entries_per_active_layer, 5)
    require_equal(budget.selected_n, 4)
    require_equal(round(budget.weighted_hit_rate, 2), 0.50)

    tensors = (
        planner.HFTensorSize(
            name="model.layers.3.mlp.experts.0.gate_proj.weight",
            dtype="BF16",
            shape=(64, 256),
            elements=64 * 256,
            bytes=64 * 256 * 2,
            family="base_routed_expert",
        ),
        planner.HFTensorSize(
            name="model.layers.3.mlp.experts.1.gate_proj.weight",
            dtype="BF16",
            shape=(64, 256),
            elements=64 * 256,
            bytes=64 * 256 * 2,
            family="base_routed_expert",
        ),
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
    recipe_rows = planner.build_runtime_recipe(tensors, "ds4-native-64g")
    expert_42 = next(row for row in recipe_rows if row.name.endswith(".42.gate_proj.weight"))
    kv_b = next(row for row in recipe_rows if row.name.endswith("kv_b_proj.weight"))
    require_equal(expert_42.gguf_name, "blk.3.ffn_gate_exps.weight")
    require_equal(expert_42.gguf_expert, 42)
    require_equal(expert_42.type_id, 10)
    require_equal(expert_42.mapping_ok, True)
    require_equal(kv_b.gguf_name, "UNMAPPED")
    require_equal(kv_b.gguf_expert, None)
    require_equal(kv_b.mapping_ok, False)

    iq2_recipe_rows = planner.build_runtime_recipe(tensors, "ds4-native-64g-iq2gateup")
    iq2_expert_42 = next(row for row in iq2_recipe_rows if row.name.endswith(".42.gate_proj.weight"))
    require_equal(iq2_expert_42.type_id, 16)
    require_equal(iq2_expert_42.runtime_ok, True)
    require_equal(iq2_expert_42.quantizer_ok, True)

    output_tensors = (
        planner.HFTensorSize(
            name="model.layers.3.mlp.experts.0.gate_proj.weight",
            dtype="BF16",
            shape=(64, 256),
            elements=64 * 256,
            bytes=64 * 256 * 2,
            family="base_routed_expert",
        ),
        planner.HFTensorSize(
            name="model.layers.3.mlp.experts.1.gate_proj.weight",
            dtype="BF16",
            shape=(64, 256),
            elements=64 * 256,
            bytes=64 * 256 * 2,
            family="base_routed_expert",
        ),
        planner.HFTensorSize(
            name="model.layers.3.self_attn.kv_b_proj.weight",
            dtype="BF16",
            shape=(192, 32),
            elements=192 * 32,
            bytes=192 * 32 * 2,
            family="base_attention",
        ),
    )
    output_rows = planner.build_runtime_gguf_plan(output_tensors, "ds4-native-64g", fake_shape(planner))
    by_name = {row.name: row for row in output_rows}
    require_equal(sorted(by_name), [
        "blk.3.attn_k_b.weight",
        "blk.3.attn_v_b.weight",
        "blk.3.ffn_gate_exps.weight",
    ])
    require_equal(by_name["blk.3.ffn_gate_exps.weight"].transform, "merge_experts")
    require_equal(by_name["blk.3.ffn_gate_exps.weight"].source_count, 2)
    require_equal(by_name["blk.3.ffn_gate_exps.weight"].shape, (256, 64, 2))
    require_equal(by_name["blk.3.attn_k_b.weight"].transform, "split_kv_b_k")
    require_equal(by_name["blk.3.attn_k_b.weight"].shape, (64, 32, 2))
    require_equal(by_name["blk.3.attn_v_b.weight"].transform, "split_kv_b_v")
    require_equal(by_name["blk.3.attn_v_b.weight"].shape, (32, 32, 2))

    iq2_output_rows = planner.build_runtime_gguf_plan(
        output_tensors, "ds4-native-64g-iq2gateup", fake_shape(planner)
    )
    iq2_by_name = {row.name: row for row in iq2_output_rows}
    require_equal(iq2_by_name["blk.3.ffn_gate_exps.weight"].type_id, 16)
    require_equal(iq2_by_name["blk.3.ffn_gate_exps.weight"].runtime_ok, True)

    with tempfile.TemporaryDirectory(prefix="glm-dsa-plan-") as tmp:
        source = Path(tmp) / "source.gguf"
        out = Path(tmp) / "runtime-template.gguf"
        write_source_gguf(source)
        planner.write_runtime_gguf_template(out, source, output_rows, fake_shape(planner))
        meta = planner.parse_gguf_metadata(out)
        require_equal(meta.version, 3)
        require_equal(meta.tensor_count, 3)
        require_equal(meta.values["general.architecture"], "glm-dsa")
        require_equal("split.count" in meta.values, False)
        require_equal(meta.values["glm-dsa.attention.indexer.top_k_freq"], 4)
        require_equal(meta.values["glm-dsa.attention.indexer.skip_top_k_offset"], 3)
        require_equal(meta.values["glm-dsa.attention.indexer.share_for_mtp_iteration"], True)
        require_equal(meta.values["glm-dsa.attention.indexer.rope_interleave"], True)
        require_equal(meta.values["glm-dsa.rope.interleave"], True)
        require_equal(tuple(t.name for t in meta.tensors), tuple(sorted(by_name)))
        require_equal(meta.tensors[0].dims, by_name[meta.tensors[0].name].shape)

    print("GLM-DSA planner test: PASS")


if __name__ == "__main__":
    main()
