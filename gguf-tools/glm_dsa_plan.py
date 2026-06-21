#!/usr/bin/env python3
"""Inspect GLM-DSA metadata and estimate DS4-style streaming budgets.

This is intentionally an analysis tool, not a runtime.  GLM-5.x is large enough
that a useful port needs byte accounting before kernel work starts.  The tool
reads a Hugging Face config, an optional safetensors index, and an optional GGUF
metadata shard, then reports whether a given RAM/cache budget is plausible.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO


GIB = 1024**3

GGUF_VALUE_UINT8 = 0
GGUF_VALUE_INT8 = 1
GGUF_VALUE_UINT16 = 2
GGUF_VALUE_INT16 = 3
GGUF_VALUE_UINT32 = 4
GGUF_VALUE_INT32 = 5
GGUF_VALUE_FLOAT32 = 6
GGUF_VALUE_BOOL = 7
GGUF_VALUE_STRING = 8
GGUF_VALUE_ARRAY = 9
GGUF_VALUE_UINT64 = 10
GGUF_VALUE_INT64 = 11
GGUF_VALUE_FLOAT64 = 12

GGUF_SCALAR_SIZES = {
    GGUF_VALUE_UINT8: 1,
    GGUF_VALUE_INT8: 1,
    GGUF_VALUE_UINT16: 2,
    GGUF_VALUE_INT16: 2,
    GGUF_VALUE_UINT32: 4,
    GGUF_VALUE_INT32: 4,
    GGUF_VALUE_FLOAT32: 4,
    GGUF_VALUE_BOOL: 1,
    GGUF_VALUE_UINT64: 8,
    GGUF_VALUE_INT64: 8,
    GGUF_VALUE_FLOAT64: 8,
}

GGUF_TENSOR_TYPES = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 40),
    10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110),
    12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210),
    15: ("q8_k", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 110),
    20: ("iq4_nl", 256, 50),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
}

DS4_STREAM_ROUTED_GATE_UP_TYPES = {
    10,  # q2_k
    12,  # q4_k
    16,  # iq2_xxs
}

DS4_STREAM_ROUTED_DOWN_TYPES = {
    10,  # q2_k
    11,  # q3_k
    12,  # q4_k
}

DS4_RESIDENT_RUNTIME_TYPES = {
    0,  # f32
    1,  # f16
    8,  # q8_0
}

DS4_QUANTIZER_OUTPUT_TYPES = {
    0,   # f32
    1,   # f16
    8,   # q8_0
    10,  # q2_k
    12,  # q4_k
    16,  # iq2_xxs
    30,  # bf16
}

RUNTIME_RECIPES = {
    "none",
    "ds4-native-64g",
    "ds4-native-64g-q4down",
}

HF_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
HF_LAYER_TENSOR_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
HF_EXPERT_TENSOR_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
GGUF_LAYER_RE = re.compile(r"^blk\.(\d+)\.")

FETCH_RETRIES = 8
FETCH_TIMEOUT = 30

FAMILY_BPW_PRESETS = {
    "none": {},
    "64g-capacity": {
        "base_attention": 8.0,
        "base_dense_mlp": 8.0,
        "base_indexer": 8.0,
        "base_router": 16.0,
        "base_shared_expert": 8.0,
        "embed_or_lm_head": 8.0,
        "final_norm": 16.0,
        "mtp_attention": 8.0,
        "mtp_indexer": 8.0,
        "mtp_norm": 16.0,
        "mtp_other": 8.0,
        "mtp_router": 16.0,
        "mtp_shared_expert": 8.0,
        "base_norm": 16.0,
    },
}


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    dims: tuple[int, ...]
    type_id: int
    rel_offset: int
    elements: int
    bytes: int


@dataclass(frozen=True)
class GGUFMetadata:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    values: dict[str, Any]
    tensors: tuple[GGUFTensor, ...]
    data_start: int


@dataclass(frozen=True)
class GLMShape:
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    nextn_layers: int
    attention_heads: int
    first_dense_layers: int
    intermediate_size: int
    moe_intermediate_size: int
    routed_experts: int
    active_experts: int
    shared_experts: int
    index_heads: int
    index_head_dim: int
    index_topk: int
    index_topk_freq: int
    index_skip_topk_offset: int
    index_share_for_mtp_iteration: bool
    indexer_rope_interleave: bool
    max_position_embeddings: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: int
    rope_interleave: bool

    @property
    def moe_layers(self) -> int:
        return max(0, self.num_hidden_layers - self.first_dense_layers)

    @property
    def block_count_with_mtp(self) -> int:
        return self.num_hidden_layers + self.nextn_layers


@dataclass(frozen=True)
class ParamPlan:
    base_routed_layers: int
    routed_layers_from_index: int | None
    routed_layers_accounted: int
    mtp_routed_layers: int
    base_routed_params: int
    mtp_routed_params: int
    routed_params: int
    active_routed_params_per_base_token: int
    dense_mlp_params: int
    embed_params: int
    lm_head_params: int
    total_params_from_index: int | None
    non_routed_params: int


@dataclass(frozen=True)
class HFTensorInventory:
    total_tensors: int
    family_counts: dict[str, int]
    layer_ids: tuple[int, ...]
    routed_layer_ids: tuple[int, ...]
    shared_layer_ids: tuple[int, ...]
    routed_tensor_count: int
    routed_tensor_remainder: int
    routed_layers_exact: int | None
    missing_base_routed_layers: tuple[int, ...]
    mtp_routed_layers: tuple[int, ...]


@dataclass(frozen=True)
class HFTensorSize:
    name: str
    dtype: str
    shape: tuple[int, ...]
    elements: int
    bytes: int
    family: str


@dataclass
class HFFamilySize:
    tensors: int = 0
    elements: int = 0
    bytes: int = 0


@dataclass(frozen=True)
class ExpertProfileCachePoint:
    n: int
    hit_rate: float
    weighted_hit_rate: float


@dataclass(frozen=True)
class ExpertProfileSummary:
    source: str
    layers: int
    experts: int
    expert_used: int
    layer_records: int
    selections: int
    active_layers: int
    first_active_layer: int | None
    last_active_layer: int | None
    cache_points: tuple[ExpertProfileCachePoint, ...]


@dataclass(frozen=True)
class ExpertProfileBudget:
    cache_entries: int
    entries_per_active_layer: int
    selected_n: int
    hit_rate: float
    weighted_hit_rate: float
    active_layer_coverage: float


@dataclass(frozen=True)
class QuantPolicySummary:
    full_bytes: float
    routed_bytes: float
    non_routed_bytes: float
    base_non_routed_bytes: float
    mtp_non_routed_bytes: float


@dataclass(frozen=True)
class RuntimeRecipeTensor:
    name: str
    gguf_name: str
    gguf_expert: int | None
    family: str
    source_dtype: str
    shape: tuple[int, ...]
    elements: int
    source_bytes: int
    type_id: int
    target_bytes: int
    runtime_ok: bool
    quantizer_ok: bool
    block_ok: bool
    mapping_ok: bool


@dataclass(frozen=True)
class RuntimeGGUFTensor:
    name: str
    family: str
    source_count: int
    transform: str
    type_id: int
    shape: tuple[int, ...]
    elements: int
    target_bytes: int
    runtime_ok: bool
    quantizer_ok: bool
    block_ok: bool


def die(msg: str) -> None:
    raise SystemExit(f"error: {msg}")


def parse_bytes(text: str) -> int:
    s = text.strip().lower()
    units = {
        "b": 1,
        "kb": 1000,
        "mb": 1000**2,
        "gb": 1000**3,
        "tb": 1000**4,
        "kib": 1024,
        "mib": 1024**2,
        "gib": 1024**3,
        "tib": 1024**4,
    }
    for unit in sorted(units, key=len, reverse=True):
        if s.endswith(unit):
            return int(float(s[: -len(unit)].strip()) * units[unit])
    return int(float(s))


def parse_number_list(text: str, cast: type = float) -> list[Any]:
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(cast(item))
    if not out:
        die("empty numeric list")
    return out


def parse_family_bpw(raw: str) -> tuple[str, float]:
    if "=" not in raw:
        die(f"bad family bpw override {raw!r}; expected family=bpw")
    family, value = raw.split("=", 1)
    family = family.strip()
    if not family:
        die(f"bad family bpw override {raw!r}; empty family")
    try:
        bpw = float(value)
    except ValueError:
        die(f"bad family bpw override {raw!r}; bpw is not numeric")
    if bpw <= 0.0:
        die(f"bad family bpw override {raw!r}; bpw must be positive")
    return family, bpw


def fmt_bytes(n: float | int) -> str:
    return f"{float(n) / GIB:.2f} GiB"


def fmt_params(n: float | int) -> str:
    return f"{float(n) / 1e9:.3f}B"


def fmt_mib(n: float | int) -> str:
    return f"{float(n) / (1024**2):.2f} MiB"


def summarize_expert_profile(data: dict[str, Any]) -> ExpertProfileSummary:
    layers_detail = data.get("layers_detail", [])
    if not isinstance(layers_detail, list):
        die("expert profile layers_detail is not a list")
    active_layers = [
        int(layer.get("layer", -1))
        for layer in layers_detail
        if isinstance(layer, dict) and int(layer.get("records", 0)) > 0
    ]

    cache_points: list[ExpertProfileCachePoint] = []
    for row in data.get("cache_summary", []):
        if not isinstance(row, dict):
            continue
        cache_points.append(
            ExpertProfileCachePoint(
                n=int(row.get("n", 0)),
                hit_rate=float(row.get("hit_rate", 0.0)),
                weighted_hit_rate=float(row.get("weighted_hit_rate", 0.0)),
            )
        )
    cache_points = [point for point in cache_points if point.n > 0]
    cache_points.sort(key=lambda point: point.n)

    return ExpertProfileSummary(
        source=str(data.get("source", "unknown")),
        layers=int(data.get("layers", 0)),
        experts=int(data.get("experts", 0)),
        expert_used=int(data.get("expert_used", 0)),
        layer_records=int(data.get("layer_records", 0)),
        selections=int(data.get("selections", 0)),
        active_layers=len(active_layers),
        first_active_layer=min(active_layers) if active_layers else None,
        last_active_layer=max(active_layers) if active_layers else None,
        cache_points=tuple(cache_points),
    )


def load_expert_profile(path: Path) -> ExpertProfileSummary:
    return summarize_expert_profile(json.loads(path.read_text()))


def budget_expert_profile(
    profile: ExpertProfileSummary,
    expert_cache_bytes: int,
    expert_entry_bytes: float,
) -> ExpertProfileBudget | None:
    if (
        profile.active_layers <= 0
        or profile.experts <= 0
        or not profile.cache_points
        or expert_cache_bytes <= 0
        or expert_entry_bytes <= 0
    ):
        return None

    cache_entries = int(expert_cache_bytes // expert_entry_bytes)
    entries_per_layer = cache_entries // profile.active_layers
    selected = profile.cache_points[0]
    for point in profile.cache_points:
        if point.n <= entries_per_layer:
            selected = point
        else:
            break
    coverage = min(
        1.0,
        cache_entries / float(profile.active_layers * profile.experts),
    )
    return ExpertProfileBudget(
        cache_entries=cache_entries,
        entries_per_active_layer=entries_per_layer,
        selected_n=selected.n,
        hit_rate=selected.hit_rate,
        weighted_hit_rate=selected.weighted_hit_rate,
        active_layer_coverage=coverage,
    )


def tensor_type_name(type_id: int) -> str:
    info = GGUF_TENSOR_TYPES.get(type_id)
    return info[0] if info else f"unknown:{type_id}"


def tensor_nbytes(type_id: int, elements: int) -> int:
    info = GGUF_TENSOR_TYPES.get(type_id)
    if not info:
        return 0
    _, block_elems, block_bytes = info
    blocks = (elements + block_elems - 1) // block_elems
    return blocks * block_bytes


def tensor_type_bpw(type_id: int) -> float:
    info = GGUF_TENSOR_TYPES.get(type_id)
    if not info:
        return 0.0
    _, block_elems, block_bytes = info
    return block_bytes * 8.0 / block_elems


def align_up(value: int, align: int) -> int:
    if align <= 0:
        return value
    return ((value + align - 1) // align) * align


def layer_id_from_hf_name(name: str) -> int | None:
    m = HF_LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def layer_id_from_gguf_name(name: str) -> int | None:
    m = GGUF_LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def is_url(path: str) -> bool:
    return path.startswith("http://") or path.startswith("https://")


def read_text(path_or_url: str) -> str:
    if is_url(path_or_url):
        req = urllib.request.Request(
            path_or_url,
            headers={"User-Agent": "ds4-glm-dsa-plan/1"},
        )
        last_error: Exception | None = None
        for attempt in range(FETCH_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
                    return resp.read().decode("utf-8")
            except Exception as exc:
                last_error = exc
                if attempt == FETCH_RETRIES - 1:
                    break
                time.sleep(min(10.0, 0.5 * (attempt + 1)))
        die(f"failed to fetch {path_or_url}: {last_error}")
    return Path(path_or_url).read_text()


def load_json(path_or_url: str) -> dict[str, Any]:
    return json.loads(read_text(path_or_url))


def read_byte_range(path_or_url: str, start: int, n_bytes: int) -> bytes:
    if n_bytes <= 0:
        return b""
    if is_url(path_or_url):
        req = urllib.request.Request(
            path_or_url,
            headers={
                "Range": f"bytes={start}-{start + n_bytes - 1}",
                "User-Agent": "ds4-glm-dsa-plan/1",
            },
        )
        last_error: Exception | None = None
        for attempt in range(FETCH_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
                    if getattr(resp, "status", None) != 206:
                        die(f"server did not honor Range while fetching {path_or_url}")
                    data = resp.read()
                    if len(data) != n_bytes:
                        die(f"short ranged read from {path_or_url}")
                    return data
            except Exception as exc:
                last_error = exc
                if attempt == FETCH_RETRIES - 1:
                    break
                time.sleep(min(10.0, 0.5 * (attempt + 1)))
        die(f"failed to fetch byte range from {path_or_url}: {last_error}")

    with Path(path_or_url).open("rb") as src:
        src.seek(start)
        return read_exact(src, n_bytes)


def shard_ref_from_index_ref(index_ref: str, shard: str) -> str:
    if is_url(index_ref):
        base = index_ref.rsplit("/", 1)[0]
        base = base.replace("/raw/", "/resolve/", 1)
        return f"{base}/{urllib.parse.quote(shard)}"
    return str(Path(index_ref).parent / shard)


def safetensors_dtype_size(dtype: str) -> int:
    sizes = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
    if dtype not in sizes:
        die(f"unsupported safetensors dtype {dtype}")
    return sizes[dtype]


def read_safetensors_header(path_or_url: str) -> dict[str, Any]:
    header_len = struct.unpack("<Q", read_byte_range(path_or_url, 0, 8))[0]
    if header_len > 512 * 1024 * 1024:
        die(f"safetensors header is unexpectedly large in {path_or_url}")
    return json.loads(read_byte_range(path_or_url, 8, header_len).decode("utf-8"))


def read_exact(src: BinaryIO, n_bytes: int) -> bytes:
    data = src.read(n_bytes)
    if len(data) != n_bytes:
        raise EOFError("short read while parsing GGUF")
    return data


def read_u32(src: BinaryIO) -> int:
    return struct.unpack("<I", read_exact(src, 4))[0]


def read_u64(src: BinaryIO) -> int:
    return struct.unpack("<Q", read_exact(src, 8))[0]


def write_u32(dst: BinaryIO, value: int) -> None:
    dst.write(struct.pack("<I", value))


def write_u64(dst: BinaryIO, value: int) -> None:
    dst.write(struct.pack("<Q", value))


def read_string(src: BinaryIO) -> str:
    n = read_u64(src)
    return read_exact(src, n).decode("utf-8", "replace")


def write_string(dst: BinaryIO, value: str) -> None:
    raw = value.encode("utf-8")
    write_u64(dst, len(raw))
    dst.write(raw)


def gguf_kv_u32(key: str, value: int) -> bytes:
    raw_key = key.encode("utf-8")
    return (
        struct.pack("<Q", len(raw_key))
        + raw_key
        + struct.pack("<II", GGUF_VALUE_UINT32, value)
    )


def gguf_kv_bool(key: str, value: bool) -> bytes:
    raw_key = key.encode("utf-8")
    return (
        struct.pack("<Q", len(raw_key))
        + raw_key
        + struct.pack("<IB", GGUF_VALUE_BOOL, int(value))
    )


def string_record_size(value: str) -> int:
    return 8 + len(value.encode("utf-8"))


def skip_value(src: BinaryIO, value_type: int) -> Any:
    if value_type == GGUF_VALUE_UINT8:
        return struct.unpack("<B", read_exact(src, 1))[0]
    if value_type == GGUF_VALUE_INT8:
        return struct.unpack("<b", read_exact(src, 1))[0]
    if value_type == GGUF_VALUE_UINT16:
        return struct.unpack("<H", read_exact(src, 2))[0]
    if value_type == GGUF_VALUE_INT16:
        return struct.unpack("<h", read_exact(src, 2))[0]
    if value_type == GGUF_VALUE_UINT32:
        return read_u32(src)
    if value_type == GGUF_VALUE_INT32:
        return struct.unpack("<i", read_exact(src, 4))[0]
    if value_type == GGUF_VALUE_FLOAT32:
        return struct.unpack("<f", read_exact(src, 4))[0]
    if value_type == GGUF_VALUE_BOOL:
        return bool(struct.unpack("<B", read_exact(src, 1))[0])
    if value_type == GGUF_VALUE_STRING:
        return read_string(src)
    if value_type == GGUF_VALUE_UINT64:
        return read_u64(src)
    if value_type == GGUF_VALUE_INT64:
        return struct.unpack("<q", read_exact(src, 8))[0]
    if value_type == GGUF_VALUE_FLOAT64:
        return struct.unpack("<d", read_exact(src, 8))[0]
    if value_type == GGUF_VALUE_ARRAY:
        elem_type = read_u32(src)
        n_items = read_u64(src)
        if elem_type in GGUF_SCALAR_SIZES and n_items > 16:
            sample = [skip_value(src, elem_type) for _ in range(8)]
            src.seek((n_items - 8) * GGUF_SCALAR_SIZES[elem_type], 1)
            return {"array_type": elem_type, "len": n_items, "sample": sample}
        if elem_type == GGUF_VALUE_STRING and n_items > 16:
            sample = [read_string(src) for _ in range(8)]
            for _ in range(n_items - 8):
                read_string(src)
            return {"array_type": elem_type, "len": n_items, "sample": sample}
        return [skip_value(src, elem_type) for _ in range(n_items)]
    die(f"unsupported GGUF value type {value_type}")


def parse_gguf_metadata(path: Path) -> GGUFMetadata:
    with path.open("rb") as src:
        if read_exact(src, 4) != b"GGUF":
            die(f"{path} is not a GGUF file")
        version = read_u32(src)
        tensor_count = read_u64(src)
        kv_count = read_u64(src)
        values: dict[str, Any] = {}
        for _ in range(kv_count):
            key = read_string(src)
            value_type = read_u32(src)
            values[key] = skip_value(src, value_type)
        tensors: list[GGUFTensor] = []
        for _ in range(tensor_count):
            name = read_string(src)
            ndim = read_u32(src)
            if ndim == 0 or ndim > 4:
                die(f"{path} has tensor {name!r} with unsupported ndim={ndim}")
            dims = tuple(read_u64(src) for _ in range(ndim))
            type_id = read_u32(src)
            rel_offset = read_u64(src)
            elements = math.prod(dims)
            tensors.append(
                GGUFTensor(
                    name=name,
                    dims=dims,
                    type_id=type_id,
                    rel_offset=rel_offset,
                    elements=elements,
                    bytes=tensor_nbytes(type_id, elements),
                )
            )
        alignment = int(values.get("general.alignment", 32))
        data_start = align_up(src.tell(), alignment)
    return GGUFMetadata(
        path=path,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        values=values,
        tensors=tuple(tensors),
        data_start=data_start,
    )


def read_gguf_kv_records(path: Path, drop_prefixes: tuple[str, ...]) -> tuple[int, tuple[tuple[str, bytes], ...], int]:
    records: list[tuple[str, bytes]] = []
    alignment = 32
    with path.open("rb") as src:
        if read_exact(src, 4) != b"GGUF":
            die(f"{path} is not a GGUF file")
        version = read_u32(src)
        tensor_count = read_u64(src)
        kv_count = read_u64(src)
        for _ in range(kv_count):
            rec_start = src.tell()
            key = read_string(src)
            value_type = read_u32(src)
            value = skip_value(src, value_type)
            rec_end = src.tell()
            if key == "general.alignment":
                try:
                    alignment = int(value)
                except (TypeError, ValueError):
                    alignment = 32
            if any(key.startswith(prefix) for prefix in drop_prefixes):
                continue
            src.seek(rec_start)
            records.append((key, read_exact(src, rec_end - rec_start)))
            src.seek(rec_end)
        for _ in range(tensor_count):
            read_string(src)
            ndim = read_u32(src)
            src.seek(ndim * 8 + 4 + 8, 1)
    return version, tuple(records), alignment


def cfg_int(cfg: dict[str, Any], name: str, default: int | None = None) -> int:
    if name in cfg and cfg[name] is not None:
        return int(cfg[name])
    if default is not None:
        return default
    die(f"config is missing {name}")


def cfg_bool(cfg: dict[str, Any], name: str, default: bool = False) -> bool:
    value = cfg.get(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes"}
    return bool(value)


def shape_from_config(cfg: dict[str, Any]) -> GLMShape:
    return GLMShape(
        hidden_size=cfg_int(cfg, "hidden_size"),
        vocab_size=cfg_int(cfg, "vocab_size"),
        num_hidden_layers=cfg_int(cfg, "num_hidden_layers"),
        nextn_layers=cfg_int(cfg, "num_nextn_predict_layers", 0),
        attention_heads=cfg_int(cfg, "num_attention_heads", 0),
        first_dense_layers=cfg_int(cfg, "first_k_dense_replace", 0),
        intermediate_size=cfg_int(cfg, "intermediate_size"),
        moe_intermediate_size=cfg_int(cfg, "moe_intermediate_size"),
        routed_experts=cfg_int(cfg, "n_routed_experts"),
        active_experts=cfg_int(cfg, "num_experts_per_tok"),
        shared_experts=cfg_int(cfg, "n_shared_experts", 0),
        index_heads=cfg_int(cfg, "index_n_heads", 0),
        index_head_dim=cfg_int(cfg, "index_head_dim", 0),
        index_topk=cfg_int(cfg, "index_topk", 0),
        index_topk_freq=cfg_int(cfg, "index_topk_freq", 1),
        index_skip_topk_offset=cfg_int(cfg, "index_skip_topk_offset", 0),
        index_share_for_mtp_iteration=cfg_bool(cfg, "index_share_for_mtp_iteration"),
        indexer_rope_interleave=cfg_bool(cfg, "indexer_rope_interleave"),
        max_position_embeddings=cfg_int(cfg, "max_position_embeddings", 0),
        q_lora_rank=cfg_int(cfg, "q_lora_rank", 0),
        kv_lora_rank=cfg_int(cfg, "kv_lora_rank", 0),
        qk_head_dim=cfg_int(cfg, "qk_head_dim", 0),
        qk_nope_head_dim=cfg_int(cfg, "qk_nope_head_dim", 0),
        qk_rope_head_dim=cfg_int(cfg, "qk_rope_head_dim", 0),
        v_head_dim=cfg_int(cfg, "v_head_dim", 0),
        rope_theta=int(cfg.get("rope_parameters", {}).get("rope_theta", 0)),
        rope_interleave=cfg_bool(cfg, "rope_interleave"),
    )


def infer_routed_layers_from_index(shape: GLMShape, index: dict[str, Any] | None) -> int | None:
    if not index:
        return None
    routed_tensors = sum(
        1
        for name in index.get("weight_map", {})
        if ".mlp.experts." in name
    )
    denom = shape.routed_experts * 3
    if denom == 0 or routed_tensors == 0:
        return None
    if routed_tensors % denom != 0:
        return math.ceil(routed_tensors / denom)
    return routed_tensors // denom


def plan_params(shape: GLMShape, index: dict[str, Any] | None) -> ParamPlan:
    embed_params = shape.vocab_size * shape.hidden_size
    lm_head_params = embed_params
    dense_mlp_params = (
        shape.first_dense_layers
        * 3
        * shape.hidden_size
        * shape.intermediate_size
    )
    base_routed_layers = shape.moe_layers
    routed_layers_from_index = infer_routed_layers_from_index(shape, index)
    routed_layers_accounted = (
        routed_layers_from_index
        if routed_layers_from_index is not None
        else shape.moe_layers + shape.nextn_layers
    )
    mtp_routed_layers = max(0, routed_layers_accounted - base_routed_layers)
    params_per_routed_layer = (
        shape.routed_experts
        * 3
        * shape.hidden_size
        * shape.moe_intermediate_size
    )
    base_routed_params = base_routed_layers * params_per_routed_layer
    mtp_routed_params = mtp_routed_layers * params_per_routed_layer
    routed_params = routed_layers_accounted * params_per_routed_layer
    active_routed_params_per_base_token = (
        base_routed_layers
        * shape.active_experts
        * 3
        * shape.hidden_size
        * shape.moe_intermediate_size
    )
    total_params_from_index = None
    if index:
        total_size = index.get("metadata", {}).get("total_size")
        if total_size:
            total_params_from_index = int(total_size) // 2
    if total_params_from_index is None:
        non_routed_params = dense_mlp_params + embed_params + lm_head_params
    else:
        non_routed_params = max(0, total_params_from_index - routed_params)
    return ParamPlan(
        base_routed_layers=base_routed_layers,
        routed_layers_from_index=routed_layers_from_index,
        routed_layers_accounted=routed_layers_accounted,
        mtp_routed_layers=mtp_routed_layers,
        base_routed_params=base_routed_params,
        mtp_routed_params=mtp_routed_params,
        routed_params=routed_params,
        active_routed_params_per_base_token=active_routed_params_per_base_token,
        dense_mlp_params=dense_mlp_params,
        embed_params=embed_params,
        lm_head_params=lm_head_params,
        total_params_from_index=total_params_from_index,
        non_routed_params=non_routed_params,
    )


def estimate_mla_kv_bytes(shape: GLMShape, ctx_tokens: int, bpw: float) -> float:
    # Lower-bound cache: latent KV plus the RoPE slice per layer.  DSA index/cache
    # structures are workload/runtime dependent, so callers should keep a reserve.
    values_per_token_layer = shape.kv_lora_rank + shape.qk_rope_head_dim
    return shape.num_hidden_layers * ctx_tokens * values_per_token_layer * bpw / 8.0


def classify_hf_tensor(name: str, shape: GLMShape) -> str:
    layer_id = layer_id_from_hf_name(name)
    if name.startswith("model.embed_tokens") or name.startswith("lm_head"):
        return "embed_or_lm_head"
    if name == "model.norm.weight":
        return "final_norm"
    if layer_id is None:
        return "other"

    prefix = "mtp_" if layer_id >= shape.num_hidden_layers else "base_"
    if ".mlp.experts." in name:
        return prefix + "routed_expert"
    if ".mlp.shared_experts." in name:
        return prefix + "shared_expert"
    if ".mlp.gate." in name:
        return prefix + "router"
    if ".mlp.gate_proj." in name or ".mlp.up_proj." in name or ".mlp.down_proj." in name:
        return prefix + "dense_mlp"
    if ".self_attn.indexer." in name:
        return prefix + "indexer"
    if ".self_attn." in name:
        return prefix + "attention"
    lower = name.lower()
    if "layernorm" in lower or name.endswith(".norm.weight"):
        return prefix + "norm"
    if prefix == "mtp_":
        return "mtp_other"
    return "other"


def classify_gguf_tensor(name: str, shape: GLMShape) -> str:
    layer_id = layer_id_from_gguf_name(name)
    if name.startswith("token_embd.") or name.startswith("output."):
        return "embed_or_lm_head"
    if name.startswith("output_norm."):
        return "final_norm"
    if layer_id is None:
        return "other"

    prefix = "mtp_" if layer_id >= shape.num_hidden_layers else "base_"
    if "_exps." in name:
        return prefix + "routed_expert"
    if "_shexp." in name:
        return prefix + "shared_expert"
    if "ffn_gate_inp." in name or "exp_probs_b." in name:
        return prefix + "router"
    if ".ffn_down." in name or ".ffn_gate." in name or ".ffn_up." in name:
        return prefix + "dense_mlp"
    if ".indexer." in name:
        return prefix + "indexer"
    if ".attn_norm." in name or ".ffn_norm." in name:
        return prefix + "norm"
    if ".attn_" in name:
        return prefix + "attention"
    return "mtp_other" if prefix == "mtp_" else "other"


def gguf_routed_part(name: str) -> str | None:
    if "ffn_gate_exps." in name:
        return "gate"
    if "ffn_up_exps." in name:
        return "up"
    if "ffn_down_exps." in name:
        return "down"
    return None


def hf_routed_part(name: str) -> str | None:
    if ".mlp.experts." not in name:
        return None
    if ".gate_proj." in name or ".w1." in name:
        return "gate"
    if ".up_proj." in name or ".w3." in name:
        return "up"
    if ".down_proj." in name or ".w2." in name:
        return "down"
    return None


def gguf_name_for_hf_tensor(name: str) -> tuple[str, int | None]:
    top = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if name in top:
        return top[name], None

    expert = HF_EXPERT_TENSOR_RE.match(name)
    if expert:
        layer = int(expert.group(1))
        expert_id = int(expert.group(2))
        part = expert.group(3)
        suffix = {
            "gate_proj": "ffn_gate_exps.weight",
            "up_proj": "ffn_up_exps.weight",
            "down_proj": "ffn_down_exps.weight",
        }[part]
        return f"blk.{layer}.{suffix}", expert_id

    m = HF_LAYER_TENSOR_RE.match(name)
    if not m:
        return "UNMAPPED", None
    layer = int(m.group(1))
    rest = m.group(2)
    layer_map = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_a_proj.weight": "attn_q_a.weight",
        "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
        "self_attn.q_b_proj.weight": "attn_q_b.weight",
        "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
        "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.indexer.wk.weight": "indexer.attn_k.weight",
        "self_attn.indexer.wq_b.weight": "indexer.attn_q_b.weight",
        "self_attn.indexer.k_norm.bias": "indexer.k_norm.bias",
        "self_attn.indexer.k_norm.weight": "indexer.k_norm.weight",
        "self_attn.indexer.weights_proj.weight": "indexer.proj.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
        "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
        "eh_proj.weight": "eh_proj.weight",
        "enorm.weight": "enorm.weight",
        "hnorm.weight": "hnorm.weight",
        "shared_head.norm.weight": "shared_head.norm.weight",
    }
    suffix = layer_map.get(rest)
    if suffix is None:
        return "UNMAPPED", None
    return f"blk.{layer}.{suffix}", None


def ds4_streams_routed_part(type_id: int, part: str) -> bool:
    if part in ("gate", "up"):
        return type_id in DS4_STREAM_ROUTED_GATE_UP_TYPES
    if part == "down":
        return type_id in DS4_STREAM_ROUTED_DOWN_TYPES
    return False


def recipe_type_for_hf_tensor(tensor: HFTensorSize, recipe: str) -> int:
    family = tensor.family
    rank = len(tensor.shape)

    if family.endswith("routed_expert"):
        part = hf_routed_part(tensor.name)
        if recipe == "ds4-native-64g-q4down" and part == "down":
            return 12  # q4_k
        return 10  # q2_k

    if tensor.name.startswith("model.embed_tokens"):
        return 1  # f16; current ds4 embedding load path is f16-oriented.
    if tensor.name.startswith("lm_head"):
        return 8  # q8_0; output matvec has a generic q8_0 path.
    if rank <= 1 or "norm" in family:
        return 0  # f32; tiny and supported by scalar/norm paths.
    if "router" in family:
        return 1  # f16; router matvec supports f16 and the family is small.
    if (
        "attention" in family
        or "indexer" in family
        or "dense_mlp" in family
        or "shared_expert" in family
    ):
        return 8  # q8_0; resident 2D matvec/shared-expert paths support q8_0.
    return 1


def recipe_tensor_runtime_ok(tensor: HFTensorSize, type_id: int) -> bool:
    part = hf_routed_part(tensor.name)
    if tensor.family.endswith("routed_expert"):
        return part is not None and ds4_streams_routed_part(type_id, part)
    return type_id in DS4_RESIDENT_RUNTIME_TYPES


def recipe_tensor_block_ok(tensor: HFTensorSize, type_id: int) -> bool:
    info = GGUF_TENSOR_TYPES.get(type_id)
    if not info:
        return False
    _, block_elems, _ = info
    if block_elems <= 1 or len(tensor.shape) < 2:
        return True
    return tensor.shape[-1] % block_elems == 0


def build_runtime_recipe(
    tensors: tuple[HFTensorSize, ...],
    recipe: str,
) -> tuple[RuntimeRecipeTensor, ...]:
    rows: list[RuntimeRecipeTensor] = []
    for tensor in tensors:
        type_id = recipe_type_for_hf_tensor(tensor, recipe)
        gguf_name, gguf_expert = gguf_name_for_hf_tensor(tensor.name)
        mapping_ok = gguf_name != "UNMAPPED"
        rows.append(
            RuntimeRecipeTensor(
                name=tensor.name,
                gguf_name=gguf_name,
                gguf_expert=gguf_expert,
                family=tensor.family,
                source_dtype=tensor.dtype,
                shape=tensor.shape,
                elements=tensor.elements,
                source_bytes=tensor.bytes,
                type_id=type_id,
                target_bytes=tensor_nbytes(type_id, tensor.elements),
                runtime_ok=recipe_tensor_runtime_ok(tensor, type_id),
                quantizer_ok=type_id in DS4_QUANTIZER_OUTPUT_TYPES,
                block_ok=recipe_tensor_block_ok(tensor, type_id),
                mapping_ok=mapping_ok,
            )
        )
    return tuple(rows)


def gguf_shape_from_hf(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(reversed(shape))


def gguf_tensor_block_ok(shape: tuple[int, ...], type_id: int) -> bool:
    info = GGUF_TENSOR_TYPES.get(type_id)
    if not info:
        return False
    _, block_elems, _ = info
    if block_elems <= 1 or not shape:
        return True
    return shape[0] % block_elems == 0


def gguf_tensor_runtime_ok(name: str, family: str, type_id: int) -> bool:
    if family.endswith("routed_expert"):
        part = gguf_routed_part(name)
        return part is not None and ds4_streams_routed_part(type_id, part)
    return type_id in DS4_RESIDENT_RUNTIME_TYPES


def runtime_gguf_tensor(
    name: str,
    family: str,
    source_count: int,
    transform: str,
    type_id: int,
    shape: tuple[int, ...],
) -> RuntimeGGUFTensor:
    elements = math.prod(shape)
    return RuntimeGGUFTensor(
        name=name,
        family=family,
        source_count=source_count,
        transform=transform,
        type_id=type_id,
        shape=shape,
        elements=elements,
        target_bytes=tensor_nbytes(type_id, elements),
        runtime_ok=gguf_tensor_runtime_ok(name, family, type_id),
        quantizer_ok=type_id in DS4_QUANTIZER_OUTPUT_TYPES,
        block_ok=gguf_tensor_block_ok(shape, type_id),
    )


def build_runtime_gguf_plan(
    tensors: tuple[HFTensorSize, ...],
    recipe: str,
    shape: GLMShape,
) -> tuple[RuntimeGGUFTensor, ...]:
    by_name = {tensor.name: tensor for tensor in tensors}
    consumed: set[str] = set()
    rows: list[RuntimeGGUFTensor] = []
    expert_suffix = {
        "gate_proj": "ffn_gate_exps.weight",
        "up_proj": "ffn_up_exps.weight",
        "down_proj": "ffn_down_exps.weight",
    }

    for tensor in sorted(tensors, key=lambda t: t.name):
        if tensor.name in consumed:
            continue

        expert = HF_EXPERT_TENSOR_RE.match(tensor.name)
        if expert:
            layer = int(expert.group(1))
            part = expert.group(3)
            source_names = [
                f"model.layers.{layer}.mlp.experts.{expert_id}.{part}.weight"
                for expert_id in range(shape.routed_experts)
            ]
            sources = [by_name.get(name) for name in source_names]
            if any(source is None for source in sources):
                die(f"incomplete routed expert group for layer {layer} {part}")
            assert all(source is not None for source in sources)
            source0 = sources[0]
            assert source0 is not None
            for source in sources[1:]:
                assert source is not None
                if source.shape != source0.shape:
                    die(f"routed expert shape mismatch for layer {layer} {part}")
            type_id = recipe_type_for_hf_tensor(source0, recipe)
            gguf_name = f"blk.{layer}.{expert_suffix[part]}"
            rows.append(
                runtime_gguf_tensor(
                    name=gguf_name,
                    family=source0.family,
                    source_count=len(source_names),
                    transform="merge_experts",
                    type_id=type_id,
                    shape=gguf_shape_from_hf(source0.shape) + (shape.routed_experts,),
                )
            )
            consumed.update(source_names)
            continue

        if tensor.name.endswith(".self_attn.kv_b_proj.weight"):
            expected_rows = shape.attention_heads * (shape.qk_nope_head_dim + shape.v_head_dim)
            expected_cols = shape.kv_lora_rank
            if tensor.shape != (expected_rows, expected_cols):
                die(f"unexpected kv_b_proj shape for {tensor.name}")
            layer = layer_id_from_hf_name(tensor.name)
            if layer is None:
                die(f"kv_b_proj tensor has no layer id: {tensor.name}")
            type_id = recipe_type_for_hf_tensor(tensor, recipe)
            rows.append(
                runtime_gguf_tensor(
                    name=f"blk.{layer}.attn_k_b.weight",
                    family=tensor.family,
                    source_count=1,
                    transform="split_kv_b_k",
                    type_id=type_id,
                    shape=(shape.qk_nope_head_dim, shape.kv_lora_rank, shape.attention_heads),
                )
            )
            rows.append(
                runtime_gguf_tensor(
                    name=f"blk.{layer}.attn_v_b.weight",
                    family=tensor.family,
                    source_count=1,
                    transform="split_kv_b_v",
                    type_id=type_id,
                    shape=(shape.kv_lora_rank, shape.v_head_dim, shape.attention_heads),
                )
            )
            consumed.add(tensor.name)
            continue

        gguf_name, _ = gguf_name_for_hf_tensor(tensor.name)
        if gguf_name == "UNMAPPED":
            die(f"cannot map HF tensor to GGUF tensor: {tensor.name}")
        type_id = recipe_type_for_hf_tensor(tensor, recipe)
        rows.append(
            runtime_gguf_tensor(
                name=gguf_name,
                family=tensor.family,
                source_count=1,
                transform="copy",
                type_id=type_id,
                shape=gguf_shape_from_hf(tensor.shape),
            )
        )
        consumed.add(tensor.name)

    if len(consumed) != len(tensors):
        die("runtime GGUF plan did not account for every HF tensor")
    return tuple(sorted(rows, key=lambda row: row.name))


def gguf_routed_expert_count(gguf: GGUFMetadata, shape: GLMShape) -> int:
    value = gguf.values.get("glm-dsa.expert_count")
    if value is None:
        return shape.routed_experts
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return shape.routed_experts


def hf_tensor_inventory(index: dict[str, Any] | None, shape: GLMShape) -> HFTensorInventory | None:
    if not index:
        return None
    names = sorted(index.get("weight_map", {}))
    family_counts: dict[str, int] = {}
    layer_ids: set[int] = set()
    routed_layer_ids: set[int] = set()
    shared_layer_ids: set[int] = set()
    routed_tensor_count = 0
    for name in names:
        family = classify_hf_tensor(name, shape)
        family_counts[family] = family_counts.get(family, 0) + 1
        layer_id = layer_id_from_hf_name(name)
        if layer_id is not None:
            layer_ids.add(layer_id)
        if ".mlp.experts." in name:
            routed_tensor_count += 1
            if layer_id is not None:
                routed_layer_ids.add(layer_id)
        if ".mlp.shared_experts." in name and layer_id is not None:
            shared_layer_ids.add(layer_id)

    routed_denom = shape.routed_experts * 3
    routed_tensor_remainder = routed_tensor_count % routed_denom if routed_denom else routed_tensor_count
    routed_layers_exact = (
        routed_tensor_count // routed_denom
        if routed_denom and routed_tensor_remainder == 0
        else None
    )
    expected_base_routed = set(range(shape.first_dense_layers, shape.num_hidden_layers))
    missing_base_routed_layers = tuple(sorted(expected_base_routed - routed_layer_ids))
    mtp_routed_layers = tuple(sorted(layer for layer in routed_layer_ids if layer >= shape.num_hidden_layers))
    return HFTensorInventory(
        total_tensors=len(names),
        family_counts=family_counts,
        layer_ids=tuple(sorted(layer_ids)),
        routed_layer_ids=tuple(sorted(routed_layer_ids)),
        shared_layer_ids=tuple(sorted(shared_layer_ids)),
        routed_tensor_count=routed_tensor_count,
        routed_tensor_remainder=routed_tensor_remainder,
        routed_layers_exact=routed_layers_exact,
        missing_base_routed_layers=missing_base_routed_layers,
        mtp_routed_layers=mtp_routed_layers,
    )


def load_hf_tensor_sizes(
    index_ref: str,
    index: dict[str, Any],
    shape: GLMShape,
) -> tuple[HFTensorSize, ...]:
    weight_map = index.get("weight_map", {})
    if not isinstance(weight_map, dict) or not weight_map:
        die("safetensors index has no weight_map")

    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(str(shard), []).append(str(name))

    out: list[HFTensorSize] = []
    loaded = 0
    n_shards = len(by_shard)
    for shard in sorted(by_shard):
        loaded += 1
        if loaded == 1 or loaded == n_shards or loaded % 25 == 0:
            print(
                f"reading safetensors headers: {loaded}/{n_shards}",
                file=sys.stderr,
            )
        ref = shard_ref_from_index_ref(index_ref, shard)
        header = read_safetensors_header(ref)
        for name in by_shard[shard]:
            meta = header.get(name)
            if not isinstance(meta, dict):
                die(f"tensor {name} is missing from safetensors header {shard}")
            dtype = str(meta.get("dtype", ""))
            raw_shape = meta.get("shape")
            if not isinstance(raw_shape, list):
                die(f"tensor {name} has no shape in safetensors header {shard}")
            tensor_shape = tuple(int(x) for x in raw_shape)
            elements = math.prod(tensor_shape)
            out.append(
                HFTensorSize(
                    name=name,
                    dtype=dtype,
                    shape=tensor_shape,
                    elements=elements,
                    bytes=elements * safetensors_dtype_size(dtype),
                    family=classify_hf_tensor(name, shape),
                )
            )

    return tuple(out)


def compatibility_warnings(shape: GLMShape, gguf: GGUFMetadata | None) -> list[str]:
    warnings: list[str] = []
    if shape.block_count_with_mtp > 61:
        warnings.append("ds4 current DeepSeek profile caps DS4_MAX_LAYER at 61; GLM needs 79 blocks including MTP.")
    if shape.vocab_size > 129280:
        warnings.append("ds4 current DeepSeek profile caps DS4_MAX_VOCAB at 129280; GLM vocab is larger.")
    if shape.active_experts > 6:
        warnings.append("ds4 Metal routed-MoE and streaming paths currently assume at most 6 selected experts; GLM uses top-8.")
    if shape.index_topk > 1024:
        warnings.append("ds4 current indexer top-k cap is 1024; GLM metadata uses top-2048.")
    if gguf:
        arch = gguf.values.get("general.architecture")
        if arch != "glm-dsa":
            warnings.append(f"GGUF architecture is {arch!r}, not 'glm-dsa'.")
        for key, expected in gguf_config_expectations(shape).items():
            if key in gguf.values and not gguf_value_matches(gguf.values[key], expected):
                warnings.append(f"GGUF {key}={gguf.values[key]} does not match config-derived {expected}.")
    return warnings


def gguf_value_matches(value: Any, expected: int | bool) -> bool:
    if isinstance(expected, bool):
        return bool(value) == expected
    return int(float(value)) == expected


def gguf_config_expectations(shape: GLMShape) -> dict[str, int | bool]:
    return {
        "glm-dsa.block_count": shape.block_count_with_mtp,
        "glm-dsa.embedding_length": shape.hidden_size,
        "glm-dsa.vocab_size": shape.vocab_size,
        "glm-dsa.context_length": shape.max_position_embeddings,
        "glm-dsa.attention.head_count": shape.attention_heads,
        "glm-dsa.attention.indexer.head_count": shape.index_heads,
        "glm-dsa.attention.indexer.key_length": shape.index_head_dim,
        "glm-dsa.attention.indexer.top_k": shape.index_topk,
        "glm-dsa.attention.indexer.top_k_freq": shape.index_topk_freq,
        "glm-dsa.attention.indexer.skip_top_k_offset": shape.index_skip_topk_offset,
        "glm-dsa.attention.indexer.share_for_mtp_iteration": shape.index_share_for_mtp_iteration,
        "glm-dsa.attention.indexer.rope_interleave": shape.indexer_rope_interleave,
        "glm-dsa.attention.kv_lora_rank": shape.kv_lora_rank,
        "glm-dsa.attention.q_lora_rank": shape.q_lora_rank,
        "glm-dsa.attention.value_length_mla": shape.v_head_dim,
        "glm-dsa.expert_count": shape.routed_experts,
        "glm-dsa.expert_used_count": shape.active_experts,
        "glm-dsa.expert_shared_count": shape.shared_experts,
        "glm-dsa.expert_feed_forward_length": shape.moe_intermediate_size,
        "glm-dsa.feed_forward_length": shape.intermediate_size,
        "glm-dsa.leading_dense_block_count": shape.first_dense_layers,
        "glm-dsa.nextn_predict_layers": shape.nextn_layers,
        "glm-dsa.rope.dimension_count": shape.qk_rope_head_dim,
        "glm-dsa.rope.freq_base": shape.rope_theta,
        "glm-dsa.rope.interleave": shape.rope_interleave,
    }


def fmt_id_span(ids: tuple[int, ...]) -> str:
    if not ids:
        return "none"
    if len(ids) == 1:
        return str(ids[0])
    contiguous = ids == tuple(range(ids[0], ids[-1] + 1))
    if contiguous:
        return f"{ids[0]}..{ids[-1]} ({len(ids)})"
    if len(ids) <= 12:
        return ",".join(str(x) for x in ids)
    return f"{ids[0]}..{ids[-1]} ({len(ids)}, non-contiguous)"


def emit_hf_tensor_inventory(index: dict[str, Any] | None, shape: GLMShape) -> None:
    inv = hf_tensor_inventory(index, shape)
    if not inv:
        return
    print("\nHF tensor inventory")
    print(f"total tensors in index: {inv.total_tensors}")
    print(f"layer ids: {fmt_id_span(inv.layer_ids)}")
    print(f"routed expert layer ids: {fmt_id_span(inv.routed_layer_ids)}")
    print(f"shared expert layer ids: {fmt_id_span(inv.shared_layer_ids)}")
    if inv.routed_layers_exact is None:
        print(
            "routed tensors: "
            f"{inv.routed_tensor_count}, not divisible by experts*3; "
            f"remainder={inv.routed_tensor_remainder}"
        )
    else:
        print(f"routed tensors: {inv.routed_tensor_count} -> {inv.routed_layers_exact} routed layers")
    print(f"missing base routed layers: {fmt_id_span(inv.missing_base_routed_layers)}")
    print(f"MTP routed layers: {fmt_id_span(inv.mtp_routed_layers)}")
    print("families:")
    for family in sorted(inv.family_counts):
        print(f"  {family:22s} {inv.family_counts[family]}")


def family_bpw_policy(args: argparse.Namespace) -> dict[str, float]:
    policy = dict(FAMILY_BPW_PRESETS[args.quant_policy])
    for raw in args.family_bpw:
        family, bpw = parse_family_bpw(raw)
        policy[family] = bpw
    return policy


def configured_family_bpw(
    family: str,
    args: argparse.Namespace,
    family_policy: dict[str, float],
) -> float:
    if family in family_policy:
        return family_policy[family]
    if "routed_expert" in family:
        return float(args.routed_bpw)
    if "router" in family or "norm" in family:
        return 16.0
    return float(args.non_routed_bpw)


def emit_quant_policy_notes(
    family_sizes: dict[str, HFFamilySize],
    seen_families: set[str],
    family_policy: dict[str, float],
) -> None:
    if not family_policy:
        return
    unknown = sorted(set(family_policy) - seen_families)
    if unknown:
        print("policy override families not present in this index:")
        for family in unknown:
            print(f"  {family}")

    missing = sorted(seen_families - set(family_policy))
    if missing:
        print("families using global fallback knobs:")
        for family in missing:
            size = family_sizes[family]
            print(f"  {family}: {size.tensors} tensors")


def summarize_quant_policy(
    family_sizes: dict[str, HFFamilySize],
    args: argparse.Namespace,
    family_policy: dict[str, float],
) -> QuantPolicySummary:
    full_bytes = 0.0
    routed_bytes = 0.0
    non_routed_bytes = 0.0
    base_non_routed_bytes = 0.0
    mtp_non_routed_bytes = 0.0
    for family, size in family_sizes.items():
        bpw = configured_family_bpw(family, args, family_policy)
        bytes_at_policy = size.elements * bpw / 8.0
        full_bytes += bytes_at_policy
        if "routed_expert" in family:
            routed_bytes += bytes_at_policy
        else:
            non_routed_bytes += bytes_at_policy
            if family.startswith("mtp_"):
                mtp_non_routed_bytes += bytes_at_policy
            else:
                base_non_routed_bytes += bytes_at_policy
    return QuantPolicySummary(
        full_bytes=full_bytes,
        routed_bytes=routed_bytes,
        non_routed_bytes=non_routed_bytes,
        base_non_routed_bytes=base_non_routed_bytes,
        mtp_non_routed_bytes=mtp_non_routed_bytes,
    )


def write_runtime_recipe_tsv(path: Path, rows: tuple[RuntimeRecipeTensor, ...]) -> None:
    with path.open("w") as fp:
        fp.write(
            "name\tgguf_name\tgguf_expert\tmapping_ok\tfamily\tsource_dtype\t"
            "shape\telements\tsource_bytes\ttarget_type\ttarget_bpw\t"
            "target_bytes\truntime_ok\tquantizer_ok\tblock_ok\n"
        )
        for row in rows:
            shape = "x".join(str(x) for x in row.shape)
            gguf_expert = "" if row.gguf_expert is None else str(row.gguf_expert)
            fp.write(
                f"{row.name}\t"
                f"{row.gguf_name}\t"
                f"{gguf_expert}\t"
                f"{int(row.mapping_ok)}\t"
                f"{row.family}\t"
                f"{row.source_dtype}\t"
                f"{shape}\t"
                f"{row.elements}\t"
                f"{row.source_bytes}\t"
                f"{tensor_type_name(row.type_id)}\t"
                f"{tensor_type_bpw(row.type_id):.4f}\t"
                f"{row.target_bytes}\t"
                f"{int(row.runtime_ok)}\t"
                f"{int(row.quantizer_ok)}\t"
                f"{int(row.block_ok)}\n"
            )


def write_runtime_gguf_plan_tsv(path: Path, rows: tuple[RuntimeGGUFTensor, ...]) -> None:
    with path.open("w") as fp:
        fp.write(
            "name\tfamily\tsource_count\ttransform\tshape\telements\t"
            "target_type\ttarget_bpw\ttarget_bytes\truntime_ok\tquantizer_ok\tblock_ok\n"
        )
        for row in rows:
            shape = "x".join(str(x) for x in row.shape)
            fp.write(
                f"{row.name}\t"
                f"{row.family}\t"
                f"{row.source_count}\t"
                f"{row.transform}\t"
                f"{shape}\t"
                f"{row.elements}\t"
                f"{tensor_type_name(row.type_id)}\t"
                f"{tensor_type_bpw(row.type_id):.4f}\t"
                f"{row.target_bytes}\t"
                f"{int(row.runtime_ok)}\t"
                f"{int(row.quantizer_ok)}\t"
                f"{int(row.block_ok)}\n"
            )


def glm_runtime_metadata_records(shape: GLMShape, existing_keys: set[str]) -> tuple[tuple[str, bytes], ...]:
    records = (
        (
            "glm-dsa.attention.indexer.top_k_freq",
            gguf_kv_u32("glm-dsa.attention.indexer.top_k_freq", shape.index_topk_freq),
        ),
        (
            "glm-dsa.attention.indexer.skip_top_k_offset",
            gguf_kv_u32("glm-dsa.attention.indexer.skip_top_k_offset", shape.index_skip_topk_offset),
        ),
        (
            "glm-dsa.attention.indexer.share_for_mtp_iteration",
            gguf_kv_bool(
                "glm-dsa.attention.indexer.share_for_mtp_iteration",
                shape.index_share_for_mtp_iteration,
            ),
        ),
        (
            "glm-dsa.attention.indexer.rope_interleave",
            gguf_kv_bool("glm-dsa.attention.indexer.rope_interleave", shape.indexer_rope_interleave),
        ),
        (
            "glm-dsa.rope.interleave",
            gguf_kv_bool("glm-dsa.rope.interleave", shape.rope_interleave),
        ),
    )
    return tuple(record for record in records if record[0] not in existing_keys)


def write_runtime_gguf_template(
    path: Path,
    source_gguf: Path,
    rows: tuple[RuntimeGGUFTensor, ...],
    shape: GLMShape | None = None,
) -> None:
    version, kv_records, alignment = read_gguf_kv_records(source_gguf, ("split.",))
    kv_records = tuple(kv_records) + (
        glm_runtime_metadata_records(shape, {key for key, _ in kv_records})
        if shape is not None
        else tuple()
    )
    tensor_info_size = 0
    for row in rows:
        tensor_info_size += string_record_size(row.name) + 4 + len(row.shape) * 8 + 4 + 8
    meta_size = 4 + 4 + 8 + 8 + sum(len(record) for _, record in kv_records) + tensor_info_size
    data_start = align_up(meta_size, alignment)

    offsets: list[int] = []
    offset = 0
    for row in rows:
        offsets.append(offset)
        offset += align_up(row.target_bytes, alignment)

    with path.open("wb") as fp:
        fp.write(b"GGUF")
        write_u32(fp, version)
        write_u64(fp, len(rows))
        write_u64(fp, len(kv_records))
        for _, record in kv_records:
            fp.write(record)
        for row, rel_offset in zip(rows, offsets):
            write_string(fp, row.name)
            write_u32(fp, len(row.shape))
            for dim in row.shape:
                write_u64(fp, dim)
            write_u32(fp, row.type_id)
            write_u64(fp, rel_offset)
        padding = data_start - fp.tell()
        if padding < 0:
            die("GGUF template metadata exceeded planned size")
        fp.write(b"\0" * padding)


def emit_runtime_recipe(
    tensors: tuple[HFTensorSize, ...] | None,
    args: argparse.Namespace,
    non_routed_budget: float,
    shape: GLMShape,
    expert_cache_bytes: int,
) -> None:
    if args.runtime_recipe == "none":
        return
    if not tensors:
        return

    rows = build_runtime_recipe(tensors, args.runtime_recipe)
    if args.dump_runtime_recipe:
        write_runtime_recipe_tsv(args.dump_runtime_recipe, rows)
    gguf_rows = build_runtime_gguf_plan(tensors, args.runtime_recipe, shape)
    if args.dump_runtime_gguf_plan:
        write_runtime_gguf_plan_tsv(args.dump_runtime_gguf_plan, gguf_rows)
    if args.write_runtime_gguf_template:
        write_runtime_gguf_template(args.write_runtime_gguf_template, args.gguf_meta, gguf_rows, shape)

    by_family_type: dict[tuple[str, int], HFFamilySize] = {}
    source_bytes = 0
    target_bytes = 0
    routed_bytes = 0
    resident_bytes = 0
    base_routed_bytes = 0
    base_routed_tensors = 0
    runtime_bad = 0
    quantizer_bad = 0
    block_bad = 0
    mapping_bad = 0
    for row in rows:
        key = (row.family, row.type_id)
        size = by_family_type.setdefault(key, HFFamilySize())
        size.tensors += 1
        size.elements += row.elements
        size.bytes += row.target_bytes
        source_bytes += row.source_bytes
        target_bytes += row.target_bytes
        if "routed_expert" in row.family:
            routed_bytes += row.target_bytes
        else:
            resident_bytes += row.target_bytes
        if row.family == "base_routed_expert":
            base_routed_bytes += row.target_bytes
            base_routed_tensors += 1
        runtime_bad += 0 if row.runtime_ok else 1
        quantizer_bad += 0 if row.quantizer_ok else 1
        block_bad += 0 if row.block_ok else 1
        mapping_bad += 0 if row.mapping_ok else 1

    print("\nGLM PTQ runtime recipe")
    print(f"recipe: {args.runtime_recipe}")
    print("family\ttarget_type\ttensors\tparams\ttarget_bpw\ttarget_size")
    for (family, type_id), size in sorted(
        by_family_type.items(),
        key=lambda item: (-item[1].elements, item[0][0], item[0][1]),
    ):
        print(
            f"{family}\t{tensor_type_name(type_id)}\t{size.tensors}\t"
            f"{fmt_params(size.elements)}\t{tensor_type_bpw(type_id):.4f}\t"
            f"{fmt_bytes(size.bytes)}"
        )
    print(f"source tensor bytes: {fmt_bytes(source_bytes)}")
    print(f"target tensor bytes: {fmt_bytes(target_bytes)}")
    print(f"streamed routed expert bytes: {fmt_bytes(routed_bytes)}")
    print(f"resident non-routed bytes: {fmt_bytes(resident_bytes)}")
    print(f"resident margin vs current budget: {fmt_bytes(non_routed_budget - resident_bytes)}")
    if base_routed_tensors:
        base_entries = base_routed_tensors // 3
        if base_entries:
            entry_bytes = base_routed_bytes / base_entries
            cache_entries = int(expert_cache_bytes // entry_bytes) if entry_bytes else 0
            total_entries = (
                max(0, shape.num_hidden_layers - shape.first_dense_layers)
                * shape.routed_experts
            )
            cache_pct = cache_entries * 100.0 / total_entries if total_entries else 0.0
            print(f"base routed cache entry size: {fmt_mib(entry_bytes)}")
            print(
                "base routed cache entries at recipe size: "
                f"{cache_entries} / {total_entries} ({cache_pct:.1f}%)"
            )
    print(f"current ds4 kernel type blockers: {runtime_bad}")
    print(f"current quantizer target blockers: {quantizer_bad}")
    print(f"quant block alignment blockers: {block_bad}")
    print(f"HF to GGUF mapping blockers: {mapping_bad}")
    if runtime_bad == 0 and quantizer_bad == 0 and block_bad == 0 and mapping_bad == 0:
        print("recipe type support: compatible with current ds4 quantizer targets and known kernel type categories")
    elif mapping_bad:
        print("note: unmapped HF tensors require explicit transforms before this recipe can be emitted as GGUF")
    emit_runtime_gguf_plan(gguf_rows, len(tensors))
    print("note: this is a PTQ tensor-type recipe only; GLM binding, graph, top-8 routing, and validation are separate runtime work")


def emit_runtime_gguf_plan(rows: tuple[RuntimeGGUFTensor, ...], hf_tensor_count: int) -> None:
    transform_counts: dict[str, int] = {}
    output_bytes = 0
    source_refs = 0
    runtime_bad = 0
    quantizer_bad = 0
    block_bad = 0
    for row in rows:
        transform_counts[row.transform] = transform_counts.get(row.transform, 0) + 1
        output_bytes += row.target_bytes
        source_refs += row.source_count
        runtime_bad += 0 if row.runtime_ok else 1
        quantizer_bad += 0 if row.quantizer_ok else 1
        block_bad += 0 if row.block_ok else 1

    print("\nGLM PTQ GGUF output plan")
    print(f"source HF tensors consumed before transforms: {hf_tensor_count}")
    print(f"source references in output rows: {source_refs}")
    print(f"target GGUF tensors: {len(rows)}")
    print(f"target tensor bytes: {fmt_bytes(output_bytes)}")
    print("transforms:")
    for transform in sorted(transform_counts):
        print(f"  {transform:14s} {transform_counts[transform]}")
    print(f"output ds4 kernel type blockers: {runtime_bad}")
    print(f"output quantizer target blockers: {quantizer_bad}")
    print(f"output quant block alignment blockers: {block_bad}")


def emit_hf_tensor_size_inventory(
    tensors: tuple[HFTensorSize, ...] | None,
    params: ParamPlan,
    args: argparse.Namespace,
    non_routed_budget: float,
) -> None:
    if not tensors:
        return

    family_sizes: dict[str, HFFamilySize] = {}
    dtype_counts: dict[str, int] = {}
    total_elements = 0
    total_bytes = 0
    for tensor in tensors:
        family = family_sizes.setdefault(tensor.family, HFFamilySize())
        family.tensors += 1
        family.elements += tensor.elements
        family.bytes += tensor.bytes
        dtype_counts[tensor.dtype] = dtype_counts.get(tensor.dtype, 0) + 1
        total_elements += tensor.elements
        total_bytes += tensor.bytes

    print("\nHF tensor size inventory")
    print(f"headers loaded tensors: {len(tensors)}")
    print(f"header elements: {fmt_params(total_elements)}, bytes: {fmt_bytes(total_bytes)}")
    if params.total_params_from_index is not None and total_elements != params.total_params_from_index:
        delta = total_elements - params.total_params_from_index
        print(
            "note: header element total differs from total_size/2 by "
            f"{delta}; non-BF16 tensors make total_size/2 a BF16-equivalent count"
        )
    print("dtypes:")
    for dtype in sorted(dtype_counts):
        print(f"  {dtype:8s} {dtype_counts[dtype]}")

    family_policy = family_bpw_policy(args)
    seen_families = set(family_sizes)

    print("\nQuant family manifest")
    print("family\ttensors\tparams\tsource_bytes\tconfigured_bpw\tconfigured_size")
    for family, size in sorted(
        family_sizes.items(),
        key=lambda item: (-item[1].elements, item[0]),
    ):
        bpw = configured_family_bpw(family, args, family_policy)
        configured_bytes = size.elements * bpw / 8.0
        print(
            f"{family}\t{size.tensors}\t{fmt_params(size.elements)}\t"
            f"{fmt_bytes(size.bytes)}\t{bpw:.2f}\t{fmt_bytes(configured_bytes)}"
        )

    print("\nQuant policy summary")
    print(f"policy: {args.quant_policy}")
    summary = summarize_quant_policy(family_sizes, args, family_policy)
    print(f"full configured tensor bytes:   {fmt_bytes(summary.full_bytes)}")
    print(f"streamed routed expert bytes:   {fmt_bytes(summary.routed_bytes)}")
    print(f"resident non-routed bytes:      {fmt_bytes(summary.non_routed_bytes)}")
    print(f"base non-routed resident bytes: {fmt_bytes(summary.base_non_routed_bytes)}")
    print(f"MTP non-routed resident bytes:  {fmt_bytes(summary.mtp_non_routed_bytes)}")
    print(f"current non-routed budget:      {fmt_bytes(non_routed_budget)}")
    print(f"resident margin:                {fmt_bytes(non_routed_budget - summary.non_routed_bytes)}")
    emit_quant_policy_notes(family_sizes, seen_families, family_policy)


def emit_gguf_tensor_inventory(gguf: GGUFMetadata | None) -> None:
    if not gguf:
        return
    print("\nGGUF tensor directory")
    if not gguf.tensors:
        split_total = gguf.values.get("split.tensors.count")
        if split_total is not None:
            print(f"this shard has no local tensor descriptors; split.tensors.count={split_total}")
        else:
            print("this file has no tensor descriptors")
        return

    type_counts: dict[int, tuple[int, int]] = {}
    total_bytes = 0
    for tensor in gguf.tensors:
        count, bytes_total = type_counts.get(tensor.type_id, (0, 0))
        type_counts[tensor.type_id] = (count + 1, bytes_total + tensor.bytes)
        total_bytes += tensor.bytes
    print(f"local tensors: {len(gguf.tensors)}, described bytes: {fmt_bytes(total_bytes)}")
    for type_id in sorted(type_counts):
        count, bytes_total = type_counts[type_id]
        print(f"  {tensor_type_name(type_id):10s} {count:6d} tensors, {fmt_bytes(bytes_total)}")


def emit_gguf_streaming_geometry(
    gguf: GGUFMetadata | None,
    shape: GLMShape,
    expert_cache_bytes: int,
) -> None:
    if not gguf or not gguf.tensors:
        return

    routed = [
        tensor for tensor in gguf.tensors
        if classify_gguf_tensor(tensor.name, shape).endswith("routed_expert")
    ]
    if not routed:
        return

    print("\nGGUF routed expert streaming geometry")
    routed_experts = gguf_routed_expert_count(gguf, shape)
    if routed_experts != shape.routed_experts:
        print(
            f"local GGUF expert_count={routed_experts} "
            f"(config-derived expert_count={shape.routed_experts})"
        )
    type_counts: dict[int, int] = {}
    type_part_counts: dict[int, dict[str, int]] = {}
    type_part_bytes: dict[int, dict[str, int]] = {}
    by_layer: dict[int, dict[str, GGUFTensor]] = {}
    bad_expert_dim: list[str] = []
    for tensor in routed:
        type_counts[tensor.type_id] = type_counts.get(tensor.type_id, 0) + 1
        layer = layer_id_from_gguf_name(tensor.name)
        part = gguf_routed_part(tensor.name)
        if part is not None:
            part_counts = type_part_counts.setdefault(tensor.type_id, {})
            part_bytes = type_part_bytes.setdefault(tensor.type_id, {})
            part_counts[part] = part_counts.get(part, 0) + 1
            part_bytes[part] = part_bytes.get(part, 0) + tensor.bytes
        if layer is None or part is None:
            continue
        by_layer.setdefault(layer, {})[part] = tensor
        if len(tensor.dims) < 3 or tensor.dims[2] != routed_experts:
            bad_expert_dim.append(tensor.name)

    print(f"routed expert tensors in shard: {len(routed)}")
    print("routed quant types:")
    for type_id in sorted(type_counts):
        part_counts = type_part_counts.get(type_id, {})
        support_ok = bool(part_counts) and all(
            ds4_streams_routed_part(type_id, part)
            for part in part_counts
        )
        support = "ds4-stream-ok" if support_ok else "unsupported-by-ds4-stream"
        print(f"  {tensor_type_name(type_id):10s} {type_counts[type_id]:6d} tensors, {support}")
        roles = []
        for part in ("gate", "up", "down"):
            count = part_counts.get(part, 0)
            if count:
                roles.append(f"{part} {count} / {fmt_bytes(type_part_bytes[type_id][part])}")
        if roles:
            print("    roles: " + ", ".join(roles))

    unsupported = sorted(
        f"{tensor_type_name(type_id)} {part}"
        for type_id, part_counts in type_part_counts.items()
        for part in part_counts
        if not ds4_streams_routed_part(type_id, part)
    )
    if unsupported:
        print("unsupported routed tensor roles for current ds4 streaming kernels: " + ", ".join(unsupported))

    complete_layers: list[int] = []
    partial_layers: list[int] = []
    size_classes: dict[int, int] = {}
    for layer in sorted(by_layer):
        parts = by_layer[layer]
        if set(parts) != {"gate", "up", "down"}:
            partial_layers.append(layer)
            continue
        complete_layers.append(layer)
        per_expert = 0
        for tensor in parts.values():
            n_expert = tensor.dims[2] if len(tensor.dims) >= 3 else 0
            if n_expert == 0:
                continue
            per_expert += tensor.bytes // n_expert
        size_classes[per_expert] = size_classes.get(per_expert, 0) + 1

    print(f"complete routed layers in shard: {fmt_id_span(tuple(complete_layers))}")
    if partial_layers:
        print(f"partial routed layers in shard: {fmt_id_span(tuple(partial_layers))}")
    if bad_expert_dim:
        print(f"routed tensors with unexpected expert dimension: {len(bad_expert_dim)}")
    if size_classes:
        print("per-expert cache size classes:")
        for per_expert in sorted(size_classes):
            cache_entries = expert_cache_bytes // per_expert if per_expert else 0
            print(
                f"  {fmt_mib(per_expert):>10s}: "
                f"{size_classes[per_expert]} layer(s), "
                f"{cache_entries} entries in {fmt_bytes(expert_cache_bytes)}"
            )


def emit_expert_profile_budget(
    path: Path | None,
    expert_cache_bytes: int,
    expert_entry_bytes: float,
) -> None:
    if not path:
        return

    profile = load_expert_profile(path)
    budget = budget_expert_profile(profile, expert_cache_bytes, expert_entry_bytes)

    print("\nExpert locality profile")
    print(f"profile: {path}")
    print(f"source: {profile.source}")
    print(
        "records: "
        f"{profile.layer_records} layer records, "
        f"{profile.selections} expert selections"
    )
    print(
        "active sparse layers: "
        f"{profile.active_layers}"
        + (
            f" ({profile.first_active_layer}..{profile.last_active_layer})"
            if profile.first_active_layer is not None
            else ""
        )
    )
    if profile.active_layers and profile.layer_records:
        print(
            "records per active layer: "
            f"{profile.layer_records / profile.active_layers:.2f}"
        )
    print("latest-N cache simulation:")
    for point in profile.cache_points:
        print(
            f"  n={point.n:<4d} hit={point.hit_rate * 100.0:6.2f}% "
            f"weighted={point.weighted_hit_rate * 100.0:6.2f}%"
        )
    if not budget:
        print("profile budget projection: unavailable")
        return
    print(
        "profile budget projection: "
        f"{budget.cache_entries} total cache entries, "
        f"{budget.entries_per_active_layer} per active layer"
    )
    print(
        "nearest measured latest-N point: "
        f"n={budget.selected_n}, hit={budget.hit_rate * 100.0:.2f}%, "
        f"weighted={budget.weighted_hit_rate * 100.0:.2f}%"
    )
    print(
        "active layer-expert coverage at this budget: "
        f"{budget.active_layer_coverage * 100.0:.1f}%"
    )


def dump_gguf_tensor_tsv(path: Path, gguf: GGUFMetadata, shape: GLMShape) -> None:
    with path.open("w") as fp:
        fp.write("name\tfamily\ttype\tdims\telements\tbytes\trel_offset\tabs_offset\n")
        for tensor in gguf.tensors:
            dims = "x".join(str(x) for x in tensor.dims)
            fp.write(
                f"{tensor.name}\t"
                f"{classify_gguf_tensor(tensor.name, shape)}\t"
                f"{tensor_type_name(tensor.type_id)}\t"
                f"{dims}\t"
                f"{tensor.elements}\t"
                f"{tensor.bytes}\t"
                f"{tensor.rel_offset}\t"
                f"{gguf.data_start + tensor.rel_offset}\n"
            )


def emit_report(
    shape: GLMShape,
    params: ParamPlan,
    args: argparse.Namespace,
    index: dict[str, Any] | None,
    tensor_sizes: tuple[HFTensorSize, ...] | None,
    gguf: GGUFMetadata | None,
) -> None:
    ram = parse_bytes(args.ram)
    os_reserve = parse_bytes(args.os_reserve)
    scratch_reserve = parse_bytes(args.scratch_reserve)
    expert_cache = parse_bytes(args.expert_cache)
    ctx_tokens = int(args.ctx)
    kv_bpw = float(args.kv_bpw)
    routed_bpw = float(args.routed_bpw)
    non_routed_bpw = float(args.non_routed_bpw)
    kv_bytes = estimate_mla_kv_bytes(shape, ctx_tokens, kv_bpw)
    dsa_reserve = parse_bytes(args.dsa_reserve)
    non_routed_budget = ram - os_reserve - scratch_reserve - expert_cache - kv_bytes - dsa_reserve
    req_non_routed_bpw = (
        non_routed_budget * 8.0 / params.non_routed_params
        if params.non_routed_params > 0
        else 0.0
    )
    expert_entry_bytes = 3 * shape.hidden_size * shape.moe_intermediate_size * routed_bpw / 8.0
    base_expert_entries = params.base_routed_layers * shape.routed_experts
    full_expert_entries = params.routed_layers_accounted * shape.routed_experts
    cache_entries = int(expert_cache // expert_entry_bytes) if expert_entry_bytes > 0 else 0
    base_cache_pct = cache_entries * 100.0 / base_expert_entries if base_expert_entries else 0.0
    full_cache_pct = cache_entries * 100.0 / full_expert_entries if full_expert_entries else 0.0

    print("GLM-DSA streaming feasibility plan")
    print("==================================")
    print(f"layers: {shape.num_hidden_layers} + {shape.nextn_layers} MTP")
    print(f"base MoE layers: {params.base_routed_layers}, MTP routed layers accounted: {params.mtp_routed_layers}")
    if params.routed_layers_from_index is not None:
        print(f"routed layers inferred from safetensors index: {params.routed_layers_from_index}")
    print(f"experts/layer: {shape.routed_experts}, active/token: {shape.active_experts}")
    print(f"hidden: {shape.hidden_size}, vocab: {shape.vocab_size}, ctx max: {shape.max_position_embeddings}")
    print(f"indexer: heads={shape.index_heads} dim={shape.index_head_dim} top_k={shape.index_topk} freq={shape.index_topk_freq} offset={shape.index_skip_topk_offset}")
    if gguf:
        print(f"gguf: {gguf.path} v{gguf.version}, tensors={gguf.tensor_count}, kv={gguf.kv_count}")
        for key in ("general.architecture", "general.file_type", "split.count", "split.no", "split.tensors.count"):
            if key in gguf.values:
                print(f"  {key}: {gguf.values[key]}")
        matched = 0
        for key, expected in gguf_config_expectations(shape).items():
            if key not in gguf.values:
                continue
            value = gguf.values[key]
            status = "ok" if int(float(value)) == expected else f"expected {expected}"
            print(f"  {key}: {value} ({status})")
            matched += 1
        if matched == 0:
            print("  no glm-dsa metadata fields matched the config cross-check set")

    print("\nParameter accounting")
    print(f"total from safetensors index: {fmt_params(params.total_params_from_index) if params.total_params_from_index else 'unknown'}")
    print(f"base routed experts:        {fmt_params(params.base_routed_params)} ({fmt_bytes(params.base_routed_params * 2)} BF16)")
    print(f"MTP routed experts:         {fmt_params(params.mtp_routed_params)} ({fmt_bytes(params.mtp_routed_params * 2)} BF16)")
    print(f"all routed experts:         {fmt_params(params.routed_params)} ({fmt_bytes(params.routed_params * 2)} BF16)")
    print(f"active routed/base token:   {fmt_params(params.active_routed_params_per_base_token)} ({fmt_bytes(params.active_routed_params_per_base_token * 2)} BF16 read-equivalent)")
    if params.total_params_from_index is None:
        print(f"non-routed lower bound:     {fmt_params(params.non_routed_params)} ({fmt_bytes(params.non_routed_params * 2)} BF16)")
        print("pass --index for full non-routed subtraction")
    else:
        print(f"non-routed by subtraction:  {fmt_params(params.non_routed_params)} ({fmt_bytes(params.non_routed_params * 2)} BF16)")
    print(f"dense first MLPs:           {fmt_params(params.dense_mlp_params)}")
    print(f"embed + lm_head:            {fmt_params(params.embed_params + params.lm_head_params)}")

    emit_hf_tensor_inventory(index, shape)
    emit_hf_tensor_size_inventory(tensor_sizes, params, args, non_routed_budget)
    emit_runtime_recipe(tensor_sizes, args, non_routed_budget, shape, expert_cache)
    emit_gguf_tensor_inventory(gguf)
    emit_gguf_streaming_geometry(gguf, shape, expert_cache)

    print("\nFlat bpw model size estimates")
    for rb in (1.5, 1.75, 2.0, 2.5, 2.625, 4.0):
        total = params.non_routed_params * non_routed_bpw / 8.0 + params.routed_params * rb / 8.0
        print(f"non-routed {non_routed_bpw:.2f} bpw + routed {rb:.2f} bpw -> {fmt_bytes(total)}")

    print("\n64GB-style residency budget")
    print(f"ram={fmt_bytes(ram)} os={fmt_bytes(os_reserve)} scratch={fmt_bytes(scratch_reserve)} dsa-reserve={fmt_bytes(dsa_reserve)}")
    print(f"context={ctx_tokens} kv-bpw={kv_bpw:.2f} mla-kv-floor={fmt_bytes(kv_bytes)}")
    print(f"expert-cache={fmt_bytes(expert_cache)} leaves non-routed budget={fmt_bytes(non_routed_budget)}")
    if params.total_params_from_index is None:
        print(f"flat non-routed requested={non_routed_bpw:.2f} bpw -> resident={fmt_bytes(params.non_routed_params * non_routed_bpw / 8.0)}")
        print(f"required non-routed bpw for this lower-bound budget: {req_non_routed_bpw:.2f}")
        print("pass --index before making a real residency claim")
    else:
        print(f"flat non-routed requested={non_routed_bpw:.2f} bpw -> resident={fmt_bytes(params.non_routed_params * non_routed_bpw / 8.0)}")
        print(f"required non-routed bpw for this budget: {req_non_routed_bpw:.2f}")
    print(f"expert entry at routed {routed_bpw:.2f} bpw: {expert_entry_bytes / (1024**2):.2f} MiB")
    print(f"cache entries: {cache_entries} / {base_expert_entries} base layer-expert entries ({base_cache_pct:.1f}%)")
    print(f"cache entries including MTP: {cache_entries} / {full_expert_entries} entries ({full_cache_pct:.1f}%)")
    emit_expert_profile_budget(args.expert_profile, expert_cache, expert_entry_bytes)

    print("\nPorting blockers for current ds4")
    for warning in compatibility_warnings(shape, gguf):
        print(f"- {warning}")

    print("\nConclusion")
    if params.total_params_from_index is None:
        print("- Non-routed residency is only a lower bound because --index was not provided.")
    elif req_non_routed_bpw < 16.0:
        print("- BF16 non-routed residency is not viable for this budget; GLM needs non-routed quantization and/or broader streaming.")
    if base_cache_pct < 25.0:
        print("- The expert cache covers a small fraction of layer-expert entries; hotlist/profile-guided seeding is mandatory.")
    print("- Treat this as an inspector/planner result, not proof of inference correctness.")

    if args.matrix:
        print_budget_matrix(shape, params, args)


def print_budget_matrix(shape: GLMShape, params: ParamPlan, args: argparse.Namespace) -> None:
    ram = parse_bytes(args.ram)
    os_reserve = parse_bytes(args.os_reserve)
    scratch_reserve = parse_bytes(args.scratch_reserve)
    dsa_reserve = parse_bytes(args.dsa_reserve)
    routed_bpw = float(args.routed_bpw)
    kv_bpw = float(args.kv_bpw)
    contexts = parse_number_list(args.matrix_contexts, int)
    bpws = parse_number_list(args.matrix_non_routed_bpw, float)
    expert_entry_bytes = 3 * shape.hidden_size * shape.moe_intermediate_size * routed_bpw / 8.0
    base_expert_entries = params.base_routed_layers * shape.routed_experts

    print("\nBudget matrix")
    if params.total_params_from_index is None:
        print("warning: matrix uses a non-routed lower bound because --index was not provided")
    print("ctx\tnon_routed_bpw\tnon_routed\tkv_floor\tmax_expert_cache\tcache_entries\tbase_cache_pct")
    for ctx in contexts:
        kv_bytes = estimate_mla_kv_bytes(shape, ctx, kv_bpw)
        for bpw in bpws:
            non_routed_bytes = params.non_routed_params * bpw / 8.0
            max_cache = ram - os_reserve - scratch_reserve - dsa_reserve - kv_bytes - non_routed_bytes
            cache_entries = max(0, int(max_cache // expert_entry_bytes)) if expert_entry_bytes > 0 else 0
            cache_pct = cache_entries * 100.0 / base_expert_entries if base_expert_entries else 0.0
            print(
                f"{ctx}\t{bpw:.2f}\t{fmt_bytes(non_routed_bytes)}\t"
                f"{fmt_bytes(kv_bytes)}\t{fmt_bytes(max_cache)}\t"
                f"{cache_entries}\t{cache_pct:.1f}%"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan GLM-DSA memory and streaming budgets for ds4 experiments.")
    parser.add_argument("--config", required=True, help="GLM HF config.json path or URL")
    parser.add_argument("--index", help="HF model.safetensors.index.json path or URL")
    parser.add_argument("--gguf-meta", type=Path, help="GGUF metadata shard or full GGUF")
    parser.add_argument("--dump-gguf-tensors", type=Path, help="write parsed GGUF tensor directory as TSV")
    parser.add_argument("--expert-profile", type=Path, help="ds4 expert locality JSON from --expert-profile")
    parser.add_argument("--ram", default="64GiB", help="target machine memory budget")
    parser.add_argument("--ctx", default=32768, type=int, help="target context tokens")
    parser.add_argument("--expert-cache", default="24GiB", help="resident routed expert cache budget")
    parser.add_argument("--os-reserve", default="8GiB", help="memory reserved for OS and other processes")
    parser.add_argument("--scratch-reserve", default="6GiB", help="runtime scratch/Metal reserve")
    parser.add_argument("--dsa-reserve", default="4GiB", help="extra sparse-index/runtime reserve")
    parser.add_argument("--kv-bpw", default=16.0, type=float, help="KV cache bits per stored value")
    parser.add_argument("--routed-bpw", default=2.625, type=float, help="routed expert bits per weight for cache-entry math; default matches GGUF q2_k")
    parser.add_argument("--non-routed-bpw", default=16.0, type=float, help="assumed resident non-routed bits per weight")
    parser.add_argument("--tensor-sizes", action="store_true", help="read safetensors shard headers and print exact family sizes")
    parser.add_argument("--quant-policy", default="none", choices=sorted(FAMILY_BPW_PRESETS), help="named dry-run family bpw policy")
    parser.add_argument("--family-bpw", action="append", default=[], help="override one tensor family as family=bpw; repeatable")
    parser.add_argument("--runtime-recipe", default="none", choices=sorted(RUNTIME_RECIPES), help="print a concrete ds4 runtime-oriented PTQ type recipe")
    parser.add_argument("--dump-runtime-recipe", type=Path, help="write the concrete PTQ type recipe as per-tensor TSV")
    parser.add_argument("--dump-runtime-gguf-plan", type=Path, help="write the concrete PTQ recipe as post-transform GGUF tensor TSV")
    parser.add_argument("--write-runtime-gguf-template", type=Path, help="write a header-only GGUF template from --gguf-meta and the post-transform recipe")
    parser.add_argument("--matrix", action="store_true", help="print a context/non-routed-bpw budget matrix")
    parser.add_argument("--matrix-contexts", default="8192,16384,32768,65536", help="comma-separated contexts for --matrix")
    parser.add_argument("--matrix-non-routed-bpw", default="4,5,6,8", help="comma-separated non-routed bpw values for --matrix")
    args = parser.parse_args()

    cfg = load_json(args.config)
    index = load_json(args.index) if args.index else None
    if args.tensor_sizes and not args.index:
        die("--tensor-sizes requires --index")
    if (args.runtime_recipe != "none" or args.dump_runtime_recipe or args.dump_runtime_gguf_plan or args.write_runtime_gguf_template) and not args.tensor_sizes:
        die("--runtime-recipe, --dump-runtime-recipe, --dump-runtime-gguf-plan, and --write-runtime-gguf-template require --tensor-sizes")
    if (args.dump_runtime_recipe or args.dump_runtime_gguf_plan or args.write_runtime_gguf_template) and args.runtime_recipe == "none":
        die("--dump-runtime-recipe, --dump-runtime-gguf-plan, and --write-runtime-gguf-template require --runtime-recipe")
    if args.write_runtime_gguf_template and not args.gguf_meta:
        die("--write-runtime-gguf-template requires --gguf-meta")
    if args.dump_gguf_tensors and not args.gguf_meta:
        die("--dump-gguf-tensors requires --gguf-meta")
    if (args.quant_policy != "none" or args.family_bpw) and not args.tensor_sizes:
        die("--quant-policy and --family-bpw require --tensor-sizes")
    gguf = parse_gguf_metadata(args.gguf_meta) if args.gguf_meta else None
    shape = shape_from_config(cfg)
    params = plan_params(shape, index)
    tensor_sizes = load_hf_tensor_sizes(args.index, index, shape) if args.tensor_sizes else None
    emit_report(shape, params, args, index, tensor_sizes, gguf)
    if args.dump_gguf_tensors:
        assert gguf is not None
        dump_gguf_tensor_tsv(args.dump_gguf_tensors, gguf, shape)
        print(f"\nwrote GGUF tensor TSV: {args.dump_gguf_tensors}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
