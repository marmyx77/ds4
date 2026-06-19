#!/usr/bin/env python3
import json
import struct
import subprocess
import tempfile
from pathlib import Path


GGUF_STRING = 8
GGUF_UINT32 = 4
GGML_TYPE_F32 = 0


def align(x, n):
    return ((x + n - 1) // n) * n


def pack_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)


def f32_to_bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    return struct.pack("<H", bits >> 16)


def write_safetensors(path, tensors):
    header = {}
    data = bytearray()
    for name, (shape, values) in tensors.items():
        begin = len(data)
        for value in values:
            data += f32_to_bf16(value)
        end = len(data)
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [begin, end],
        }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(raw_header)))
        fp.write(raw_header)
        fp.write(data)


def write_hf_dir(path):
    shard = path / "model-00001-of-00001.safetensors"
    kv_b = [float(i) for i in range(40)]
    expert0 = [100.0 + float(i) for i in range(12)]
    expert1 = [200.0 + float(i) for i in range(12)]
    tensors = {
        "model.layers.0.self_attn.kv_b_proj.weight": ((10, 4), kv_b),
        "model.layers.0.mlp.experts.0.gate_proj.weight": ((3, 4), expert0),
        "model.layers.0.mlp.experts.1.gate_proj.weight": ((3, 4), expert1),
    }
    write_safetensors(shard, tensors)
    index = {
        "metadata": {},
        "weight_map": {name: shard.name for name in tensors},
    }
    (path / "model.safetensors.index.json").write_text(json.dumps(index))


def tensor_desc(name, dims, type_id, offset):
    out = bytearray()
    out += pack_string(name)
    out += struct.pack("<I", len(dims))
    for dim in dims:
        out += struct.pack("<Q", dim)
    out += struct.pack("<I", type_id)
    out += struct.pack("<Q", offset)
    return out


def write_template(path):
    tensors = [
        ("blk.0.attn_k_b.weight", (2, 4, 2)),
        ("blk.0.attn_v_b.weight", (4, 3, 2)),
        ("blk.0.ffn_gate_exps.weight", (4, 3, 2)),
    ]
    kvs = [
        kv_string("general.architecture", "glm-dsa"),
        kv_u32("general.alignment", 32),
        kv_u32("glm-dsa.expert_count", 2),
    ]
    offsets = []
    off = 0
    for _, dims in tensors:
        offsets.append(off)
        n = 1
        for dim in dims:
            n *= dim
        off += align(n * 4, 32)
    with path.open("wb") as fp:
        fp.write(b"GGUF")
        fp.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for kv in kvs:
            fp.write(kv)
        for (name, dims), offset in zip(tensors, offsets):
            fp.write(tensor_desc(name, dims, GGML_TYPE_F32, offset))
        fp.write(b"\0" * (align(fp.tell(), 32) - fp.tell()))


def read_string(fp):
    n = struct.unpack("<Q", fp.read(8))[0]
    return fp.read(n).decode("utf-8")


def skip_value(fp, typ):
    if typ == GGUF_STRING:
        read_string(fp)
    elif typ == GGUF_UINT32:
        fp.seek(4, 1)
    else:
        raise AssertionError(f"unsupported test KV type {typ}")


def read_f32_tensor(path, name):
    with path.open("rb") as fp:
        if fp.read(4) != b"GGUF":
            raise AssertionError("bad GGUF")
        fp.seek(4, 1)
        n_tensors = struct.unpack("<Q", fp.read(8))[0]
        n_kv = struct.unpack("<Q", fp.read(8))[0]
        for _ in range(n_kv):
            read_string(fp)
            skip_value(fp, struct.unpack("<I", fp.read(4))[0])
        found = None
        for _ in range(n_tensors):
            tname = read_string(fp)
            ndim = struct.unpack("<I", fp.read(4))[0]
            dims = tuple(struct.unpack("<Q", fp.read(8))[0] for _ in range(ndim))
            type_id = struct.unpack("<I", fp.read(4))[0]
            offset = struct.unpack("<Q", fp.read(8))[0]
            if tname == name:
                found = (dims, type_id, offset)
        data_start = align(fp.tell(), 32)
        if found is None:
            raise AssertionError(f"tensor not found: {name}")
        dims, type_id, offset = found
        if type_id != GGML_TYPE_F32:
            raise AssertionError(f"unexpected type for {name}")
        n = 1
        for dim in dims:
            n *= dim
        fp.seek(data_start + offset)
        return list(struct.unpack("<" + "f" * n, fp.read(n * 4)))


def require_equal(actual, expected):
    if actual != expected:
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def main():
    root = Path(__file__).resolve().parents[1]
    quantizer = root / "gguf-tools" / "deepseek4-quantize"
    if not quantizer.exists():
        raise AssertionError("build gguf-tools/deepseek4-quantize before running this test")

    with tempfile.TemporaryDirectory(prefix="glm-dsa-quantize-") as tmp:
        tmpdir = Path(tmp)
        hf = tmpdir / "hf"
        hf.mkdir()
        template = tmpdir / "template.gguf"
        out = tmpdir / "out.gguf"
        write_hf_dir(hf)
        write_template(template)
        proc = subprocess.run(
            [
                str(quantizer),
                "--arch", "glm-dsa",
                "--hf", str(hf),
                "--template", str(template),
                "--out", str(out),
                "--overwrite",
                "--threads", "1",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise AssertionError("GLM quantizer fixture failed")

        kv_b = [float(i) for i in range(40)]
        k_expected = []
        for h in range(2):
            for c in range(4):
                for q in range(2):
                    k_expected.append(kv_b[(h * 5 + q) * 4 + c])
        v_expected = []
        for h in range(2):
            for v in range(3):
                for c in range(4):
                    v_expected.append(kv_b[(h * 5 + 2 + v) * 4 + c])
        expert_expected = [100.0 + float(i) for i in range(12)] + [200.0 + float(i) for i in range(12)]

        require_equal(read_f32_tensor(out, "blk.0.attn_k_b.weight"), k_expected)
        require_equal(read_f32_tensor(out, "blk.0.attn_v_b.weight"), v_expected)
        require_equal(read_f32_tensor(out, "blk.0.ffn_gate_exps.weight"), expert_expected)

    print("GLM-DSA quantizer test: PASS")


if __name__ == "__main__":
    main()
