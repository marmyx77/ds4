#!/usr/bin/env python3
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path


GGUF_STRING = 8
GGUF_UINT32 = 4


def load_tool():
    root = Path(__file__).resolve().parents[1]
    path = root / "gguf-tools" / "glm_dsa_hotlist_locality.py"
    spec = importlib.util.spec_from_file_location("glm_dsa_hotlist_locality", path)
    if spec is None or spec.loader is None:
        raise AssertionError("could not import glm_dsa_hotlist_locality.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pack_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key, value):
    return pack_string(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)


def write_tensor(fp, name, dims, type_id, offset):
    fp.write(pack_string(name))
    fp.write(struct.pack("<I", len(dims)))
    for dim in dims:
        fp.write(struct.pack("<Q", dim))
    fp.write(struct.pack("<I", type_id))
    fp.write(struct.pack("<Q", offset))


def write_fake_gguf(path):
    kvs = [
        kv_string("general.architecture", "glm-dsa"),
        kv_u32("general.alignment", 32),
    ]
    tensors = [
        ("blk.3.ffn_gate_exps.weight", (4, 2, 3), 1, 0),
        ("blk.3.ffn_up_exps.weight", (4, 2, 3), 1, 48),
        ("blk.3.ffn_down_exps.weight", (4, 2, 3), 1, 96),
        ("blk.4.ffn_gate_exps.weight", (4, 2, 3), 1, 144),
        ("blk.4.ffn_up_exps.weight", (4, 2, 3), 1, 192),
        ("blk.4.ffn_down_exps.weight", (4, 2, 3), 1, 240),
    ]
    with path.open("wb") as fp:
        fp.write(b"GGUF")
        fp.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for kv in kvs:
            fp.write(kv)
        for tensor in tensors:
            write_tensor(fp, *tensor)
        pad = (-fp.tell()) % 32
        fp.write(b"\0" * pad)
        fp.write(bytes(i % 256 for i in range(288)))


def require_equal(actual, expected):
    if actual != expected:
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def main():
    tool = load_tool()
    planner = tool.load_planner()
    with tempfile.TemporaryDirectory(prefix="glm-dsa-locality-") as tmp:
        tmp_path = Path(tmp)
        gguf_path = tmp_path / "fake.gguf"
        hotlist_path = tmp_path / "hotlist.txt"
        write_fake_gguf(gguf_path)
        hotlist_path.write_text(
            "# ds4 selected-id hotlist v1\n"
            "3 2 10 0\n"
            "3 2 10 0\n"
            "4 1 7 0\n"
        )
        gguf = planner.parse_gguf_metadata(gguf_path)
        entries = tool.parse_hotlist(hotlist_path)
        require_equal(len(entries), 2)
        require_equal(entries[0].rank, 1)
        require_equal(entries[1].rank, 3)
        layouts = tool.build_layouts(planner, gguf, entries)
        require_equal(layouts[0].gate.start, gguf.data_start + 32)
        require_equal(layouts[0].up.start, gguf.data_start + 80)
        require_equal(layouts[0].down.start, gguf.data_start + 128)
        require_equal(layouts[0].bytes, 48)
        require_equal(layouts[0].span, 112)
        metrics = tool.sequence_metrics([part for layout in layouts for part in layout.parts])
        require_equal(metrics.tasks, 6)
        require_equal(metrics.read_bytes, 96)
        pack_data = tmp_path / "pack.bin"
        pack_index = tmp_path / "pack.txt"
        tool.write_pack(gguf_path, hotlist_path, layouts, pack_data, pack_index, 1, False)
        require_equal(pack_data.stat().st_size, 96)
        rows = [line for line in pack_index.read_text().splitlines() if line and not line.startswith("#")]
        require_equal(len(rows), 2)

    print("GLM-DSA hotlist locality test: PASS")


if __name__ == "__main__":
    main()
