#!/usr/bin/env python3
"""Analyze GLM-DSA selected-expert hotlist locality inside a GGUF file.

The tool only needs the GGUF tensor directory for reporting.  Optional pack
writing copies selected expert slices into a compact sidecar file, leaving the
source GGUF untouched.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable


GIB = 1024**3
MIB = 1024**2


@dataclass(frozen=True)
class HotlistEntry:
    rank: int
    layer: int
    expert: int
    hits: int
    weight: float


@dataclass(frozen=True)
class PartRange:
    part: str
    start: int
    size: int

    @property
    def end(self) -> int:
        return self.start + self.size


@dataclass(frozen=True)
class ExpertLayout:
    entry: HotlistEntry
    gate: PartRange
    up: PartRange
    down: PartRange

    @property
    def parts(self) -> tuple[PartRange, PartRange, PartRange]:
        return self.gate, self.up, self.down

    @property
    def bytes(self) -> int:
        return self.gate.size + self.up.size + self.down.size

    @property
    def span(self) -> int:
        lo = min(part.start for part in self.parts)
        hi = max(part.end for part in self.parts)
        return hi - lo


@dataclass(frozen=True)
class SequenceMetrics:
    tasks: int
    read_bytes: int
    span: int
    forward_gap: int
    seek_distance: int
    backward_jumps: int
    max_jump: int


@dataclass(frozen=True)
class MergeMetrics:
    runs: int
    read_bytes: int
    span: int
    gap_bytes: int
    largest_gap: int


def load_planner() -> Any:
    path = Path(__file__).resolve().with_name("glm_dsa_plan.py")
    spec = importlib.util.spec_from_file_location("glm_dsa_plan", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"error: could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fmt_bytes(n: int | float) -> str:
    n = float(n)
    if abs(n) >= GIB:
        return f"{n / GIB:.2f} GiB"
    if abs(n) >= MIB:
        return f"{n / MIB:.2f} MiB"
    return f"{n:.0f} B"


def percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    if len(values) == 1:
        return values[0]
    idx = int(round((pct / 100.0) * (len(values) - 1)))
    return values[max(0, min(len(values) - 1, idx))]


def parse_hotlist(path: Path, limit: int | None = None) -> tuple[HotlistEntry, ...]:
    entries: list[HotlistEntry] = []
    seen: set[tuple[int, int]] = set()
    raw_rank = 0
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) < 3:
            raise SystemExit(f"error: {path}:{lineno}: expected layer expert hits [weight]")
        try:
            layer = int(cols[0])
            expert = int(cols[1])
            hits = int(float(cols[2]))
            weight = float(cols[3]) if len(cols) > 3 else 0.0
        except ValueError as exc:
            raise SystemExit(f"error: {path}:{lineno}: bad numeric field: {exc}") from exc
        key = (layer, expert)
        raw_rank += 1
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            HotlistEntry(
                rank=raw_rank,
                layer=layer,
                expert=expert,
                hits=hits,
                weight=weight,
            )
        )
        if limit is not None and len(entries) >= limit:
            break
    if not entries:
        raise SystemExit(f"error: {path} contains no hotlist entries")
    return tuple(entries)


def per_expert_bytes(tensor: Any, expert: int) -> int:
    if len(tensor.dims) != 3:
        raise SystemExit(f"error: routed tensor {tensor.name} is not 3D")
    n_experts = int(tensor.dims[2])
    if expert < 0 or expert >= n_experts:
        raise SystemExit(f"error: expert {expert} is out of range for {tensor.name}")
    if tensor.bytes % n_experts != 0:
        raise SystemExit(f"error: tensor {tensor.name} bytes are not divisible by experts")
    return tensor.bytes // n_experts


def part_range(
    planner: Any,
    tensor_by_name: dict[str, Any],
    data_start: int,
    layer: int,
    expert: int,
    part: str,
) -> PartRange:
    suffix = {
        "gate": "ffn_gate_exps.weight",
        "up": "ffn_up_exps.weight",
        "down": "ffn_down_exps.weight",
    }[part]
    name = f"blk.{layer}.{suffix}"
    tensor = tensor_by_name.get(name)
    if tensor is None:
        raise SystemExit(f"error: GGUF is missing routed tensor {name}")
    size = per_expert_bytes(tensor, expert)
    start = data_start + tensor.rel_offset + expert * size
    return PartRange(part=part, start=start, size=size)


def build_layouts(planner: Any, gguf: Any, entries: Iterable[HotlistEntry]) -> tuple[ExpertLayout, ...]:
    tensor_by_name = {tensor.name: tensor for tensor in gguf.tensors}
    layouts: list[ExpertLayout] = []
    for entry in entries:
        layouts.append(
            ExpertLayout(
                entry=entry,
                gate=part_range(planner, tensor_by_name, gguf.data_start, entry.layer, entry.expert, "gate"),
                up=part_range(planner, tensor_by_name, gguf.data_start, entry.layer, entry.expert, "up"),
                down=part_range(planner, tensor_by_name, gguf.data_start, entry.layer, entry.expert, "down"),
            )
        )
    return tuple(layouts)


def sequence_metrics(tasks: list[PartRange]) -> SequenceMetrics:
    if not tasks:
        return SequenceMetrics(0, 0, 0, 0, 0, 0, 0)
    read_bytes = sum(task.size for task in tasks)
    span = max(task.end for task in tasks) - min(task.start for task in tasks)
    forward_gap = 0
    seek_distance = 0
    backward_jumps = 0
    max_jump = 0
    for prev, cur in zip(tasks, tasks[1:]):
        if cur.start >= prev.end:
            forward_gap += cur.start - prev.end
        if cur.start < prev.start:
            backward_jumps += 1
        jump = abs(cur.start - prev.start)
        seek_distance += jump
        max_jump = max(max_jump, jump)
    return SequenceMetrics(
        tasks=len(tasks),
        read_bytes=read_bytes,
        span=span,
        forward_gap=forward_gap,
        seek_distance=seek_distance,
        backward_jumps=backward_jumps,
        max_jump=max_jump,
    )


def merge_metrics(tasks: list[PartRange], max_gap: int) -> MergeMetrics:
    if not tasks:
        return MergeMetrics(0, 0, 0, 0, 0)
    ranges = sorted((task.start, task.end) for task in tasks)
    read_bytes = sum(end - start for start, end in ranges)
    span = ranges[-1][1] - ranges[0][0]
    runs = 1
    gap_bytes = 0
    largest_gap = 0
    cur_end = ranges[0][1]
    for start, end in ranges[1:]:
        if start <= cur_end + max_gap:
            cur_end = max(cur_end, end)
            continue
        gap = start - cur_end
        gap_bytes += gap
        largest_gap = max(largest_gap, gap)
        runs += 1
        cur_end = end
    return MergeMetrics(runs, read_bytes, span, gap_bytes, largest_gap)


def print_report(gguf: Any, hotlist: Path, layouts: tuple[ExpertLayout, ...]) -> None:
    tasks = [part for layout in layouts for part in layout.parts]
    seq = sequence_metrics(tasks)
    physical_4k = merge_metrics(tasks, 4096)
    physical_1m = merge_metrics(tasks, MIB)
    triplet_spans = sorted(layout.span for layout in layouts)
    triplet_bytes = [layout.bytes for layout in layouts]
    gate_up_gaps = sorted(abs(layout.up.start - layout.gate.end) for layout in layouts)
    up_down_gaps = sorted(abs(layout.down.start - layout.up.end) for layout in layouts)
    layers = sorted({layout.entry.layer for layout in layouts})
    total_hits = sum(layout.entry.hits for layout in layouts)
    packed_bytes = seq.read_bytes
    current_span_ratio = seq.span / seq.read_bytes if seq.read_bytes else 0.0
    packed_ratio = 1.0

    print("GLM-DSA hotlist locality report")
    print(f"  gguf: {gguf.path}")
    print(f"  hotlist: {hotlist}")
    print(f"  entries: {len(layouts)}")
    print(f"  layers covered: {len(layers)} ({layers[0]}..{layers[-1]})")
    print(f"  hotlist hits covered: {total_hits}")
    print(f"  selected read bytes: {fmt_bytes(seq.read_bytes)}")
    print("")
    print("Current GGUF, hotlist request order")
    print(f"  tasks: {seq.tasks} (gate/up/down per entry)")
    print(f"  physical span touched: {fmt_bytes(seq.span)}")
    print(f"  span/read ratio: {current_span_ratio:.2f}x")
    print(f"  forward holes in request order: {fmt_bytes(seq.forward_gap)}")
    print(f"  absolute task-to-task seek distance: {fmt_bytes(seq.seek_distance)}")
    print(f"  backward jumps: {seq.backward_jumps}")
    print(f"  largest task jump: {fmt_bytes(seq.max_jump)}")
    print("")
    print("Current GGUF, if read in physical order")
    print(f"  merged runs within 4 KiB: {physical_4k.runs}")
    print(f"  merged runs within 1 MiB: {physical_1m.runs}")
    print(f"  gap bytes between 4 KiB runs: {fmt_bytes(physical_4k.gap_bytes)}")
    print(f"  largest physical gap: {fmt_bytes(physical_4k.largest_gap)}")
    print("")
    print("Per-expert triplet locality")
    print(f"  median triplet bytes: {fmt_bytes(int(statistics.median(triplet_bytes)))}")
    print(f"  median triplet span: {fmt_bytes(int(statistics.median(triplet_spans)))}")
    print(f"  p95 triplet span: {fmt_bytes(percentile(triplet_spans, 95))}")
    print(f"  max triplet span: {fmt_bytes(max(triplet_spans))}")
    print(f"  median gate->up gap: {fmt_bytes(int(statistics.median(gate_up_gaps)))}")
    print(f"  median up->down gap: {fmt_bytes(int(statistics.median(up_down_gaps)))}")
    print("")
    print("Ideal sidecar-pack estimate")
    print(f"  packed data bytes: {fmt_bytes(packed_bytes)}")
    print(f"  packed span/read ratio: {packed_ratio:.2f}x")
    print(f"  contiguous triplets: {len(layouts)}")
    print(
        "  note: this estimates layout opportunity only; runtime still needs a "
        "sidecar-aware expert loader to benchmark it."
    )


def copy_range(src: BinaryIO, dst: BinaryIO, start: int, size: int, bufsize: int = 8 * MIB) -> None:
    src.seek(start)
    remaining = size
    while remaining:
        chunk = min(remaining, bufsize)
        data = src.read(chunk)
        if len(data) != chunk:
            raise SystemExit("error: short read while writing expert pack")
        dst.write(data)
        remaining -= chunk


def write_pack(
    gguf_path: Path,
    hotlist_path: Path,
    layouts: tuple[ExpertLayout, ...],
    data_path: Path,
    index_path: Path,
    align: int,
    force: bool,
) -> None:
    if data_path.exists() and not force:
        raise SystemExit(f"error: {data_path} exists; pass --force to overwrite")
    if index_path.exists() and not force:
        raise SystemExit(f"error: {index_path} exists; pass --force to overwrite")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    total = sum(layout.bytes for layout in layouts)
    written = 0
    rows: list[str] = []
    with gguf_path.open("rb") as src, data_path.open("wb") as dst:
        for i, layout in enumerate(layouts, 1):
            if align > 1:
                pad = (-dst.tell()) % align
                if pad:
                    dst.write(b"\0" * pad)
            offsets: dict[str, int] = {}
            sizes: dict[str, int] = {}
            for part in layout.parts:
                offsets[part.part] = dst.tell()
                sizes[part.part] = part.size
                copy_range(src, dst, part.start, part.size)
                written += part.size
            rows.append(
                f"{layout.entry.layer}\t{layout.entry.expert}\t"
                f"{offsets['gate']}\t{sizes['gate']}\t"
                f"{offsets['up']}\t{sizes['up']}\t"
                f"{offsets['down']}\t{sizes['down']}\t"
                f"{layout.entry.hits}\t{layout.entry.rank}\n"
            )
            if i == len(layouts) or i % 100 == 0:
                pct = written * 100.0 / total if total else 100.0
                print(
                    f"pack copy: {i}/{len(layouts)} entries, "
                    f"{fmt_bytes(written)}/{fmt_bytes(total)} ({pct:.1f}%)",
                    file=sys.stderr,
                )
    with index_path.open("w") as fp:
        fp.write("# ds4 streaming expert sidecar pack v1\n")
        fp.write(f"# source_gguf {gguf_path}\n")
        fp.write(f"# source_hotlist {hotlist_path}\n")
        fp.write(f"# data_file {data_path}\n")
        fp.write(f"# entries {len(layouts)}\n")
        fp.write("# columns: layer expert gate_offset gate_bytes up_offset up_bytes down_offset down_bytes hits rank\n")
        fp.writelines(rows)
    print(f"wrote pack data: {data_path}")
    print(f"wrote pack index: {index_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze or pack GLM-DSA hot expert locality.")
    parser.add_argument("--gguf", required=True, type=Path, help="source ds4-native GLM GGUF")
    parser.add_argument("--hotlist", required=True, type=Path, help="selected-id hotlist text file")
    parser.add_argument("--limit", type=int, help="only use the first N unique hotlist entries")
    parser.add_argument("--write-pack-data", type=Path, help="write compact expert sidecar data")
    parser.add_argument("--write-pack-index", type=Path, help="write compact expert sidecar index")
    parser.add_argument("--pack-align", type=int, default=4096, help="align each packed triplet start")
    parser.add_argument("--force", action="store_true", help="overwrite pack outputs")
    args = parser.parse_args()

    if (args.write_pack_data is None) != (args.write_pack_index is None):
        raise SystemExit("--write-pack-data and --write-pack-index must be used together")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.pack_align < 1:
        raise SystemExit("--pack-align must be positive")

    planner = load_planner()
    gguf = planner.parse_gguf_metadata(args.gguf)
    entries = parse_hotlist(args.hotlist, args.limit)
    layouts = build_layouts(planner, gguf, entries)
    print_report(gguf, args.hotlist, layouts)
    if args.write_pack_data and args.write_pack_index:
        write_pack(
            args.gguf,
            args.hotlist,
            layouts,
            args.write_pack_data,
            args.write_pack_index,
            args.pack_align,
            args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
