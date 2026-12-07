#!/usr/bin/env python
"""Vendor ONNX node-level backend tests that M1 can run.

The onnx==1.23.2 wheel ships the Python generators for the per-op "node"
backend tests (onnx/backend/test/case/node/*.py) but does not ship their
rendered model.onnx / *.pb fixture files on disk — older onnx wheels did,
this one doesn't. So this script first materializes them (once, into the
onnx package's own backend/test/data/node directory, which lives under
tools/.venv and is gitignored) using onnx's own loader, exactly as onnx's
`onnx.backend.test.cmd_tools generate-data` does for its other test kinds.
It then filters those materialized tests down to the ones M1 can exercise
and copies them into --out.

A test is copied when all three hold:
  - every node in model.onnx uses an op from --ops, in the default domain
    (empty string or "ai.onnx");
  - every graph input, output and initializer uses one of the M1 dtypes
    (TensorProto codes 1, 11, 7, 6, 3, 2, 9 - F32, F64, I64, I32, I8, U8,
    Bool);
  - every Cast node's `to` attribute is one of those same dtypes.

Prints the number of copied tests per op in --ops, including any op with 0.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

M1_DTYPES = {1, 11, 7, 6, 3, 2, 9}  # F32, F64, I64, I32, I8, U8, Bool


def ensure_node_data_on_disk(onnx_pkg: Path) -> Path:
    """Materialize onnx's node backend tests on disk if not already there."""
    node_dir = onnx_pkg / "backend" / "test" / "data" / "node"
    if node_dir.is_dir() and any(node_dir.iterdir()):
        return node_dir

    from onnx import TensorProto, numpy_helper
    from onnx.backend.test.loader import load_node_model_tests

    def write_side(case_dir: Path, prefix: str, graph_values, values) -> None:
        for j, value in enumerate(values):
            path = case_dir / f"{prefix}_{j}.pb"
            vtype = graph_values[j].type
            if vtype.HasField("map_type"):
                data = numpy_helper.from_dict(value, graph_values[j].name)
            elif vtype.HasField("sequence_type"):
                data = numpy_helper.from_list(value, graph_values[j].name)
            elif vtype.HasField("optional_type"):
                data = numpy_helper.from_optional(value, graph_values[j].name)
            elif isinstance(value, TensorProto):
                data = value
            else:
                data = numpy_helper.from_array(value, graph_values[j].name)
            path.write_bytes(data.SerializeToString())

    node_dir.mkdir(parents=True, exist_ok=True)
    for case in load_node_model_tests():
        case_dir = node_dir / case.name
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "model.onnx").write_bytes(case.model.SerializeToString())
        for i, (inputs, outputs) in enumerate(case.data_sets):
            ds_dir = case_dir / f"test_data_set_{i}"
            ds_dir.mkdir(parents=True, exist_ok=True)
            write_side(ds_dir, "input", case.model.graph.input, inputs)
            write_side(ds_dir, "output", case.model.graph.output, outputs)
    return node_dir


def is_m1_op(node, ops: set[str]) -> bool:
    return node.domain in ("", "ai.onnx") and node.op_type in ops


def value_dtype_ok(value_info) -> bool:
    t = value_info.type
    if not t.HasField("tensor_type"):
        return False
    return t.tensor_type.elem_type in M1_DTYPES


def model_is_m1_eligible(model, ops: set[str]) -> bool:
    graph = model.graph
    if not all(is_m1_op(node, ops) for node in graph.node):
        return False
    if not all(value_dtype_ok(v) for v in graph.input):
        return False
    if not all(value_dtype_ok(v) for v in graph.output):
        return False
    if not all(init.data_type in M1_DTYPES for init in graph.initializer):
        return False
    for node in graph.node:
        if node.op_type != "Cast":
            continue
        to = next((a.i for a in node.attribute if a.name == "to"), None)
        if to not in M1_DTYPES:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-pkg", required=True, type=Path)
    parser.add_argument("--ops", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import onnx

    ops = [
        line.strip()
        for line in args.ops.read_text().splitlines()
        if line.strip()
    ]
    ops_set = set(ops)

    node_dir = ensure_node_data_on_disk(args.onnx_pkg)

    args.out.mkdir(parents=True, exist_ok=True)
    counts = {op: 0 for op in ops}

    for case_dir in sorted(node_dir.iterdir()):
        model_path = case_dir / "model.onnx"
        if not model_path.is_file():
            continue
        model = onnx.load_model(str(model_path), load_external_data=False)
        if not model_is_m1_eligible(model, ops_set):
            continue

        dest = args.out / case_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(case_dir, dest)

        ops_in_test = {node.op_type for node in model.graph.node}
        for op in ops_in_test & ops_set:
            counts[op] += 1

    for op in ops:
        print(f"{op}: {counts[op]}")

    zero = [op for op in ops if counts[op] == 0]
    if zero:
        print(f"ops with 0 tests: {', '.join(zero)}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
