#!/usr/bin/env python
"""Write real-model parity fixtures with onnxruntime as the oracle.

For each [[model]] in --manifest (see tools/fixtures.toml) this writes, under
--out/<name>/:
  model.onnx                     a copy of the model;
  test_data_set_<k>/input_<i>.pb one per non-initializer graph input, in
                                 graph order;
  test_data_set_<k>/output_<i>.pb ORT's outputs, in graph-output order;
  meta.json                      {"ort_version", "rtol", "atol",
                                 "ort_ms_1thread", "ort_ms_default"}.

Inputs are numpy.random.default_rng(seed).uniform(low, high) in the input's
dtype, or a fixed `value`. Static dims come from the model; each dim_param
takes its value from the set's `dims` table, and a missing one is an error.

The ORT timings are the median of 20 runs after 3 warm-ups, on set 0, with
one intra-op thread and with ORT's default thread count. Outputs come from
the default session: CPUExecutionProvider, default graph optimisations.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

WARMUPS = 3
RUNS = 20


def input_shape(value_info, dims: dict) -> list[int]:
    shape = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            shape.append(d.dim_value)
        elif d.dim_param in dims:
            shape.append(int(dims[d.dim_param]))
        else:
            raise SystemExit(
                f"input '{value_info.name}': dim_param '{d.dim_param}' has no "
                f"value in the set's dims table"
            )
    return shape


def make_input(value_info, spec: dict, dims: dict, seed: int) -> np.ndarray:
    dtype = helper.tensor_dtype_to_np_dtype(value_info.type.tensor_type.elem_type)
    shape = input_shape(value_info, dims)
    if "value" in spec:
        return np.full(shape, spec["value"], dtype=dtype)
    rng = np.random.default_rng(seed)
    return rng.uniform(spec["low"], spec["high"], size=shape).astype(dtype)


def median_ms(session: ort.InferenceSession, feed: dict) -> float:
    for _ in range(WARMUPS):
        session.run(None, feed)
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000.0)
    return round(statistics.median(times), 3)


def write_model(entry: dict, out_root: Path) -> int:
    name = entry["name"]
    src = Path(entry["path"]).expanduser()
    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copyfile(src, out / "model.onnx")

    graph = onnx.load(str(src), load_external_data=False).graph
    initializers = {t.name for t in graph.initializer}
    graph_inputs = [vi for vi in graph.input if vi.name not in initializers]
    specs = entry["inputs"]
    unknown = set(specs) - {vi.name for vi in graph_inputs}
    if unknown:
        raise SystemExit(f"{name}: inputs {sorted(unknown)} are not graph inputs")

    default = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    first_feed = None
    for k, data_set in enumerate(entry["sets"]):
        feed = {}
        for vi in graph_inputs:
            if vi.name not in specs:
                raise SystemExit(f"{name}: no inputs.{vi.name} entry")
            feed[vi.name] = make_input(vi, specs[vi.name], data_set["dims"], data_set["seed"])
        outputs = default.run(None, feed)

        set_dir = out / f"test_data_set_{k}"
        set_dir.mkdir()
        for i, vi in enumerate(graph_inputs):
            tensor = numpy_helper.from_array(feed[vi.name], vi.name)
            (set_dir / f"input_{i}.pb").write_bytes(tensor.SerializeToString())
        for i, (vi, value) in enumerate(zip(graph.output, outputs)):
            tensor = numpy_helper.from_array(np.asarray(value), vi.name)
            (set_dir / f"output_{i}.pb").write_bytes(tensor.SerializeToString())
        if k == 0:
            first_feed = feed

    one_thread_opts = ort.SessionOptions()
    one_thread_opts.intra_op_num_threads = 1
    one_thread = ort.InferenceSession(
        str(src), one_thread_opts, providers=["CPUExecutionProvider"]
    )
    meta = {
        "ort_version": ort.__version__,
        "rtol": entry["rtol"],
        "atol": entry["atol"],
        "ort_ms_1thread": median_ms(one_thread, first_feed),
        "ort_ms_default": median_ms(default, first_feed),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {len(entry['sets'])} sets, {meta}")
    return len(entry["sets"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    manifest = tomllib.loads(args.manifest.read_text())
    args.out.expanduser().mkdir(parents=True, exist_ok=True)
    total = 0
    for entry in manifest["model"]:
        total += write_model(entry, args.out.expanduser())
    print(f"{len(manifest['model'])} models, {total} sets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
