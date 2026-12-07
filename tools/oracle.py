#!/usr/bin/env python
"""Write real-model parity fixtures with onnxruntime as the oracle.

The manifest is --manifest, else tools/fixtures.local.toml when it exists
(a gitignored copy with this machine's paths), else tools/fixtures.toml.
`$TURBONNX_MODELS` (and any other `$VAR` or leading `~`) in a path is
expanded from the environment.

For each [[model]] in the manifest (see tools/fixtures.toml) this writes,
under --out/<name>/:
  model.onnx                     a copy of the model;
  test_data_set_<k>/input_<i>.pb one per non-initializer graph input, in
                                 graph order;
  test_data_set_<k>/output_<i>.pb ORT's outputs, in graph-output order;
  meta.json                      {"ort_version", "rtol", "atol",
                                 "ort_ms_1thread", "ort_ms_default",
                                 "parity", ...}.

Each input is filled from its manifest entry, one of:
  {low, high}         numpy.random.default_rng(seed).uniform(low, high) in
                      the input's dtype;
  {value}             a fixed fill;
  {image, mean, std}  a photo resized to the input's H x W by macOS `sips`
                      (aspect ratio not kept), RGB scaled to 0..1, then
                      (pixel - mean) / std, laid out NCHW;
  {speech, voice, rate}  the sentence spoken by macOS `say -v <voice>` as
                      16-bit PCM at `rate` Hz, scaled to -1..1, then
                      zero-padded or trimmed to the input's last dim.
Static dims come from the model; each dim_param takes its value from the
set's `dims` table, and a missing one is an error. The generated .bmp and
.wav files stay in the model's fixture directory, outside the repo.

A model with `parity = "semantic"` is also run with graph optimisations off.
ORT's unfused outputs must pass the model's semantic check against ORT's
default outputs, or generation fails: a check ORT cannot meet against itself
means the input or the metric is wrong. The measured self-agreement goes into
meta.json, one entry per set. Integer ops are exact, so for such a model the
unfused run on set 0 also records every ConvInteger and MatMulInteger node:
int_nodes/<node index>/input_<i>.pb holds the node's non-initializer inputs
(in node order) and output_<i>.pb its outputs, for an exact per-node check.

The ORT timings are the median of 20 runs after 3 warm-ups, on set 0, with
one intra-op thread and with ORT's default thread count. Outputs come from
the default session: CPUExecutionProvider, default graph optimisations.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import time
import tomllib
import wave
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


def resolve(path: str) -> Path:
    """A manifest path with `$VAR`s and a leading `~` expanded."""
    expanded = os.path.expandvars(path)
    if "$" in expanded:
        raise SystemExit(f"{path}: set the environment variable it names (e.g. TURBONNX_MODELS)")
    return Path(expanded).expanduser()


def load_image(spec: dict, height: int, width: int, work: Path) -> np.ndarray:
    """The photo as normalised CHW float, via a sips-written 24-bit BMP."""
    src = resolve(spec["image"])
    bmp = work / f"{src.stem}_{width}x{height}.bmp"
    subprocess.run(
        ["sips", "-s", "format", "bmp", "--resampleHeightWidth", str(height), str(width),
         str(src), "--out", str(bmp)],
        check=True, capture_output=True,
    )
    data = bmp.read_bytes()
    (offset,) = struct.unpack_from("<I", data, 10)
    w, h, _, bpp, compression = struct.unpack_from("<iiHHI", data, 18)
    if (w, abs(h), bpp, compression) != (width, height, 24, 0):
        raise SystemExit(f"{bmp}: expected an uncompressed 24-bit {width}x{height} BMP")
    stride = (w * 3 + 3) // 4 * 4
    rows = np.frombuffer(data, np.uint8, stride * height, offset).reshape(height, stride)
    bgr = rows[:, : w * 3].reshape(height, w, 3)
    if h > 0:  # a positive height means bottom-up rows
        bgr = bgr[::-1]
    rgb = bgr[:, :, ::-1].astype(np.float64) / 255.0
    normalised = (rgb - np.array(spec["mean"])) / np.array(spec["std"])
    return normalised.transpose(2, 0, 1)


def load_speech(spec: dict, samples: int, work: Path) -> np.ndarray:
    """The spoken sentence as -1..1 float samples, padded or trimmed."""
    wav = work / "speech.wav"
    rate = int(spec["rate"])
    subprocess.run(
        ["say", "-v", spec["voice"], "-o", str(wav), "--file-format=WAVE",
         f"--data-format=LEI16@{rate}", spec["speech"]],
        check=True, capture_output=True,
    )
    with wave.open(str(wav)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, rate):
            raise SystemExit(f"{wav}: expected mono 16-bit PCM at {rate} Hz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0
    out = np.zeros(samples)
    n = min(samples, len(pcm))
    out[:n] = pcm[:n]
    return out


def make_input(
    value_info, spec: dict, data_set: dict, work: Path, rng: np.random.Generator
) -> np.ndarray:
    dtype = helper.tensor_dtype_to_np_dtype(value_info.type.tensor_type.elem_type)
    shape = input_shape(value_info, data_set["dims"])
    if "value" in spec:
        return np.full(shape, spec["value"], dtype=dtype)
    if "image" in spec:
        one = load_image(spec, shape[-2], shape[-1], work)
        return np.broadcast_to(one, shape).astype(dtype)
    if "speech" in spec:
        one = load_speech(spec, shape[-1], work)
        return np.broadcast_to(one, shape).astype(dtype)
    # `rng` is shared across every uniform input of this data set (see the
    # caller), drawn from in graph-input order, so two same-shaped uniform
    # inputs of one set get different data instead of identical draws from
    # two independently-seeded generators.
    return rng.uniform(spec["low"], spec["high"], size=shape).astype(dtype)


def ctc_collapse(frames: np.ndarray, blank: int) -> list[int]:
    """Greedy CTC: merge repeated frame tokens, then drop the blank."""
    out, prev = [], None
    for token in frames.tolist():
        if token != prev and token != blank:
            out.append(token)
        prev = token
    return out


def detections(boxes: np.ndarray, logits: np.ndarray, score_threshold: float) -> list:
    """(batch, class, cxcywh box) for each query whose best sigmoid score passes."""
    best = 1.0 / (1.0 + np.exp(-logits.astype(np.float64).max(-1)))
    classes = logits.argmax(-1)
    return [
        (int(b), int(classes[b, q]), boxes[b, q].astype(np.float64))
        for b, q in zip(*np.nonzero(best >= score_threshold))
    ]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def semantic_agreement(entry: dict, got: list, want: list) -> dict:
    """How well `got` agrees with `want` on the model's semantic metric."""
    if entry["metric"] == "ctc":
        g, w = got[0].argmax(-1), want[0].argmax(-1)
        blank = entry["blank"]
        return {
            "argmax_agreement": float((g == w).mean()),
            "sequence_equal": all(
                ctc_collapse(gr, blank) == ctc_collapse(wr, blank) for gr, wr in zip(g, w)
            ),
        }
    if entry["metric"] == "detection":
        threshold = entry["score_threshold"]
        g, w = detections(*got, threshold), detections(*want, threshold)
        used, ious, matched = set(), [], len(g) == len(w)
        for wb, wc, wbox in w:
            hits = [
                i for i, (gb, gc, gbox) in enumerate(g)
                if gb == wb and gc == wc and iou(gbox, wbox) >= entry["iou_threshold"]
            ]
            if len(hits) != 1 or hits[0] in used:
                matched = False
                continue
            used.add(hits[0])
            ious.append(iou(g[hits[0]][2], wbox))
        return {
            "detections": len(w),
            "other_detections": len(g),
            "matched": matched,
            "min_iou": round(min(ious), 4) if ious else None,
        }
    raise SystemExit(f"{entry['name']}: unknown semantic metric '{entry['metric']}'")


def semantic_meta(entry: dict, results: list[dict]) -> dict:
    """meta.json fields for a semantic model; exits if ORT fails its own check."""
    name = entry["name"]
    if entry["metric"] == "ctc":
        if not all(r["sequence_equal"] for r in results):
            raise SystemExit(f"{name}: ORT unfused fails the CTC sequence check: {results}")
        return {
            "metric": "ctc",
            "blank": entry["blank"],
            "ort_unfused_argmax_agreement": [r["argmax_agreement"] for r in results],
        }
    if any(r["detections"] < 2 or not r["matched"] for r in results):
        raise SystemExit(
            f"{name}: needs >= 2 ORT detections, all matched by ORT unfused: {results}"
        )
    return {
        "metric": "detection",
        "score_threshold": entry["score_threshold"],
        "iou_threshold": entry["iou_threshold"],
        "ort_default_detections": [r["detections"] for r in results],
        "ort_unfused_detections": [r["other_detections"] for r in results],
        "ort_unfused_min_iou": [r["min_iou"] for r in results],
    }


def median_ms(session: ort.InferenceSession, feed: dict) -> float:
    for _ in range(WARMUPS):
        session.run(None, feed)
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000.0)
    return round(statistics.median(times), 3)


def session(src: Path, level=None, threads=None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if level is not None:
        opts.graph_optimization_level = level
    if threads is not None:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(src), opts, providers=["CPUExecutionProvider"])


INT_OPS = ("ConvInteger", "MatMulInteger")


def write_int_nodes(src: Path, feed: dict, out: Path) -> int:
    """Records ORT-unfused inputs and outputs of every integer node (see the
    module doc), by exposing them as extra graph outputs of a scratch copy."""
    model = onnx.load(str(src))
    graph = model.graph
    initializers = {t.name for t in graph.initializer}
    nodes = [(i, n) for i, n in enumerate(graph.node) if n.op_type in INT_OPS]
    exposed = {o.name for o in graph.output} | {vi.name for vi in graph.input}
    for _, node in nodes:
        for name in [*node.input, *node.output]:
            if name and name not in initializers and name not in exposed:
                graph.output.append(onnx.ValueInfoProto(name=name))
                exposed.add(name)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    scratch = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in scratch.get_outputs()]
    values = dict(zip(names, scratch.run(None, feed)))
    values.update(feed)
    for i, node in nodes:
        node_dir = out / "int_nodes" / str(i)
        node_dir.mkdir(parents=True)
        ins = [n for n in node.input if n and n not in initializers]
        for k, name in enumerate(ins):
            tensor = numpy_helper.from_array(np.asarray(values[name]), name)
            (node_dir / f"input_{k}.pb").write_bytes(tensor.SerializeToString())
        for k, name in enumerate(node.output):
            tensor = numpy_helper.from_array(np.asarray(values[name]), name)
            (node_dir / f"output_{k}.pb").write_bytes(tensor.SerializeToString())
    return len(nodes)


def write_model(entry: dict, out_root: Path) -> int:
    name = entry["name"]
    src = resolve(entry["path"])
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

    parity = entry.get("parity", "elementwise")
    default = session(src)
    unfused = (
        session(src, level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        if parity == "semantic"
        else None
    )
    first_feed = None
    agreement = []
    for k, data_set in enumerate(entry["sets"]):
        feed = {}
        rng = np.random.default_rng(data_set.get("seed"))
        for vi in graph_inputs:
            if vi.name not in specs:
                raise SystemExit(f"{name}: no inputs.{vi.name} entry")
            feed[vi.name] = make_input(vi, specs[vi.name], data_set, out, rng)
        outputs = default.run(None, feed)
        if unfused is not None:
            agreement.append(semantic_agreement(entry, unfused.run(None, feed), outputs))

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

    meta = {
        "ort_version": ort.__version__,
        "rtol": entry["rtol"],
        "atol": entry["atol"],
        "ort_ms_1thread": median_ms(session(src, threads=1), first_feed),
        "ort_ms_default": median_ms(default, first_feed),
        "parity": parity,
    }
    if unfused is not None:
        meta.update(semantic_meta(entry, agreement))
        meta["int_nodes"] = write_int_nodes(src, first_feed, out)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {len(entry['sets'])} sets, {meta}")
    return len(entry["sets"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", help="comma-separated model names to (re)write")
    args = parser.parse_args()

    tools = Path(__file__).resolve().parent
    manifest_path = args.manifest or next(
        p for p in (tools / "fixtures.local.toml", tools / "fixtures.toml") if p.exists()
    )
    print(f"manifest: {manifest_path}")
    models = tomllib.loads(manifest_path.read_text())["model"]
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {m["name"] for m in models}
        if unknown:
            raise SystemExit(f"--only: no models named {sorted(unknown)}")
        models = [m for m in models if m["name"] in wanted]
    args.out.expanduser().mkdir(parents=True, exist_ok=True)
    total = 0
    for entry in models:
        total += write_model(entry, args.out.expanduser())
    print(f"{len(models)} models, {total} sets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
