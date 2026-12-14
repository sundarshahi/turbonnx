#!/usr/bin/env python
"""Compare turbonnx with onnxruntime per model and per op type, on fixture inputs.

Usage (from anywhere; a relative --out is taken from the repo root):

    tools/.venv/bin/python -I tools/o2_compare.py [--models a,b]
        [--threads both|1,2,default] [--isa dotprod] [--gate 1.10] [--nodes N]
        [--out docs/bench/o2-compare.md]
    tools/.venv/bin/python -I tools/o2_compare.py --rss-variants plain,base:<binary>,head
        [--runs-rss 10] [--threads 2,default] [--isa dotprod] [--models a,b]

Method (the O2 recon's, docs/superpowers/specs/2026-12-07-o2-recon.md):

- Input: each fixture's test_data_set_0/input_<i>.pb, fed to the i-th
  non-initializer graph input, the same tensors for both runtimes.
- turbonnx: `cargo build --release -p turbonnx-cli --message-format=json`
  first; the binary is the `executable` cargo reports for it, so cargo's own
  fingerprint decides it is current. --threads is a comma list of thread
  modes, `both` meaning `1,default`: a count n (nT) is RAYON_NUM_THREADS=n for
  turbonnx and intra_op_num_threads=n for ORT; default leaves both at their
  defaults.
- --isa sets TURBONNX_ISA for the turbonnx processes only (ORT can't be
  masked); without it they run at the native level. The header records
  `turbonnx isa` as the bench processes see it. Below i8mm on aarch64, ORT
  still runs SMMLA, so the int8 rows are flagged pessimistic (G1 spec G-R9).
- Totals (the summary and the x ratios) never come from a profiled run: ORT's
  profiler costs it real time per node (up to 2x on small models at default
  threads), so a profiled ORT total flatters turbonnx. They are timed
  interleaved, in ROUNDS rounds: each round is one fresh, unprofiled
  `turbonnx bench --inputs <set> --json` process (2 warm-ups + 3 timed runs;
  1 + 1 for the big four), then as many timed `InferenceSession.run` calls on
  one warmed ORT session made without profiling. Each side's total is the
  median of all its timed runs (21 each; 7 for the big four).
- Per-op tables only: `turbonnx bench --profile --json` (2 warm-ups + 7 timed
  runs; 1 + 7 for the big four), each op type's figure the median over runs
  of its per-run sum, `_session_bookkeeping` the run's wall time outside every
  kernel; and a second ORT session with enable_profiling (3 warm-ups + 10
  timed runs; 2 + 7 for the big four), each `*_kernel_time` event assigned to
  its `model_run` window, the op figure the median over timed runs. The %
  column is of the profiled turbonnx run.
- ORT's fused ops, and turbonnx's (FusedConv), are counted under the
  original op they stand in for (ORT_OP_MAP below). A turbonnx op that ORT fused away has an ORT time of 0.
  gap = turbonnx ms - ORT ms.
- --nodes N (0, the default, is off): from the same profiled runs, per model
  and thread mode, the N largest positive per-node gaps. turbonnx's
  node_profile medians are joined by node name with ORT's kernel events (event
  name minus `_kernel_time`, the median over timed runs of each run's sum);
  each conv's weight shape, kernel, stride and group come from the model's
  initializers and attributes. Nodes on one side only (ORT's fused or renamed
  ones, turbonnx's) are summed per side, the N largest named.
- --node NAME (repeatable): the named node gets a row in its model's per-node
  table after the top N, whatever its gap's sign (— for a side that lacks
  it), so a bar line can name its nodes before the run. A name that is no
  node of any measured model stops the run before any timing. Turns the
  per-node tables on by itself (top N 0 when --nodes is not given).
- RSS: turbonnx's peak RSS after load and after all runs comes from the bench
  JSON (default threads). The bar's figure, load plus one run, is the median
  of 3 separate `bench --warmup 0 --iters 1` processes (default threads).
  ORT's is the median of 3 `/usr/bin/time -l` max RSS readings of a cold
  Python child that loads the model and runs once, minus the median of 3 of a
  baseline child that only does the imports and reads the input. macOS only
  (`time -l`).
- Load average is recorded before and after each model (`uptime`'s three
  figures). With --max-load, each model first waits (up to --max-wait seconds
  of sleeping, summed over the run) until the 1-minute load average is at or
  below it; a model measured above it is flagged.

- --rss-variants (memory comparison only; no timing against ORT, no per-op
  tables): a comma list of turbonnx variants, `head` (the built binary),
  `plain` (the built binary with TURBONNX_ARENA_BYTES=0) and `base:<path>` (a
  binary built elsewhere, e.g. the task's BASE, R-O6). Each cell, per model,
  thread mode and variant, is the median of RSS_ROUNDS fresh processes, the
  variants interleaved round by round: `bench --warmup 0 --iters 1` (load + 1
  run) and `--iters <--runs-rss>` (after that many runs, whose timed samples
  give the variant's time). ORT's net RSS (as above) goes beside it.

Exit status: 1 when any model's median ratio (turbonnx / ORT) in any measured
thread mode exceeds --gate; 0 otherwise or without --gate.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import numpy_helper

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(
    os.environ.get("TURBONNX_FIXTURES", "~/.turbonnx/fixtures")
).expanduser()


def build_turbonnx() -> Path:
    """Builds turbonnx-cli and returns the binary cargo says it produced.
    Cargo's own fingerprint decides freshness, and its JSON names the path,
    so $CARGO_TARGET_DIR and `build.target-dir` are both honoured."""
    out = subprocess.run(
        ["cargo", "build", "--release", "-p", "turbonnx-cli", "--message-format=json",
         "--manifest-path", str(REPO / "Cargo.toml")],
        stdout=subprocess.PIPE, text=True, check=True,
    )
    return binary_from_cargo_messages(out.stdout.splitlines())


def binary_from_cargo_messages(lines: list[str]) -> Path:
    """The `turbonnx` executable in cargo's `compiler-artifact` messages."""
    exe = None
    for line in lines:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if (msg.get("reason") == "compiler-artifact"
                and msg.get("target", {}).get("name") == "turbonnx"
                and msg.get("executable")):
            exe = Path(msg["executable"])
    if exe is None or not exe.is_file():
        raise SystemExit(f"cargo build reported no turbonnx executable (got {exe})")
    return exe


def self_check() -> None:
    """`--self-check`: picking the binary out of cargo's JSON messages."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "turbonnx"
        exe.write_text("")

        def art(name, path):
            return json.dumps({
                "reason": "compiler-artifact", "target": {"name": name}, "executable": path,
            })

        lines = [
            "not json",
            art("turbonnx_onnx", None),
            art("turbonnx", str(exe)),
            json.dumps({"reason": "build-finished", "success": True}),
        ]
        assert binary_from_cargo_messages(lines) == exe
        for bad in ([art("turbonnx_onnx", None)], [art("turbonnx", str(Path(tmp) / "gone"))]):
            try:
                binary_from_cargo_messages(bad)
                raise AssertionError(f"must refuse {bad}")
            except SystemExit:
                pass
    # ORT's op buckets, and its kernel events assigned to their run windows.
    assert ort_bucket("ReorderOutput") == "Conv"
    assert ort_bucket("FusedConv") == "Conv"
    assert ort_bucket("Relu") == "Relu"

    def run(ts, dur):
        return {"cat": "Session", "name": "model_run", "ts": ts, "dur": dur}

    def kernel(ts, dur, op):
        return {"cat": "Node", "name": f"n_{op}_kernel_time", "ts": ts, "dur": dur,
                "args": {"op_name": op}}

    events = [
        run(0, 100), run(200, 100), run(400, 100),  # a warm-up, then two timed runs
        kernel(10, 5000, "Conv"),  # in the warm-up: dropped
        kernel(210, 1000, "FusedConv"), kernel(220, 500, "ReorderInput"),
        kernel(250, 2000, "Relu"),
        kernel(410, 3000, "Conv"),
        kernel(350, 9000, "Relu"),  # between runs: no window
    ]
    assert ops_per_run(events, 1) == [{"Conv": 1.5, "Relu": 2.0}, {"Conv": 3.0}]
    # --nodes: ORT's kernel events by node name per timed run, joined by name with turbonnx's
    # node_profile; the table keeps the largest positive gaps, the rest of each side is summed.
    def nk(ts, dur, node):
        return {"cat": "Node", "name": f"{node}_kernel_time", "ts": ts, "dur": dur,
                "args": {"op_name": "Conv"}}

    events = [
        run(0, 100), run(200, 100), run(400, 100),
        nk(10, 7000, "conv_a"),  # in the warm-up: dropped
        nk(210, 1000, "conv_a"), nk(230, 500, "conv_a"), nk(250, 250, "conv_b"), nk(260, 900, "conv_d"),
        nk(410, 3000, "conv_a"), nk(420, 750, "conv_b"), nk(430, 900, "conv_d"),
    ]
    per_node = nodes_per_run(events, 1)
    assert per_node == [{"conv_a": 1.5, "conv_b": 0.25, "conv_d": 0.9},
                        {"conv_a": 3.0, "conv_b": 0.75, "conv_d": 0.9}]
    ort_nodes = run_medians(per_node)
    assert ort_nodes == {"conv_a": 2.25, "conv_b": 0.5, "conv_d": 0.9}
    tnx_nodes = {"conv_a": 4.0, "conv_c": 0.625, "conv_d": 0.4}
    gaps, only_ort, only_tnx = node_join(tnx_nodes, ort_nodes)
    assert gaps == {"conv_a": 1.75, "conv_d": -0.5}
    assert only_ort == {"conv_b": 0.5} and only_tnx == {"conv_c": 0.625}
    table = node_table(tnx_nodes, {"conv_a": "FusedConv"}, ort_nodes,
                       {"conv_a": "W[8, 4, 3, 3] k3x3 s2x2 g1"}, 5)
    assert "| +1.750 | conv_a | FusedConv | 4.000 | 2.250 | W[8, 4, 3, 3] k3x3 s2x2 g1 |" in table
    assert not any("conv_d" in line for line in table), "a negative gap is not listed"
    assert "- Unmatched ORT nodes (fused or renamed): 1, 0.500 ms; largest: conv_b 0.500" in table
    assert "- Unmatched turbonnx nodes: 1, 0.625 ms; largest: conv_c 0.625" in table
    # --node: named nodes are listed after the top N whatever their gap (negative, one side
    # only), once each, and a top-N node is not repeated.
    table = node_table(tnx_nodes, {}, ort_nodes, {}, 1, ["conv_d", "conv_a", "conv_c", "conv_b", "conv_d"])
    rows = [line for line in table if line.startswith("| ") and "conv_" in line]
    assert rows == ["| +1.750 | conv_a |  | 4.000 | 2.250 |  |", "| -0.500 | conv_d |  | 0.400 | 0.900 |  |",
                    "| — | conv_c |  | 0.625 | — |  |", "| — | conv_b |  | — | 0.500 |  |"], rows
    rows0 = [line for line in node_table(tnx_nodes, {}, ort_nodes, {}, 0, ["conv_d"]) if "conv_" in line]
    assert rows0[0] == "| -0.500 | conv_d |  | 0.400 | 0.900 |  |" and len(rows0) == 1, rows0
    graphs = {"m1": {"conv_a", "conv_b"}, "m2": {"conv_c"}}
    assert named_nodes(["conv_c", "conv_a", "conv_c"], graphs) == {"m1": ["conv_a"], "m2": ["conv_c"]}
    try:
        named_nodes(["conv_a", "nope"], graphs)
    except SystemExit as e:
        assert str(e) == "--node: no node named 'nope' in m1, m2", e
    else:
        raise AssertionError("an unknown --node name must stop the run")
    # Conv descriptions come from the initializers and attributes; absent ones take ONNX's defaults.
    w = onnx.helper.make_tensor("w", onnx.TensorProto.FLOAT, [8, 4, 3, 3], [0.0] * 288)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Conv", ["x", "w"], ["y"], name="c1", strides=[2, 2], group=2),
         onnx.helper.make_node("Conv", ["y", "w"], ["z"], name="c2", kernel_shape=[3, 3]),
         onnx.helper.make_node("Relu", ["z"], ["r"], name="relu")],
        "g", [], [], [w])
    assert conv_desc(onnx.helper.make_model(graph)) == {
        "c1": "W[8, 4, 3, 3] k3x3 s2x2 g2", "c2": "W[8, 4, 3, 3] k3x3 s1x1 g1"}
    # QDQ and int8: the weight one DequantizeLinear (or Cast) hop from its initializer, and
    # ConvInteger's weight (input 1).
    wq = onnx.helper.make_tensor("wq", onnx.TensorProto.INT8, [6, 2, 5], [0] * 60)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("DequantizeLinear", ["wq", "s"], ["wd"]),
         onnx.helper.make_node("Conv", ["x", "wd"], ["y"], name="qdq", strides=[3]),
         onnx.helper.make_node("Cast", ["wq"], ["wc"], to=onnx.TensorProto.FLOAT),
         onnx.helper.make_node("Conv", ["x", "wc"], ["z"], name="cast"),
         onnx.helper.make_node("ConvInteger", ["xq", "wq"], ["i"], name="int"),
         onnx.helper.make_node("Conv", ["x", "act"], ["u"], name="dyn", kernel_shape=[5])],
        "g", [], [], [wq])
    assert conv_desc(onnx.helper.make_model(graph)) == {
        "qdq": "W[6, 2, 5] k5 s3 g1", "cast": "W[6, 2, 5] k5 s1 g1", "int": "W[6, 2, 5] k5 s1 g1",
        "dyn": "W? k5 s1 g1"}
    # Totals come only from unprofiled runs on both sides.
    for mode in ("1", "default"):
        assert not ort_plain_options(mode).enable_profiling
        assert ort_plain_options(mode).intra_op_num_threads == (1 if mode == "1" else 0)
    cmd = tnx_total_cmd(Path("tnx"), Path("m"), 2, 3)
    assert "--profile" not in cmd and cmd[cmd.index("--iters") + 1] == "3"
    # --threads is a list of positive counts and `default`; a count n is RAYON_NUM_THREADS=n
    # for turbonnx and intra_op_num_threads=n for ORT, the totals still unprofiled.
    assert parse_threads("both") == ["1", "default"]
    assert parse_threads("2") == ["2"] and parse_threads("1,2,default") == ["1", "2", "default"]
    for bad in ("0", "-2", "two", "", "2,,default", "1,1"):
        try:
            parse_threads(bad)
            raise AssertionError(f"--threads must refuse {bad!r}")
        except argparse.ArgumentTypeError:
            pass
    assert tnx_env("2", None)["RAYON_NUM_THREADS"] == "2"
    assert "RAYON_NUM_THREADS" not in tnx_env("default", None)
    assert ort_plain_options("2").intra_op_num_threads == 2
    assert not ort_plain_options("2").enable_profiling
    # --isa reaches the turbonnx processes only; without it they run native, whatever the
    # caller's environment holds.
    saved = os.environ.get("TURBONNX_ISA")
    os.environ["TURBONNX_ISA"] = "neon"
    try:
        assert tnx_env("2", "dotprod")["TURBONNX_ISA"] == "dotprod"
        assert "TURBONNX_ISA" not in tnx_env("default", None)
        assert "TURBONNX_ISA" not in ort_env()
    finally:
        if saved is None:
            del os.environ["TURBONNX_ISA"]
        else:
            os.environ["TURBONNX_ISA"] = saved
    assert label("2") == "2T" and label("default", short=True) == "def"
    # The int8 rows are pessimistic only when ORT has SMMLA (i8mm detected) and turbonnx not.
    m2 = "detected: i8mm (neon dotprod i8mm; unused: bf16 fp16)\n"
    assert int8_pessimistic(m2 + "effective: dotprod\n")
    assert not int8_pessimistic(m2 + "effective: i8mm\n")
    assert not int8_pessimistic("detected: dotprod (neon dotprod; unused: fp16)\neffective: dotprod\n")
    assert not int8_pessimistic("detected: scalar\neffective: scalar\n")
    # The header names the measured code itself, so a regeneration keeps the line.
    assert measured_code("abc1234", [], None) == "- Measured code: abc1234, clean tree"
    assert measured_code("abc1234", ["a.rs", "b.py"], "rows 1-3 at def5678") == (
        "- Measured code: abc1234 plus uncommitted changes to a.rs, b.py; rows 1-3 at def5678")
    # --rss-variants: plain is the head binary with the arena off; base:<path> any binary.
    v = parse_variants("plain,base:/tmp/b,head")
    assert [x[0] for x in v] == ["plain", "base", "head"]
    assert v[0][1] is None and v[0][2] == {"TURBONNX_ARENA_BYTES": "0"}
    assert v[1][1] == Path("/tmp/b") and v[1][2] == {} and v[2] == ("head", None, {})
    for bad in ("", "head,head", "base:", "turbo", "plain,,head"):
        try:
            parse_variants(bad)
            raise AssertionError(f"--rss-variants must refuse {bad!r}")
        except argparse.ArgumentTypeError:
            pass
    env = variant_env("2", None, {"TURBONNX_ARENA_BYTES": "0"})
    assert env["RAYON_NUM_THREADS"] == "2" and env["TURBONNX_ARENA_BYTES"] == "0"
    saved = os.environ.get("TURBONNX_ARENA_BYTES")
    os.environ["TURBONNX_ARENA_BYTES"] = "5"
    try:
        assert "TURBONNX_ARENA_BYTES" not in variant_env("default", None, {})
    finally:
        if saved is None:
            del os.environ["TURBONNX_ARENA_BYTES"]
        else:
            os.environ["TURBONNX_ARENA_BYTES"] = saved
    print("o2_compare self-check: ok")


def measured_code(commit: str, changed: list[str], note: str | None) -> str:
    """The header's "Measured code" line: the commit, any uncommitted paths, and `--measured-note`."""
    tree = f" plus uncommitted changes to {', '.join(changed)}" if changed else ", clean tree"
    return f"- Measured code: {commit}{tree}" + (f"; {note}" if note else "")

# Recon order and display names.
MODELS = {
    "yunet": "YuNet",
    "auraface": "AuraFace",
    "minifasnet": "MiniFASNet v2",
    "rtmpose": "RTMPose-t",
    "rfdetr_nano": "RF-DETR nano fp32",
    "rfdetr_nano_int8": "RF-DETR nano int8",
    "ppocr_v6_det": "PP-OCRv6 det",
    "ppocr_v5_det": "PP-OCRv5 det",
    "ppocr_v5_rec_deva": "PP-OCRv5 rec deva",
    "stt_int8": "STT int8",
}
BIG = {"rfdetr_nano", "rfdetr_nano_int8", "ppocr_v6_det", "stt_int8"}
# The int8 models: below i8mm their ratio is flagged, ORT still running SMMLA.
INT8 = {"rfdetr_nano_int8", "stt_int8"}
INT8_NOTE = "ORT keeps SMMLA: pessimistic"

ORT_OP_MAP = {
    "FusedConv": "Conv",
    "FusedMatMul": "MatMul",
    "MatMulBias": "MatMul",
    "FusedGemm": "Gemm",
    "MatMulIntegerToFloat": "MatMulInteger",
    "DynamicQuantizeMatMul": "MatMulInteger",
    "ConvIntegerToFloat": "ConvInteger",
    "Gelu": "Erf",
    "BiasGelu": "Erf",
    "FastGelu": "Erf",
    "SkipLayerNormalization": "LayerNormalization",
    "SimplifiedLayerNormalization": "LayerNormalization",
    "SkipSimplifiedLayerNormalization": "LayerNormalization",
    "QuickGelu": "Sigmoid",
}


def ort_bucket(op: str) -> str:
    if op.startswith("Reorder"):
        return "Conv"
    return ORT_OP_MAP.get(op, op)


def read_inputs(set_dir: Path, names: list[str]) -> dict:
    feed = {}
    for i, name in enumerate(names):
        t = onnx.TensorProto()
        t.ParseFromString((set_dir / f"input_{i}.pb").read_bytes())
        feed[name] = numpy_helper.to_array(t)
    return feed


def parse_threads(value: str) -> list[str]:
    """`--threads`: a comma list of positive counts and `default`; `both` is `1,default`."""
    if value == "both":
        return ["1", "default"]
    modes = value.split(",")
    for m in modes:
        if m != "default" and not (m.isdigit() and int(m) > 0):
            raise argparse.ArgumentTypeError(f"--threads: {m!r} is not a positive count or default")
    if len(set(modes)) != len(modes):
        raise argparse.ArgumentTypeError(f"--threads: {value!r} repeats a mode")
    return modes


def int8_pessimistic(isa_stdout: str) -> bool:
    """From `turbonnx isa`'s output: the CPU has i8mm (so ORT runs SMMLA) but turbonnx runs
    below it, so the int8 ratio is pessimistic. A CPU without i8mm masks ORT too."""
    lines = isa_stdout.strip().splitlines()
    if len(lines) < 2:
        return False
    detected = lines[0].removeprefix("detected: ").split(" ")[0]
    effective = lines[-1].removeprefix("effective: ")
    return detected == "i8mm" and effective in ("scalar", "neon", "dotprod")


def label(mode: str, short: bool = False) -> str:
    if mode == "default":
        return "def" if short else "default"
    return f"{mode}T"


def tnx_env(mode: str, isa: str | None) -> dict:
    """A turbonnx process's environment: RAYON_NUM_THREADS for a count, and
    TURBONNX_ISA only when --isa gave one."""
    env = dict(os.environ)
    env.pop("RAYON_NUM_THREADS", None)
    env.pop("TURBONNX_ISA", None)
    if mode != "default":
        env["RAYON_NUM_THREADS"] = mode
    if isa is not None:
        env["TURBONNX_ISA"] = isa
    return env


def ort_env() -> dict:
    """An ORT child's environment: no turbonnx setting reaches it."""
    env = dict(os.environ)
    env.pop("RAYON_NUM_THREADS", None)
    env.pop("TURBONNX_ISA", None)
    return env


def ort_threads(so: ort.SessionOptions, mode: str) -> None:
    if mode != "default":
        so.intra_op_num_threads = int(mode)


# Interleaved rounds per model and thread mode for the totals.
ROUNDS = 7


def tnx_total_cmd(binary: Path, model_dir: Path, warmup: int, iters: int) -> list[str]:
    """An unprofiled `bench` run: the only source of turbonnx's total."""
    return [
        str(binary), "bench", str(model_dir / "model.onnx"),
        "--inputs", str(model_dir / "test_data_set_0"),
        "--json", "--warmup", str(warmup), "--iters", str(iters),
    ]


def ort_plain_options(mode: str) -> ort.SessionOptions:
    """Options of the ORT session the totals come from: profiling off."""
    so = ort.SessionOptions()
    ort_threads(so, mode)
    return so


def time_totals(binary: Path, model_dir: Path, mode: str, big: bool, isa: str | None) -> dict:
    """Median ms of every timed run, each side, from ROUNDS interleaved rounds
    of an unprofiled turbonnx process and as many runs of an unprofiled,
    warmed ORT session."""
    warmup, iters = (1, 1) if big else (2, 3)
    sess = ort.InferenceSession(
        str(model_dir / "model.onnx"), ort_plain_options(mode), providers=["CPUExecutionProvider"]
    )
    feed = read_inputs(model_dir / "test_data_set_0", [i.name for i in sess.get_inputs()])
    for _ in range(warmup):
        sess.run(None, feed)
    tnx, ort_ms = [], []
    cmd = tnx_total_cmd(binary, model_dir, warmup, iters)
    for _ in range(ROUNDS):
        out = subprocess.run(cmd, env=tnx_env(mode, isa), capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed ({out.returncode}): {out.stderr}")
        tnx += json.loads(out.stdout)["samples_ms"]
        for _ in range(iters):
            start = time.perf_counter()
            sess.run(None, feed)
            ort_ms.append((time.perf_counter() - start) * 1000.0)
    del sess
    return {"tnx": statistics.median(tnx), "ort": statistics.median(ort_ms),
            "n": (len(tnx), len(ort_ms))}


def run_turbonnx(binary: Path, model_dir: Path, mode: str, big: bool, isa: str | None) -> dict:
    """The profiled turbonnx run: per-op figures and the peak RSS after all
    runs, never the total."""
    warmup, iters = (1, 7) if big else (2, 7)
    env = tnx_env(mode, isa)
    cmd = [
        str(binary), "bench", str(model_dir / "model.onnx"),
        "--inputs", str(model_dir / "test_data_set_0"),
        "--profile", "--json", "--warmup", str(warmup), "--iters", str(iters),
    ]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed ({out.returncode}): {out.stderr}")
    j = json.loads(out.stdout)
    # turbonnx's own fused ops (FusedConv) go in ORT's buckets too; a bucket
    # holding several op types sums their medians.
    ops, nodes = {}, {}
    for r in j["profile"]:
        op = ort_bucket(r["op_type"])
        ops[op] = ops.get(op, 0.0) + r["median_ms"]
        nodes[op] = nodes.get(op, 0) + r["nodes"]
    # ponytail: nodes sharing a name (or all unnamed ones, "") are summed under it, as ORT's
    # events are; a model with duplicate names gets a merged row.
    node_ms, node_ops = {}, {}
    for n in j["node_profile"]:
        node_ms[n["name"]] = node_ms.get(n["name"], 0.0) + n["median_ms"]
        node_ops.setdefault(n["name"], n["op_type"])
    return {
        "profiled_total": j["median_ms"],
        "ops": ops,
        "nodes": nodes,
        "node_ms": node_ms,
        "node_ops": node_ops,
        "rss_load": j["load_max_rss_bytes"],
        "rss_run": j["max_rss_bytes"],
    }


def one_run_rss(binary: Path, model_dir: Path, isa: str | None) -> tuple[int, int]:
    """Median over 3 fresh processes of (peak RSS after load, after load plus
    one run), default threads, no profiling."""
    env = tnx_env("default", isa)
    loads, runs = [], []
    for _ in range(3):
        cmd = [
            str(binary), "bench", str(model_dir / "model.onnx"),
            "--inputs", str(model_dir / "test_data_set_0"),
            "--json", "--warmup", "0", "--iters", "1",
        ]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed ({out.returncode}): {out.stderr}")
        j = json.loads(out.stdout)
        loads.append(j["load_max_rss_bytes"])
        runs.append(j["max_rss_bytes"])
    return statistics.median(loads), statistics.median(runs)


def parse_variants(value: str) -> list[tuple[str, Path | None, dict]]:
    """`--rss-variants`: (name, binary or None for the built one, extra env) per variant."""
    out = []
    for v in value.split(","):
        if v == "head":
            out.append(("head", None, {}))
        elif v == "plain":
            out.append(("plain", None, {"TURBONNX_ARENA_BYTES": "0"}))
        elif v.startswith("base:") and len(v) > len("base:"):
            out.append(("base", Path(v[len("base:"):]).expanduser(), {}))
        else:
            raise argparse.ArgumentTypeError(
                f"--rss-variants: {v!r} is not head, plain or base:<binary>")
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"--rss-variants: {value!r} repeats a variant")
    return out


def variant_env(mode: str, isa: str | None, extra: dict) -> dict:
    """tnx_env, with any caller's TURBONNX_ARENA_BYTES dropped and the variant's own set."""
    env = tnx_env(mode, isa)
    env.pop("TURBONNX_ARENA_BYTES", None)
    env.update(extra)
    return env


# Fresh processes per RSS-variant cell.
RSS_ROUNDS = 5


def rss_variants(variants: list, binary: Path, model_dir: Path, mode: str, isa: str | None,
                 runs: int) -> dict:
    """Per variant: median (load + 1 run, after `runs` runs) peak RSS bytes over RSS_ROUNDS
    fresh processes, interleaved round by round, and the median ms of the `runs` processes'
    samples."""
    got = {name: {"one": [], "many": [], "ms": []} for name, _, _ in variants}
    for _ in range(RSS_ROUNDS):
        for name, b, extra in variants:
            env = variant_env(mode, isa, extra)
            for iters, key in ((1, "one"), (runs, "many")):
                cmd = tnx_total_cmd(b or binary, model_dir, 0, iters)
                out = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if out.returncode != 0:
                    raise SystemExit(f"{' '.join(cmd)} failed ({out.returncode}): {out.stderr}")
                j = json.loads(out.stdout)
                got[name][key].append(j["max_rss_bytes"])
                if key == "many":
                    got[name]["ms"] += j["samples_ms"]
    return {name: {k: statistics.median(v) for k, v in cells.items()} for name, cells in got.items()}


def rss_variants_report(args, variants, binary: Path, models: list[str], modes: list[str],
                        isa_report: str, out_path: Path) -> int:
    """`--rss-variants`: the memory table only."""
    results = {}
    wait_left = args.max_wait
    for m in models:
        d = FIXTURES / m
        if args.max_load is not None:
            wait_left -= wait_for_load(args.max_load, wait_left)
        r = {"load": os.getloadavg()[0], "uptime": [uptime()], "cells": {}}
        print(f"{m}: {r['uptime'][0]}", file=sys.stderr)
        for mode in modes:
            print(f"{m}: RSS variants {mode} (load {os.getloadavg()[0]:.1f})", file=sys.stderr)
            r["cells"][mode] = rss_variants(variants, binary, d, mode, args.isa, args.runs_rss)
        r["load_end"] = os.getloadavg()[0]
        r["uptime"].append(uptime())
        print(f"{m}: ORT RSS", file=sys.stderr)
        r["ort_net"] = (statistics.median(max_rss_child(d, True) for _ in range(3))
                        - statistics.median(max_rss_child(d, False) for _ in range(3)))
        results[m] = r
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                             capture_output=True, text=True).stdout.splitlines()
    names = [n for n, _, _ in variants]
    desc = {"head": f"the built binary ({binary})", "plain": "the built binary, TURBONNX_ARENA_BYTES=0"}
    for n, b, _ in variants:
        if n == "base":
            desc["base"] = str(b)
    lines = [
        "# turbonnx RSS variants (tools/o2_compare.py --rss-variants)",
        "",
        f"- Date: {datetime.datetime.now().isoformat(timespec='minutes')}",
        measured_code(commit, [line[3:] for line in changed], args.measured_note),
        f"- turbonnx isa ({'TURBONNX_ISA=' + args.isa if args.isa else 'TURBONNX_ISA unset'}): {isa_report}",
        "- Variants: " + "; ".join(f"{n} = {desc[n]}" for n in names),
        f"- Machine: {platform.platform()}, {os.cpu_count()} logical CPUs",
        f"- Each cell: median of {RSS_ROUNDS} fresh processes, variants interleaved per round; "
        f"`1` = peak RSS after load + 1 run (`bench --warmup 0 --iters 1`), `{args.runs_rss}` = after "
        f"{args.runs_rss} runs; ms = median of the {args.runs_rss}-run processes' samples. "
        "ORT net as in the main report (default threads).",
    ]
    floor = [n for n in ("plain", "base") if n in names]
    for mode in modes:
        lines += ["", f"## {label(mode)} (MiB; ms)", ""]
        head = ["model"]
        for n in names:
            head += [f"{n} 1", f"{n} {args.runs_rss}"]
        head += ["ORT net", "head 1 / ORT net"] if "head" in names else ["ORT net"]
        if "head" in names and floor:
            head += [f"head <= min({', '.join(floor)}) + 1"]
        head += [f"{n} ms" for n in names]
        if "head" in names and "base" in names:
            head += ["head / base ms"]
        head += ["load avg (start / end)"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for m, r in results.items():
            c = r["cells"][mode]
            row = [MODELS.get(m, m)]
            for n in names:
                row += [f"{c[n]['one'] / 1048576:.1f}", f"{c[n]['many'] / 1048576:.1f}"]
            row.append(f"{r['ort_net'] / 1048576:.1f}")
            if "head" in names:
                row.append(f"{c['head']['one'] / r['ort_net']:.2f}" if r["ort_net"] > 0 else "-")
                if floor:
                    ok = all(c["head"][k] <= min(c[f][k] for f in floor) + 1048576 for k in ("one", "many"))
                    row.append("yes" if ok else "**no**")
            row += [ms(c[n]["ms"]) for n in names]
            if "head" in names and "base" in names:
                row.append(f"{c['head']['ms'] / c['base']['ms']:.3f}")
            flag = args.max_load is not None and max(r["load"], r["load_end"]) > args.max_load
            row.append(f"{r['load']:.1f} / {r['load_end']:.1f}" + (" (over)" if flag else ""))
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Load per model (`uptime` before and after)", ""]
    for m, r in results.items():
        lines.append(f"- {MODELS.get(m, m)}: {r['uptime'][0]} → {r['uptime'][1]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path}", file=sys.stderr)
    return 0


def wait_for_load(max_load: float, budget: float) -> float:
    """Sleeps until the 1-minute load average is at most `max_load` or
    `budget` seconds have been slept; returns the seconds slept."""
    slept = 0.0
    while os.getloadavg()[0] > max_load and slept < budget:
        time.sleep(15)
        slept += 15
    return slept


def run_ort(model_dir: Path, mode: str, big: bool) -> dict:
    """The profiled ORT session: per-op figures only, never the total."""
    warmup, iters = (2, 7) if big else (3, 10)
    with tempfile.TemporaryDirectory() as tmp:
        so = ort.SessionOptions()
        so.enable_profiling = True
        so.profile_file_prefix = str(Path(tmp) / "ort")
        ort_threads(so, mode)
        sess = ort.InferenceSession(
            str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"]
        )
        feed = read_inputs(
            model_dir / "test_data_set_0", [i.name for i in sess.get_inputs()]
        )
        walls = []
        for k in range(warmup + iters):
            start = time.perf_counter()
            sess.run(None, feed)
            if k >= warmup:
                walls.append((time.perf_counter() - start) * 1000.0)
        events = json.loads(Path(sess.end_profiling()).read_text())
        del sess

    return {
        "profiled_total": statistics.median(walls),
        "ops": run_medians(ops_per_run(events, warmup)),
        "node_ms": run_medians(nodes_per_run(events, warmup)),
    }


def run_medians(per_run: list[dict[str, float]]) -> dict[str, float]:
    """Each key's median over the runs, a run without it counting 0."""
    keys = {k for run in per_run for k in run}
    return {k: statistics.median(run.get(k, 0.0) for run in per_run) for k in keys}


def ops_per_run(events: list[dict], warmup: int) -> list[dict[str, float]]:
    """Per timed run, the ms each op bucket's kernel events spent in it."""
    return kernels_per_run(events, warmup, lambda e: ort_bucket(e["args"]["op_name"]))


def nodes_per_run(events: list[dict], warmup: int) -> list[dict[str, float]]:
    """Per timed run, the ms each node's kernel events spent in it, by node name."""
    return kernels_per_run(events, warmup, lambda e: e["name"].removesuffix("_kernel_time"))


def kernels_per_run(events: list[dict], warmup: int, key) -> list[dict[str, float]]:
    """Per timed `model_run` window (the first `warmup` dropped), the ms the
    `*_kernel_time` events inside it spent, summed by `key(event)`."""
    runs = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("cat") == "Session" and e.get("name") == "model_run"
    )[warmup:]
    per_run = [dict() for _ in runs]
    for e in events:
        if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
            continue
        for r, (lo, hi) in enumerate(runs):
            if lo <= e["ts"] <= hi:
                k = key(e)
                per_run[r][k] = per_run[r].get(k, 0.0) + e["dur"] / 1000.0
                break
    return per_run


def node_join(tnx: dict[str, float], ort_ms: dict[str, float]) -> tuple[dict, dict, dict]:
    """(gap = turbonnx ms - ORT ms per node both sides have, ORT-only nodes' ms,
    turbonnx-only nodes' ms)."""
    gaps = {n: tnx[n] - ort_ms[n] for n in tnx if n in ort_ms}
    return (gaps, {n: v for n, v in ort_ms.items() if n not in tnx},
            {n: v for n, v in tnx.items() if n not in ort_ms})


def node_table(tnx: dict[str, float], tnx_ops: dict[str, str], ort_ms: dict[str, float],
               desc: dict[str, str], top: int, named: list[str] = ()) -> list[str]:
    """`--nodes`: the `top` largest positive gaps, then `--node`'s `named` nodes not already
    listed (any gap, — for a missing side), then each side's unmatched nodes summed."""
    gaps, only_ort, only_tnx = node_join(tnx, ort_ms)
    lines = ["| gap ms | node | op | tnx ms | ORT ms | weight shape, kernel, stride, group |",
             "|---|---|---|---|---|---|"]
    rows = sorted((n for n in gaps if gaps[n] > 0), key=lambda n: -gaps[n])[:top]
    rows += [n for n in dict.fromkeys(named) if n not in rows]

    def ms(side: dict[str, float], n: str) -> str:
        return f"{side[n]:.3f}" if n in side else "—"

    for n in rows:
        gap = f"{gaps[n]:+.3f}" if n in gaps else "—"
        lines.append(f"| {gap} | {n} | {tnx_ops.get(n, '')} | {ms(tnx, n)} | {ms(ort_ms, n)}"
                     f" | {desc.get(n, '')} |")
    lines.append("")
    for side, only in (("ORT nodes (fused or renamed)", only_ort), ("turbonnx nodes", only_tnx)):
        big = sorted(only, key=lambda n: -only[n])[:top]
        largest = "; largest: " + ", ".join(f"{n} {only[n]:.3f}" for n in big) if big else ""
        lines.append(f"- Unmatched {side}: {len(only)}, {sum(only.values()):.3f} ms{largest}")
    return lines


def named_nodes(named: list[str], graph_nodes: dict[str, set[str]]) -> dict[str, list[str]]:
    """`--node`: per model, the named nodes its graph has; SystemExit naming any name that is
    no node of any model in `graph_nodes` (model -> its node names)."""
    missing = [n for n in dict.fromkeys(named) if not any(n in g for g in graph_nodes.values())]
    if missing:
        raise SystemExit(f"--node: no node named {', '.join(map(repr, missing))} in "
                         f"{', '.join(graph_nodes)}")
    return {m: [n for n in dict.fromkeys(named) if n in g] for m, g in graph_nodes.items()}


def conv_desc(model: onnx.ModelProto) -> dict[str, str]:
    """Per Conv/ConvInteger node: weight shape, kernel, stride and group. A weight that a
    DequantizeLinear, Cast or Identity makes from an initializer (QDQ models) takes its shape."""
    inits = {t.name: list(t.dims) for t in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type in ("DequantizeLinear", "Cast", "Identity") and n.input and n.input[0] in inits:
            inits.setdefault(n.output[0], inits[n.input[0]])

    def dims(v):
        return "x".join(map(str, v)) if v else "?"

    out = {}
    for n in model.graph.node:
        if n.op_type not in ("Conv", "ConvInteger"):
            continue
        a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        w = inits.get(n.input[1])
        k = a.get("kernel_shape") or (w[2:] if w else None)
        s = a.get("strides") or ([1] * len(k) if k else None)
        out[n.name] = f"W{w or '?'} k{dims(k)} s{dims(s)} g{a.get('group', 1)}"
    return out


# The ORT RSS children: the baseline does the imports and reads the input;
# the measured one also loads the model and runs it once.
RSS_CHILD = """
import glob, sys, numpy, onnx, onnxruntime as ort
from onnx import numpy_helper
model, set_dir, with_session = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
arrays = []
for i in range(len(glob.glob(f"{set_dir}/input_*.pb"))):
    t = onnx.TensorProto()
    t.ParseFromString(open(f"{set_dir}/input_{i}.pb", "rb").read())
    arrays.append(numpy_helper.to_array(t))
if with_session:
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    sess.run(None, {i.name: a for i, a in zip(sess.get_inputs(), arrays)})
"""


def max_rss_child(model_dir: Path, with_session: bool) -> int:
    cmd = [
        "/usr/bin/time", "-l", sys.executable, "-I", "-c", RSS_CHILD,
        str(model_dir / "model.onnx"), str(model_dir / "test_data_set_0"),
        "1" if with_session else "0",
    ]
    out = subprocess.run(cmd, env=ort_env(), capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"ORT RSS child failed: {out.stderr}")
    m = re.search(r"(\d+)\s+maximum resident set size", out.stderr)
    if not m:
        raise SystemExit(f"no max RSS in /usr/bin/time output: {out.stderr}")
    return int(m.group(1))


def uptime() -> str:
    """The `load averages: ...` part of `uptime`."""
    out = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    return out[out.find("load"):] if "load" in out else out


def mib(b: float) -> str:
    return f"{b / 1048576:.0f}"


def ms(v: float) -> str:
    return f"{v:.1f}"


def op_table(r: dict, modes: list[str]) -> list[str]:
    head = ["op", "nodes"]
    for m in modes:
        lb = label(m, short=True)
        head += [f"tnx {lb} ms", "%", f"ORT {lb} ms", f"gap {lb}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    first = modes[0]
    ops = set()
    for m in modes:
        ops |= set(r["tnx"][m]["ops"]) | set(r["ort"][m]["ops"])
    nodes = r["tnx"][first]["nodes"]
    ops = sorted(ops, key=lambda o: -r["tnx"][first]["ops"].get(o, 0.0))
    shown, other = [], []
    for op in ops:
        vals = [r[s][m]["ops"].get(op, 0.0) for s in ("tnx", "ort") for m in modes]
        (shown if max(vals) >= 0.5 else other).append(op)
    for op in shown:
        row = [op, str(nodes.get(op, 0))]
        for m in modes:
            t, o = r["tnx"][m]["ops"].get(op, 0.0), r["ort"][m]["ops"].get(op, 0.0)
            prof = r["tnx"][m]["profiled_total"]
            pct = 100.0 * t / prof if prof else 0.0
            row += [ms(t), f"{pct:.1f}", ms(o), ms(t - o)]
        lines.append("| " + " | ".join(row) + " |")
    if other:
        row = [f"(other {len(other)} op types)", str(sum(nodes.get(o, 0) for o in other))]
        for m in modes:
            t = sum(r["tnx"][m]["ops"].get(o, 0.0) for o in other)
            o = sum(r["ort"][m]["ops"].get(o, 0.0) for o in other)
            row += [ms(t), "", ms(o), ""]
        lines.append("| " + " | ".join(row) + " |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", type=parse_threads, default="both",
                    help="comma list of thread counts and `default`; `both` is 1,default")
    ap.add_argument("--isa", default=None,
                    help="TURBONNX_ISA for the turbonnx processes (ORT can't be masked)")
    ap.add_argument("--gate", type=float, default=None)
    ap.add_argument("--out", default="docs/bench/o2-compare.md")
    ap.add_argument("--max-load", type=float, default=None,
                    help="wait before each model until the 1-minute load average is at most this")
    ap.add_argument("--measured-note", default=None,
                    help="appended to the header's Measured code line (e.g. rows measured at another commit)")
    ap.add_argument("--max-wait", type=float, default=1800.0,
                    help="seconds of --max-load waiting allowed over the whole run")
    ap.add_argument("--rss-variants", type=parse_variants, default=None,
                    help="memory comparison only: comma list of head, plain, base:<binary>")
    ap.add_argument("--runs-rss", type=int, default=10,
                    help="with --rss-variants: runs in the after-many-runs process")
    ap.add_argument("--nodes", type=int, default=0,
                    help="per-node table of the N largest gaps per model and thread mode (0: off)")
    ap.add_argument("--node", action="append", default=[], metavar="NAME",
                    help="repeatable: always list this node in its model's per-node table, "
                         "whatever its gap")
    ap.add_argument("--self-check", action="store_true", help="test this script's binary, op-bucket, run-window and per-node logic, then exit")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return 0
    if sys.platform != "darwin":
        # Checked before any timing: the RSS columns need macOS `/usr/bin/time -l`.
        raise SystemExit("o2_compare measures ORT's RSS with macOS /usr/bin/time -l; run it on macOS")

    models = [m for m in args.models.split(",") if m]
    for m in models:
        if not (FIXTURES / m / "model.onnx").is_file():
            raise SystemExit(f"no fixture model {FIXTURES / m / 'model.onnx'}")
    if args.nodes < 0:
        raise SystemExit("--nodes must be at least 0")
    named = named_nodes(args.node, {
        m: {n.name for n in onnx.load(str(FIXTURES / m / "model.onnx"),
                                      load_external_data=False).graph.node}
        for m in models}) if args.node else {}
    modes = args.threads
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO / out_path

    binary = build_turbonnx()
    # `turbonnx isa` as every bench process will see it; a bad --isa stops here.
    isa_out = subprocess.run([str(binary), "isa"], env=tnx_env("default", args.isa),
                             capture_output=True, text=True)
    if isa_out.returncode != 0:
        raise SystemExit(f"turbonnx isa failed: {isa_out.stderr}")
    isa_report = "; ".join(isa_out.stdout.strip().splitlines())
    effective = isa_out.stdout.strip().splitlines()[-1].removeprefix("effective: ")
    masked_smmla = int8_pessimistic(isa_out.stdout)
    if args.rss_variants is not None:
        if args.runs_rss < 1:
            raise SystemExit("--runs-rss must be at least 1")
        for n, b, _ in args.rss_variants:
            if b is not None and not b.is_file():
                raise SystemExit(f"--rss-variants: no binary {b}")
        return rss_variants_report(args, args.rss_variants, binary, models, modes, isa_report, out_path)

    results = {}
    wait_left = args.max_wait
    for m in models:
        d, big = FIXTURES / m, m in BIG
        if args.max_load is not None:
            wait_left -= wait_for_load(args.max_load, wait_left)
        r = {"tnx": {}, "ort": {}, "total": {}, "load": os.getloadavg()[0],
             "uptime": [uptime()]}
        print(f"{m}: {r['uptime'][0]}", file=sys.stderr)
        for mode in modes:
            print(f"{m}: totals {mode}, interleaved (load {os.getloadavg()[0]:.1f})", file=sys.stderr)
            r["total"][mode] = time_totals(binary, d, mode, big, args.isa)
            print(f"{m}: turbonnx {mode} profiled (load {os.getloadavg()[0]:.1f})", file=sys.stderr)
            r["tnx"][mode] = run_turbonnx(binary, d, mode, big, args.isa)
            print(f"{m}: ORT {mode} profiled (load {os.getloadavg()[0]:.1f})", file=sys.stderr)
            r["ort"][mode] = run_ort(d, mode, big)
        r["load_end"] = os.getloadavg()[0]
        r["uptime"].append(uptime())
        print(f"{m}: turbonnx one-run RSS", file=sys.stderr)
        r["rss1_load"], r["rss1_run"] = one_run_rss(binary, d, args.isa)
        print(f"{m}: ORT RSS", file=sys.stderr)
        # Median of 3 cold children each side, as for turbonnx: for small
        # models the net is a small difference of two large numbers.
        r["ort_rss"] = statistics.median(max_rss_child(d, True) for _ in range(3))
        r["py_rss"] = statistics.median(max_rss_child(d, False) for _ in range(3))
        r["model_bytes"] = (d / "model.onnx").stat().st_size
        results[m] = r

    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    changed = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain"],
        capture_output=True, text=True,
    ).stdout.splitlines()
    mode_desc = {
        m: "both runtimes' default threads" if m == "default"
        else f"RAYON_NUM_THREADS={m} / intra_op_num_threads={m}"
        for m in modes
    }
    isa_set = f"TURBONNX_ISA={args.isa}" if args.isa is not None else "TURBONNX_ISA unset"
    lines = [
        "# turbonnx vs ORT (tools/o2_compare.py)",
        "",
        f"- Date: {datetime.datetime.now().isoformat(timespec='minutes')}",
        "- turbonnx: release build",
        measured_code(commit, [line[3:] for line in changed], args.measured_note),
        f"- turbonnx isa ({isa_set}, turbonnx processes only): {isa_report}",
        f"- ORT: {ort.__version__}, CPUExecutionProvider",
        "- Modes: " + "; ".join(f"{label(m)} = {mode_desc[m]}" for m in modes),
        f"- Machine: {platform.platform()}, {os.cpu_count()} logical CPUs",
        "- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring",
    ]
    if masked_smmla:
        lines.append(f"- Int8 rows ({INT8_NOTE}): ORT can't be masked, so it runs SMMLA while turbonnx "
                     f"runs at {effective}")
    lines += [
        "",
        "## Summary (median ms; x = turbonnx / ORT)",
        "",
        f"Both totals unprofiled, interleaved in {ROUNDS} rounds per model and thread mode.",
        "",
    ]
    head = ["model"]
    for mode in modes:
        head += [f"tnx {label(mode)}", f"ORT {label(mode)}", "x"]
    head += ["load avg (start / end)"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    gate_fail = []
    for m, r in results.items():
        row = [MODELS.get(m, m) + (f" ({INT8_NOTE})" if masked_smmla and m in INT8 else "")]
        for mode in modes:
            t, o = r["total"][mode]["tnx"], r["total"][mode]["ort"]
            ratio = t / o if o else float("inf")
            if args.gate is not None and ratio > args.gate:
                gate_fail.append(f"{m} {label(mode)} x{ratio:.2f}")
            row += [ms(t), ms(o), f"{ratio:.2f}"]
        flag = args.max_load is not None and max(r["load"], r["load_end"]) > args.max_load
        row.append(f"{r['load']:.1f} / {r['load_end']:.1f}" + (" (over)" if flag else ""))
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)",
        "",
    ]
    head = ["model"]
    for mode in modes:
        head += [f"x {label(mode)}", f"gap {label(mode)} ms", f"<= 1.10 {label(mode)}", f"<= 1.0 {label(mode)}"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m, r in results.items():
        row = [MODELS.get(m, m) + (f" ({INT8_NOTE})" if masked_smmla and m in INT8 else "")]
        for mode in modes:
            t, o = r["total"][mode]["tnx"], r["total"][mode]["ort"]
            ratio = t / o if o else float("inf")
            row += [f"{ratio:.2f}", ms(t - o), "yes" if ratio <= 1.10 else "**no**",
                    "yes" if ratio <= 1.0 else "no"]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## Peak RSS (MiB)",
        "",
        "| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rss_mode = "default" if "default" in modes else modes[0]
    for m, r in results.items():
        t = r["tnx"][rss_mode]
        net = r["ort_rss"] - r["py_rss"]
        x = r["rss1_run"] / net if net > 0 else float("inf")
        load_bar = 1.3 * r["model_bytes"] + 30 * 1048576
        lines.append(
            f"| {MODELS.get(m, m)} | {r['model_bytes'] / 1048576:.1f} | {mib(r['rss1_load'])}"
            f" | {mib(r['rss1_run'])} | {mib(t['rss_run'])} | {mib(r['ort_rss'])} | {mib(r['py_rss'])}"
            f" | {mib(net)} | {x:.2f} | {'yes' if x <= 1.2 else '**no**'} | {'yes' if x <= 1.0 else 'no'}"
            f" | {mib(load_bar)} | {'yes' if r['rss1_load'] <= load_bar else '**no**'} |"
        )
    lines.append("")
    lines.append(
        "turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` "
        f"processes at default threads. After all runs: the {label(rss_mode)}-thread profiled "
        "bench process (warm-ups plus timed runs). The model file stands in for the weight bytes."
    )

    lines += ["", "## Load per model (`uptime` before and after)", ""]
    for m, r in results.items():
        n = ", ".join(f"{label(mode)} {r['total'][mode]['n'][0]}/{r['total'][mode]['n'][1]}"
                      for mode in modes)
        lines.append(f"- {MODELS.get(m, m)}: {r['uptime'][0]} → {r['uptime'][1]} (timed runs tnx/ORT: {n})")

    lines += ["", "Per-op tables: from the profiled runs (both sides), not the totals above.", ""]
    for m, r in results.items():
        lines += ["", f"### Per op type: {MODELS.get(m, m)}", ""]
        lines += op_table(r, modes)
        if args.nodes or args.node:
            desc = conv_desc(onnx.load(str(FIXTURES / m / "model.onnx")))
            for mode in modes:
                lines += ["", f"#### Per node: {MODELS.get(m, m)}, {label(mode)}", ""]
                lines += node_table(r["tnx"][mode]["node_ms"], r["tnx"][mode]["node_ops"],
                                    r["ort"][mode]["node_ms"], desc, args.nodes, named.get(m, []))

    if args.gate is not None:
        lines += ["", f"Gate x <= {args.gate}: " + ("FAIL: " + ", ".join(gate_fail) if gate_fail else "pass")]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path}", file=sys.stderr)
    if gate_fail:
        print("gate exceeded: " + ", ".join(gate_fail), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
