#!/usr/bin/env python
"""Write ONNX Runtime's Softmax and LogSoftmax outputs on seeded rows, for
`softmax_matches_ort_1_32_bits` (crates/turbonnx-cpu/tests/kernels.rs).

Run on aarch64 with onnxruntime 1.32.0 (CPUExecutionProvider): MLAS's NEON
softmax is what the test matches bit for bit.

    python -I tools/softmax_oracle.py --out crates/turbonnx-cpu/tests/data/softmax_ort132_aarch64.bin

Rows of each length in LENGTHS (32 of each, but 8 of 4096, which keeps the
file under 1 MiB), opset 13, axis -1. Row r of a length takes
pattern r % 8: normal, wide uniform, large negatives (to -1e30), ties at the
maximum, -inf entries, a whole row of -inf, mixed +-1e4, and values near
zero with both zeros. ORT gives NaN for a row of -inf.

Layout, little-endian: b"TNXSMX01", u32 case count, then per case u32
row_len, u32 rows, and rows * row_len f32s each of the input, the Softmax
output and the LogSoftmax output.
"""

import argparse
import platform
import struct

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

LENGTHS = [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 64, 100, 1000, 4096]
ROWS = 32
# Rows of 4096 are 8, not 32: the file stays under 1 MiB.
ROWS_4096 = 8
SEED = 20261210


def row(rng, n, pattern):
    if pattern == 0:
        return rng.standard_normal(n) * 3.0
    if pattern == 1:
        return rng.uniform(-40.0, 40.0, n)
    if pattern == 2:
        x = rng.uniform(-1e4, -1e3, n)
        x[rng.random(n) < 0.3] = -1e30
        x[rng.integers(n)] = rng.uniform(-5.0, 5.0)
        return x
    if pattern == 3:
        return rng.integers(-3, 4, n).astype(np.float64) * 1.5
    if pattern == 4:
        x = rng.standard_normal(n) * 4.0
        x[rng.random(n) < 0.4] = -np.inf
        return x
    if pattern == 5:
        return np.full(n, -np.inf)
    if pattern == 6:
        return rng.uniform(-1e4, 1e4, n)
    x = rng.uniform(-1e-3, 1e-3, n)
    x[rng.random(n) < 0.2] = 0.0
    x[rng.random(n) < 0.2] = -0.0
    return x


def session(op):
    graph = helper.make_graph(
        [helper.make_node(op, ["x"], ["y"], axis=-1)],
        op,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", "d"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", "d"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True,
                    help="the .bin to write: 32 rows per length, 8 of 4096 (under 1 MiB)")
    args = ap.parse_args()
    assert ort.__version__ == "1.32.0", ort.__version__
    assert platform.machine() in ("arm64", "aarch64"), platform.machine()

    rng = np.random.default_rng(SEED)
    soft, log = session("Softmax"), session("LogSoftmax")
    out = bytearray(b"TNXSMX01")
    out += struct.pack("<I", len(LENGTHS))
    for n in LENGTHS:
        rows = ROWS_4096 if n == 4096 else ROWS
        x = np.stack([row(rng, n, r % 8) for r in range(rows)]).astype("<f4")
        out += struct.pack("<II", n, rows)
        for y in (x, soft.run(None, {"x": x})[0], log.run(None, {"x": x})[0]):
            assert y.shape == x.shape
            out += np.ascontiguousarray(y, dtype="<f4").tobytes()
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"{args.out}: {len(out)} bytes, {len(LENGTHS)} cases")


if __name__ == "__main__":
    main()
