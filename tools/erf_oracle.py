#!/usr/bin/env python
"""Write ONNX Runtime's Erf outputs on seeded values, for
`erf_fused_matches_ort_1_32_bits` (crates/turbonnx-cpu/tests/kernels.rs).

Run on aarch64 with onnxruntime 1.32.0 (CPUExecutionProvider): MLAS's NEON
Erf (`MlasErfKernel`'s vector body) is what the test matches bit for bit.

    python -I tools/erf_oracle.py --out crates/turbonnx-cpu/tests/data/erf_ort132_aarch64.bin

SEEDED values come from a xorshift64 generator (`unit`, the kernels tests'
`unit_rng`), so the file holds their outputs but not their inputs. Value i
takes pattern i % 4: uniform in [-5, 5], uniform in [-1, 1], within 5e-4
of the split 0.921875 with either sign, and uniform in [-1e4, 1e4]. Every
step is f32 arithmetic, the same in numpy and Rust. The specials follow
(stored with their inputs): +-0, +-inf, NaNs of both signs, +-3.925 and
+-0.921875 with their neighbours, the subnormal edges and +-f32::MAX.
The total is a multiple of 4, so ORT runs every value through MLAS's
vector body and none through its scalar tail.

The tail runs then cover MLAS's scalar tail: each is its own ORT run over
a stretch of those values whose length is 4k + 1, 4k + 2 or 4k + 3 (k is
0 or 1), so its last one to three values take the tail. Every special is
the last value of three runs (tails of 1, 2 and 3); the rest start at
seeded values spread over the whole range.

Layout, little-endian: b"TNXERF02", u64 seed, u32 seeded count, u32
special count, the specials' inputs (f32), then the outputs (f32) of the
seeded values and then of the specials. Then u32 tail-run count, each
run's (u32 start, u32 length) into those values, and the runs' outputs
(f32) one run after another.
"""

import argparse
import platform
import struct

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

SEED = 0x5EED_E4F0_2026_1213
SEEDED = 200_000
MASK = (1 << 64) - 1


def seeded():
    s = SEED
    u = np.empty(SEEDED, dtype=np.float32)
    for i in range(SEEDED):
        s ^= (s << 13) & MASK
        s ^= s >> 7
        s ^= (s << 17) & MASK
        u[i] = np.float32(s >> 40) / np.float32(1 << 24)
    f = np.float32
    two_u_minus_1 = u * f(2.0) - f(1.0)
    x = np.empty(SEEDED, dtype=np.float32)
    k = np.arange(SEEDED) % 4
    x[k == 0] = (two_u_minus_1 * f(5.0))[k == 0]
    x[k == 1] = two_u_minus_1[k == 1]
    near = f(0.921875) + (u - f(0.5)) * f(1e-3)
    x[k == 2] = np.where(np.arange(SEEDED) % 8 == 2, near, -near)[k == 2]
    x[k == 3] = (two_u_minus_1 * f(1e4))[k == 3]
    assert x.dtype == np.float32
    return x


def specials():
    bits = [
        0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000,
        0x7FC0_0000, 0xFFC0_0000, 0x7FC0_1234, 0xFF80_0001,
        0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF,
        0x0080_0000, 0x8080_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
    ]
    for v in (3.925, 0.921875):
        for sign in (1.0, -1.0):
            b = int(np.float32(sign * v).view(np.uint32))
            bits += [b - 1, b, b + 1]
    while len(bits) % 4:
        bits.append(0x3F80_0000)  # 1.0
    return np.array(bits, dtype=np.uint32).view(np.float32)


TAIL_RUNS = 6_000
TAIL_LENGTHS = (1, 2, 3, 5, 6, 7)


def tail_runs(n_seeded, n_special):
    runs = []
    for i in range(n_seeded, n_seeded + n_special):
        for t in (1, 2, 3):
            length = 4 + t
            runs.append((i + 1 - length, length))
    for j in range(TAIL_RUNS):
        runs.append(((j * 33) % (n_seeded - 8), TAIL_LENGTHS[j % len(TAIL_LENGTHS)]))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True,
                    help="the .bin to write: 200,000 seeded outputs, the specials and the tail runs (under 1 MiB)")
    args = ap.parse_args()
    assert ort.__version__ == "1.32.0", ort.__version__
    assert platform.machine() in ("arm64", "aarch64"), platform.machine()

    graph = helper.make_graph(
        [helper.make_node("Erf", ["x"], ["y"])],
        "erf",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])

    x, sp = seeded(), specials()
    xs = np.concatenate([x, sp]).astype("<f4")
    assert len(xs) % 4 == 0
    y = sess.run(None, {"x": xs})[0]
    assert y.shape == xs.shape and y.dtype == np.float32
    out = bytearray(b"TNXERF02")
    out += struct.pack("<QII", SEED, len(x), len(sp))
    out += np.ascontiguousarray(sp, dtype="<f4").tobytes()
    out += np.ascontiguousarray(y, dtype="<f4").tobytes()
    runs = tail_runs(len(x), len(sp))
    out += struct.pack("<I", len(runs))
    for start, length in runs:
        assert length % 4 and start + length <= len(xs)
        out += struct.pack("<II", start, length)
    for start, length in runs:
        yt = sess.run(None, {"x": np.ascontiguousarray(xs[start:start + length])})[0]
        out += np.ascontiguousarray(yt, dtype="<f4").tobytes()
    assert len(out) < 1 << 20, len(out)
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"{args.out}: {len(out)} bytes, {len(x)} seeded + {len(sp)} specials, {len(runs)} tail runs")


if __name__ == "__main__":
    main()
