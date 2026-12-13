#!/usr/bin/env python
"""List the STT fixture frames whose argmax ONNX Runtime itself changes with its thread count,
for `STT_ORT_THREAD_UNSTABLE_FRAMES` (crates/turbonnx-onnx/tests/real_models.rs).

Run on aarch64 with onnxruntime 1.32.0 (CPUExecutionProvider), the oracle the fixture came from:

    tools/.venv/bin/python -I tools/stt_ort_stability.py

Each test_data_set_<k> of $TURBONNX_FIXTURES/stt_int8 (default ~/.turbonnx/fixtures) runs at
intra_op_num_threads 1, 2, 4 and 0 (ORT's default). A frame is unstable when its argmax over the
logits differs between any two of those runs. Prints, per data set in order, the frames as a Rust
slice. Reads the fixtures only.
"""

import argparse
import os
import platform
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

THREADS = [1, 2, 4, 0]


def read_pb(path: Path) -> np.ndarray:
    t = onnx.TensorProto()
    t.ParseFromString(path.read_bytes())
    return numpy_helper.to_array(t)


def unstable_frames(model: Path, set_dir: Path) -> list[int]:
    """Frames of row 0 whose argmax differs between any two thread counts."""
    argmaxes = []
    for n in THREADS:
        so = ort.SessionOptions()
        so.intra_op_num_threads = n
        sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        feed = {i.name: read_pb(set_dir / f"input_{k}.pb") for k, i in enumerate(sess.get_inputs())}
        logits = sess.run(None, feed)[0]
        assert logits.ndim == 3 and logits.shape[0] == 1, logits.shape
        argmaxes.append(logits[0].argmax(-1))
    a = np.stack(argmaxes)
    return np.nonzero((a != a[0]).any(0))[0].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fixtures", default=os.environ.get("TURBONNX_FIXTURES", "~/.turbonnx/fixtures"))
    args = ap.parse_args()
    assert ort.__version__ == "1.32.0", ort.__version__
    assert platform.machine() in ("arm64", "aarch64"), platform.machine()

    d = Path(args.fixtures).expanduser() / "stt_int8"
    sets = sorted(d.glob("test_data_set_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
    assert sets, f"no data sets under {d}"
    print(f"// ORT {ort.__version__}, intra_op_num_threads {THREADS} (0 = default)")
    print("const STT_ORT_THREAD_UNSTABLE_FRAMES: &[&[usize]] = &[")
    for s in sets:
        print(f"    &{unstable_frames(d / 'model.onnx', s)}, // {s.name}")
    print("];")


if __name__ == "__main__":
    main()
