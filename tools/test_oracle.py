"""Smoke test for tools/oracle.py: one tiny generated model, a seeded and a
seedless set, a `$TURBONNX_MODELS` path, written into a scratch dir.

Run: tools/.venv/bin/python -I tools/test_oracle.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto, helper

ORACLE = Path(__file__).resolve().parent / "oracle.py"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        graph = helper.make_graph(
            [helper.make_node("Add", ["x", "y"], ["z"])],
            "tiny",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3]),
             helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
            [helper.make_tensor_value_info("z", TensorProto.FLOAT, ["n", 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
        model.ir_version = 10
        onnx.save(model, tmp / "tiny.onnx")
        (tmp / "manifest.toml").write_text(
            '[[model]]\n'
            'name = "tiny"\n'
            'path = "$TURBONNX_MODELS/tiny.onnx"\n'
            'rtol = 1e-3\n'
            'atol = 1e-4\n'
            'inputs.x = { low = 0.0, high = 1.0 }\n'
            'inputs.y = { value = 2.0 }\n'
            'sets = [ { seed = 1, dims = { n = 2 } }, { dims = { n = 1 } } ]\n'
        )
        out = tmp / "out"
        env = {**os.environ, "TURBONNX_MODELS": str(tmp)}
        run = subprocess.run(
            [sys.executable, "-I", str(ORACLE), "--manifest", str(tmp / "manifest.toml"),
             "--out", str(out)],
            env=env, capture_output=True, text=True,
        )
        assert run.returncode == 0, run.stderr
        for k in (0, 1):
            for f in ("input_0.pb", "input_1.pb", "output_0.pb"):
                assert (out / "tiny" / f"test_data_set_{k}" / f).is_file(), (k, f)
        meta = json.loads((out / "tiny" / "meta.json").read_text())
        assert meta["parity"] == "elementwise" and meta["rtol"] == 1e-3, meta
    print("oracle smoke test: ok")


if __name__ == "__main__":
    main()
