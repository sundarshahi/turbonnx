#!/usr/bin/env python
"""List the inverse Transpose pairs a Transpose-cancel pass could remove, with their turbonnx ms.

Usage:

    tools/.venv/bin/python -I tools/transpose_census.py --model <model.onnx> --profile <bench.json>
    tools/.venv/bin/python -I tools/transpose_census.py --self-check

`--profile` is the JSON of `turbonnx bench <model> --inputs <set> --profile --json`; its
`node_profile` gives each node's median kernel ms, matched to the model's nodes by name.

A pair is a Transpose T1 (its input not a constant) and the Transposes T2 that undo it, with
only pushable ops between them:

- Cast and unary element-wise ops;
- the broadcast binary ops Add, Sub, Mul, Div and Pow, whose other operand is a constant or
  another value between T1 and T2;
- ReduceMean with keepdims 1 and constant axes.

Every value between them is read by those ops or by a T2 alone, and none is a graph output.
Pushing T1 through them renames the reduce axes and transposes the constant operands; the
arithmetic is unchanged and both Transposes go. This is the core of onnxruntime's
TransposeOptimizer. The removable ms is the T1 and T2 times summed.
"""

from __future__ import annotations

import argparse
import json
import sys

import onnx
from onnx import helper, numpy_helper

UNARY = {
    "Abs", "Ceil", "Erf", "Exp", "Floor", "Identity", "Log", "Neg", "Not", "Reciprocal",
    "Relu", "Round", "Sigmoid", "Sign", "Sqrt", "Tanh",
}
BINARY = {"Add", "Sub", "Mul", "Div", "Pow"}


def attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def find_pairs(model):
    """Yields (t1, [t2...], [nodes between]) for every cancelable pair."""
    g = model.graph
    consts = {t.name for t in g.initializer} - {i.name for i in g.input}
    consts |= {o for n in g.node if n.op_type == "Constant" for o in n.output}
    const_val = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and attr(n, "value") is not None:
            const_val[n.output[0]] = numpy_helper.to_array(attr(n, "value"))
    outputs = {o.name for o in g.output}
    readers = {}
    for n in g.node:
        for i in n.input:
            readers.setdefault(i, []).append(n)

    def reduce_ok(n):
        if attr(n, "keepdims", 1) != 1:
            return False
        if len(n.input) > 1:
            return n.input[1] in const_val and const_val[n.input[1]].size > 0
        return bool(attr(n, "axes", []))

    claimed = set()
    for t1 in g.node:
        if t1.op_type != "Transpose" or t1.input[0] in consts:
            continue
        p = list(attr(t1, "perm", []))
        if not p:
            continue
        inv = [p.index(i) for i in range(len(p))]
        region, closing, values, todo, ok = [], [], {t1.output[0]}, [t1.output[0]], True
        while todo and ok:
            v = todo.pop()
            if v in outputs:
                ok = False
                break
            for r in readers.get(v, []):
                if any(r is n for n in region + closing):
                    continue
                if r.op_type == "Transpose" and list(attr(r, "perm", [])) == inv:
                    closing.append(r)
                elif r.op_type in UNARY | BINARY | {"Cast"} or (
                    r.op_type == "ReduceMean" and reduce_ok(r)
                ):
                    region.append(r)
                    values.add(r.output[0])
                    todo.append(r.output[0])
                else:
                    ok = False
                    break
        # Every data input of the ops between is a value between, or a constant.
        for n in region:
            data = n.input[:2] if n.op_type in BINARY else n.input[:1]
            if any(i not in values and i not in consts for i in data):
                ok = False
        # A Transpose already in a pair (an earlier pair's T2) starts or closes no other.
        if ok and closing and not any(id(t) in claimed for t in [t1, *closing]):
            claimed.update(id(t) for t in [t1, *closing])
            yield t1, closing, region


def node_ms(rows):
    """Each node name's median ms, from `node_profile` rows. An empty or repeated name can't be
    matched to one node, so it is left out (the census then counts it as missing)."""
    seen = {}
    for row in rows:
        seen.setdefault(row["name"], []).append(row["median_ms"])
    return {k: v[0] for k, v in seen.items() if k and len(v) == 1}


def self_check() -> None:
    """A cancelable pair is found (also with Constant-node axes); a non-inverse perm, a second
    reader, a graph output, a non-constant outside operand and a Transpose already in a pair are
    not; empty and repeated profile names are left out."""
    import numpy as np

    def model(perm2, extra_reader=False, mid_output=False, outside=False, chain=False,
              axes_node=False):
        mean = (
            [helper.make_node("Constant", [], ["ax"], value=numpy_helper.from_array(
                np.array([-1], np.int64))),
             helper.make_node("ReduceMean", ["c", "ax"], ["m"])]
            if axes_node else [helper.make_node("ReduceMean", ["c"], ["m"], axes=[-1])]
        )
        nodes = [
            helper.make_node("Transpose", ["x"], ["t"], name="t1", perm=[0, 2, 1]),
            helper.make_node("Cast", ["t"], ["c"], to=1),
            *mean,
            helper.make_node("Sub", ["c", "m"], ["s"]),
            helper.make_node("Mul", ["s", "x2" if outside else "g"], ["u"]),
            helper.make_node("Transpose", ["u"], ["y"], name="t2", perm=perm2),
        ]
        outs = ["y"]
        if chain:
            # t3 undoes t2 as t2 undoes t1; t2 is already in t1's pair.
            nodes.append(helper.make_node("Transpose", ["y"], ["y3"], name="t3", perm=[0, 2, 1]))
            outs = ["y3"]
        if extra_reader:
            nodes.append(helper.make_node("Relu", ["s"], ["r"]))
            nodes.append(helper.make_node("Reshape", ["r", "shape"], ["z"]))
            outs.append("z")
        if mid_output:
            outs.append("s")
        g = helper.make_graph(
            nodes, "g",
            [helper.make_tensor_value_info(i, onnx.TensorProto.FLOAT, None) for i in ["x", "x2"]],
            [helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None) for o in outs],
            [numpy_helper.from_array(np.ones(4, np.float32), "g"),
             numpy_helper.from_array(np.array([-1], np.int64), "shape")],
        )
        return helper.make_model(g)

    def names(m):
        return [(t1.name, [t.name for t in t2s]) for t1, t2s, _ in find_pairs(m)]

    assert names(model([0, 2, 1])) == [("t1", ["t2"])], names(model([0, 2, 1]))
    assert names(model([1, 0, 2])) == []
    assert names(model([0, 2, 1], extra_reader=True)) == []
    assert names(model([0, 2, 1], mid_output=True)) == []
    assert names(model([0, 2, 1], outside=True)) == []
    assert names(model([0, 2, 1], chain=True)) == [("t1", ["t2"])], names(model([0, 2, 1], chain=True))
    assert names(model([0, 2, 1], axes_node=True)) == [("t1", ["t2"])]
    rows = [{"name": n, "median_ms": 1.0} for n in ["a", "", "", "b", "b"]]
    assert node_ms(rows) == {"a": 1.0}, node_ms(rows)
    print("self-check ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model")
    ap.add_argument("--profile", help="`turbonnx bench --profile --json` output")
    ap.add_argument("--self-check", action="store_true", help="test the pair finder, then exit")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return 0
    if not (args.model and args.profile):
        ap.error("--model and --profile are required")

    model = onnx.load(args.model, load_external_data=False)
    with open(args.profile) as f:
        bench = json.load(f)
    if "node_profile" not in bench:
        sys.exit("the bench JSON has no node_profile: run `turbonnx bench --profile --json`")
    ms = node_ms(bench["node_profile"])
    all_transposes = sum(r["median_ms"] for r in bench["node_profile"] if r["op_type"] == "Transpose")

    total, missing, pairs = 0.0, 0, 0
    print(f"{'T1':<60} {'T2s':>3} {'ms':>8}  between")
    for t1, closing, region in find_pairs(model):
        pair_ms = 0.0
        for t in [t1, *closing]:
            if t.name in ms:
                pair_ms += ms[t.name]
            else:
                missing += 1
        between = ",".join(n.op_type for n in region)
        print(f"{t1.name or '(unnamed)':<60} {len(closing):>3} {pair_ms:>8.3f}  {between}")
        total += pair_ms
        pairs += 1
    print(f"pairs: {pairs}  removable Transpose ms: {total:.3f}  all Transpose ms: {all_transposes:.3f}")
    print(f"bench median ms: {bench['median_ms']:.3f}")
    if missing:
        print(f"warning: {missing} Transpose(s) not in the profile (unnamed, repeated name, renamed or folded); counted as 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
