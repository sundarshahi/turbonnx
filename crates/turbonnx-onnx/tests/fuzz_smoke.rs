//! A seeded, bounded mutation fuzzer over the cargo-fuzz targets' bodies (`turbonnx_onnx::fuzz`)
//! that runs in the test suite, with no cargo-fuzz or nightly toolchain: small valid models,
//! their bytes flipped, overwritten, truncated and spliced, each loaded and run once. No panic
//! (caught or not), no abort, and the process stays under 256 MiB. Its own test binary, so the
//! panic hook and the peak RSS are this test's alone.

mod common;

use std::sync::Mutex;
use std::time::Instant;

use common::{t_f32, t_i64, vi_dims};
use prost::Message;
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto,
    TensorProto, ValueInfoProto,
};
use turbonnx_onnx::fuzz;

/// Inputs tried; the seed fixes every one of them.
const ITERATIONS: usize = 5000;
const SEED: u64 = 0x9d5e_ed00_f022_0001;

static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn node(op: &str, ins: &[&str], outs: &[&str], attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: ins.iter().map(|s| s.to_string()).collect(),
        output: outs.iter().map(|s| s.to_string()).collect(),
        attribute,
        ..Default::default()
    }
}

fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: v.to_vec(),
        r#type: 7,
        ..Default::default()
    }
}

fn int(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i,
        r#type: 2,
        ..Default::default()
    }
}

fn vi(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

fn model(
    nodes: Vec<NodeProto>,
    init: Vec<TensorProto>,
    inputs: Vec<ValueInfoProto>,
    outputs: &[&str],
) -> Vec<u8> {
    ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: nodes,
            initializer: init,
            input: inputs,
            output: outputs.iter().map(|o| vi(o)).collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn ramp(shape: &[usize]) -> turbonnx_onnx::Tensor {
    let n = shape.iter().product();
    t_f32(shape, (0..n).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect())
}

/// Small valid models over most of the op set.
fn seeds() -> Vec<Vec<u8>> {
    vec![
        model(
            vec![node("Add", &["x", "w"], &["y"], vec![])],
            vec![ramp(&[3, 4]).to_proto("w")],
            vec![vi_dims("x", 1, &[3, 4])],
            &["y"],
        ),
        model(
            vec![
                node(
                    "Conv",
                    &["x", "w", "b"],
                    &["c"],
                    vec![ints("pads", &[1, 1, 1, 1])],
                ),
                node("Relu", &["c"], &["r"], vec![]),
                node(
                    "MaxPool",
                    &["r"],
                    &["y"],
                    vec![ints("kernel_shape", &[2, 2])],
                ),
            ],
            vec![ramp(&[3, 2, 3, 3]).to_proto("w"), ramp(&[3]).to_proto("b")],
            vec![vi_dims("x", 1, &[1, 2, 5, 5])],
            &["y"],
        ),
        model(
            vec![
                node("Shape", &["x"], &["s"], vec![]),
                node("Gather", &["s", "i"], &["d"], vec![int("axis", 0)]),
                node("Unsqueeze", &["d", "a"], &["u"], vec![]),
                node("Concat", &["u", "m"], &["shape"], vec![int("axis", 0)]),
                node("Reshape", &["x", "shape"], &["y"], vec![]),
            ],
            vec![
                t_i64(&[], vec![0]).to_proto("i"),
                t_i64(&[1], vec![0]).to_proto("a"),
                t_i64(&[1], vec![-1]).to_proto("m"),
            ],
            vec![vi_dims("x", 1, &[2, 3, 4])],
            &["y"],
        ),
        model(
            vec![
                node("ConstantOfShape", &["s"], &["c"], vec![]),
                node("Expand", &["x", "s"], &["e"], vec![]),
                node("Tile", &["e", "r"], &["t"], vec![]),
                node("Range", &["z", "l", "o"], &["g"], vec![]),
                node("Add", &["t", "g"], &["y"], vec![]),
                node("Mul", &["c", "c"], &["y2"], vec![]),
            ],
            vec![
                t_i64(&[2], vec![2, 4]).to_proto("s"),
                t_i64(&[2], vec![1, 2]).to_proto("r"),
                t_f32(&[], vec![0.0]).to_proto("z"),
                t_f32(&[], vec![8.0]).to_proto("l"),
                t_f32(&[], vec![1.0]).to_proto("o"),
            ],
            vec![vi_dims("x", 1, &[1, 4])],
            &["y", "y2"],
        ),
        model(
            vec![
                node("MatMul", &["x", "w"], &["m"], vec![]),
                node("Softmax", &["m"], &["s"], vec![int("axis", -1)]),
                node("Transpose", &["s"], &["y"], vec![ints("perm", &[1, 0])]),
            ],
            vec![ramp(&[4, 3]).to_proto("w")],
            vec![vi_dims("x", 1, &[2, 4])],
            &["y"],
        ),
        {
            let mut g = ModelProto::decode(
                model(
                    vec![node("Gather", &["w", "x"], &["y"], vec![])],
                    vec![],
                    vec![vi_dims("x", 7, &[2])],
                    &["y"],
                )
                .as_slice(),
            )
            .expect("seed");
            g.graph.as_mut().expect("graph").sparse_initializer = vec![SparseTensorProto {
                values: Some(t_f32(&[2], vec![1.0, 2.0]).to_proto("w")),
                indices: Some(t_i64(&[2], vec![1, 5]).to_proto("")),
                dims: vec![3, 2],
            }];
            g.encode_to_vec()
        },
        model(
            vec![node(
                "Resize",
                &["x", "", "sc"],
                &["y"],
                vec![AttributeProto {
                    name: "mode".to_string(),
                    s: b"nearest".to_vec(),
                    r#type: 3,
                    ..Default::default()
                }],
            )],
            vec![t_f32(&[4], vec![1.0, 1.0, 2.0, 2.0]).to_proto("sc")],
            vec![vi_dims("x", 1, &[1, 1, 2, 2])],
            &["y"],
        ),
        model(
            vec![
                node("TopK", &["x", "k"], &["v", "i"], vec![]),
                node("Cast", &["i"], &["f"], vec![int("to", 1)]),
                node("Greater", &["v", "f"], &["g"], vec![]),
                node("Where", &["g", "v", "f"], &["y"], vec![]),
            ],
            vec![t_i64(&[1], vec![2]).to_proto("k")],
            vec![vi_dims("x", 1, &[3, 5])],
            &["y"],
        ),
        model(
            vec![
                node("DynamicQuantizeLinear", &["x"], &["q", "s", "z"], vec![]),
                node("MatMulInteger", &["q", "w", "z"], &["y"], vec![]),
            ],
            vec![{
                let w: Vec<i32> = (0..12).map(|i| (i * 17) % 256).collect();
                let mut p = t_i64(&[4, 3], vec![0; 12]).to_proto("w");
                p.data_type = 2;
                p.raw_data = Default::default();
                p.int32_data = w;
                p
            }],
            vec![vi_dims("x", 1, &[2, 4])],
            &["y"],
        ),
        model(
            vec![
                node(
                    "LayerNormalization",
                    &["x", "g"],
                    &["n"],
                    vec![int("axis", -1)],
                ),
                node("Slice", &["n", "st", "en"], &["sl"], vec![]),
                node("Split", &["sl"], &["a", "b"], vec![int("axis", 1)]),
                node("ReduceMean", &["a"], &["y"], vec![]),
            ],
            vec![
                ramp(&[6]).to_proto("g"),
                t_i64(&[1], vec![0]).to_proto("st"),
                t_i64(&[1], vec![2]).to_proto("en"),
            ],
            vec![vi_dims("x", 1, &[3, 6])],
            &["y", "b"],
        ),
    ]
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Bytes a mutated varint or length is likely to land on.
const INTERESTING: [u8; 8] = [0x00, 0x01, 0x7f, 0x80, 0xff, 0x40, 0x10, 0x20];

/// Dims, ints and counts a mutated field is likely to land on.
const EDGES: [i64; 10] = [0, 1, 2, -1, 3, 7, 1 << 20, 1 << 31, 1 << 40, i64::MAX];

/// Ops a node may be renamed to: each takes inputs another op made for itself.
const OPS: [&str; 16] = [
    "Add",
    "Conv",
    "MatMul",
    "Gather",
    "Reshape",
    "Expand",
    "Tile",
    "Range",
    "Resize",
    "Slice",
    "Concat",
    "Transpose",
    "TopK",
    "Split",
    "ConstantOfShape",
    "LayerNormalization",
];

/// One seed, decoded and one field changed: a dim, an attribute, an op, an input, a type or
/// an initializer's bytes. Keeps the model well-formed protobuf, so the change reaches the
/// session and the ops.
fn mutate_fields(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
    let mut m = ModelProto::decode(seed).expect("seed");
    let g = m.graph.as_mut().expect("graph");
    let edge = |rng: &mut Rng| EDGES[rng.below(EDGES.len())];
    match rng.below(7) {
        0 if !g.initializer.is_empty() => {
            let i = rng.below(g.initializer.len());
            let t = &mut g.initializer[i];
            match rng.below(3) {
                0 if !t.dims.is_empty() => {
                    let d = rng.below(t.dims.len());
                    t.dims[d] = edge(rng);
                }
                1 => t.data_type = rng.below(17) as i32,
                _ => {
                    let keep = rng.below(t.raw_data.len() + 1);
                    t.raw_data = t.raw_data.slice(..keep);
                }
            }
        }
        1 | 2 if !g.node.is_empty() => {
            let i = rng.below(g.node.len());
            let n = &mut g.node[i];
            if n.attribute.is_empty() || rng.below(2) == 0 {
                n.op_type = OPS[rng.below(OPS.len())].to_string();
            } else {
                let a = rng.below(n.attribute.len());
                let at = &mut n.attribute[a];
                if at.ints.is_empty() {
                    at.i = edge(rng);
                } else {
                    let k = rng.below(at.ints.len());
                    at.ints[k] = edge(rng);
                }
            }
        }
        3 if !g.node.is_empty() => {
            let i = rng.below(g.node.len());
            let n = &mut g.node[i];
            if rng.below(2) == 0 {
                n.input.pop();
            } else {
                let from = rng.below(n.input.len() + 1);
                let name = n.input.get(from).cloned().unwrap_or_default();
                n.input.push(name);
            }
        }
        4 if !g.input.is_empty() => {
            use turbonnx_onnx::__private::onnx::tensor_shape_proto::dimension::Value;
            use turbonnx_onnx::__private::onnx::type_proto;
            let i = rng.below(g.input.len());
            let v = edge(rng);
            if let Some(type_proto::Value::TensorType(t)) =
                g.input[i].r#type.as_mut().and_then(|t| t.value.as_mut())
                && let Some(shape) = t.shape.as_mut()
                && !shape.dim.is_empty()
            {
                let d = rng.below(shape.dim.len());
                shape.dim[d].value = Some(Value::DimValue(v.clamp(0, 64)));
            }
        }
        5 if !g.sparse_initializer.is_empty() => {
            let s = &mut g.sparse_initializer[0];
            let d = rng.below(s.dims.len().max(1));
            if let Some(dim) = s.dims.get_mut(d) {
                *dim = edge(rng);
            }
        }
        _ => {
            let o = rng.below(g.output.len().max(1));
            if let Some(out) = g.output.get_mut(o) {
                out.name = g
                    .node
                    .first()
                    .and_then(|n| n.input.first().cloned())
                    .unwrap_or_default();
            }
        }
    }
    m.encode_to_vec()
}

/// One seed, with one or two fields changed (`mutate_fields`) or one or two byte edits.
fn mutate(rng: &mut Rng, seeds: &[Vec<u8>]) -> Vec<u8> {
    if rng.below(2) == 0 {
        let mut v = seeds[rng.below(seeds.len())].clone();
        for _ in 0..1 + rng.below(2) {
            v = mutate_fields(rng, &v);
        }
        return v;
    }
    let mut v = seeds[rng.below(seeds.len())].clone();
    for _ in 0..1 + rng.below(2) {
        if v.is_empty() {
            break;
        }
        let at = rng.below(v.len());
        match rng.below(6) {
            0 => v[at] ^= 1 << rng.below(8),
            1 => v[at] = INTERESTING[rng.below(INTERESTING.len())],
            2 => v[at] = rng.next() as u8,
            3 => v.truncate(at),
            4 => {
                // A large varint, as a huge dim, length or count.
                let big = [0xff, 0xff, 0xff, 0xff, 0x0f];
                v.splice(at..at, big);
            }
            _ => {
                // Another seed's bytes spliced in.
                let other = &seeds[rng.below(seeds.len())];
                let from = rng.below(other.len());
                let len = rng.below(64).min(other.len() - from);
                let end = (at + len).min(v.len());
                v.splice(at..end, other[from..from + len].iter().copied());
            }
        }
    }
    v
}

#[test]
fn seeded_mutations_never_panic() {
    let seeds = seeds();
    for (i, s) in seeds.iter().enumerate() {
        assert_eq!(
            fuzz::load_and_run(s),
            Some(true),
            "seed {i} must load and run"
        );
    }
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        PANICS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(info.to_string());
        default_hook(info);
    }));
    let start = Instant::now();
    let mut rng = Rng(SEED);
    let (mut parsed, mut loaded, mut ran) = (0, 0, 0);
    let mut first_panic: Option<Vec<u8>> = None;
    for _ in 0..ITERATIONS {
        let input = mutate(&mut rng, &seeds);
        let before = PANICS.lock().unwrap_or_else(|e| e.into_inner()).len();
        parsed += usize::from(fuzz::parse(&input));
        if let Some(ok) = fuzz::load_and_run(&input) {
            loaded += 1;
            ran += usize::from(ok);
        }
        if first_panic.is_none() && PANICS.lock().unwrap_or_else(|e| e.into_inner()).len() > before
        {
            first_panic = Some(input);
        }
    }
    let took = start.elapsed();
    let _ = std::panic::take_hook();
    let peak = common::peak_rss_bytes();
    println!(
        "{ITERATIONS} inputs: {parsed} parsed, {loaded} loaded, {ran} ran; {took:?}, peak RSS {:?} MiB",
        peak.map(|p| p >> 20)
    );
    let panics = PANICS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        panics.is_empty(),
        "{} panics, the first on input {:?}: {:?}",
        panics.len(),
        first_panic,
        &panics[..panics.len().min(3)]
    );
    common::assert_peak_under(peak, 256 << 20, "the fuzz smoke");
    assert!(took.as_secs() < 20, "took {took:?}");
}
