// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/graph_transformer_utils.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The load-time graph optimiser `Session::new` runs on the decoded graph
//! before scheduling it: constant folding, Identity removal, BatchNorm
//! folding, and FusedConv epilogues for a bias, an activation and a
//! residual Add. Each rewrite fires under the conditions onnxruntime's own
//! rewrite checks, and refuses where ORT refuses.
//!
//! Order, as ORT's levels: constant folding, Identity removal, Conv+BN and
//! Conv+Add (level 1, repeated until a round changes nothing, at most 10
//! rounds); then dynamic-int8 MatMul and ConvInteger, Conv+activation,
//! Conv+PRelu, MatMul+bias, Conv+Swish, GELU, LayerNorm and QuickGelu (level
//! 2); then Conv+Add+activation (level 3). The ConvInteger epilogue,
//! Conv+PRelu and Conv+Swish are turbonnx's own (ORT's CPU fusions take
//! none of them).

mod conv;
mod dq_matmul;
mod fold;
mod gelu;
mod layer_norm;
mod matmul_bias;

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::{Result, TurbonnxError};
use crate::onnx::attribute_proto::AttributeType;
use crate::onnx::{AttributeProto, GraphProto, NodeProto};
use crate::ops;
use crate::tensor::Tensor;

/// Switches passes off: a comma-separated list of pass names, or `all`.
pub const DISABLE_OPT_ENV: &str = "TURBONNX_DISABLE_OPT";

/// Every pass, in the order they run, then `winograd`, which is no graph rewrite: it lets
/// `Session::new` pack Conv weights for Winograd (`NodeCache::winograd`), and its count is the
/// nodes it packed.
const PASSES: [&str; 14] = [
    "const_fold",
    "identity",
    "bn_into_conv",
    "conv_bias_add",
    "dq_matmul",
    "matmul_bias_add",
    "conv_activation",
    "conv_prelu",
    "conv_swish",
    "gelu",
    "layer_norm",
    "quick_gelu",
    "conv_residual_add",
    "winograd",
];

/// Whether `TURBONNX_DISABLE_OPT` leaves `pass` on; `Err` on a value that names an unknown
/// pass.
pub(crate) fn enabled(pass: &str) -> Result<bool> {
    let off = disabled(std::env::var(DISABLE_OPT_ENV).ok().as_deref())?;
    Ok(!off.contains(&pass))
}

/// Rewrites made, per pass name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OptStats(pub BTreeMap<&'static str, usize>);

type Pass = fn(&mut Ctx) -> Result<usize>;

/// Runs every pass `TURBONNX_DISABLE_OPT` leaves on; `fold` false also leaves out
/// `const_fold`.
pub(crate) fn optimize(
    graph: &mut GraphProto,
    init: &mut HashMap<String, Tensor>,
    opset: i64,
    fold: bool,
) -> Result<OptStats> {
    let mut off = disabled(std::env::var(DISABLE_OPT_ENV).ok().as_deref())?;
    if !fold {
        off.push("const_fold");
    }
    let mut cx = Ctx::new(graph, init, opset);
    let mut stats = OptStats(PASSES.iter().map(|&p| (p, 0)).collect());
    let mut run = |cx: &mut Ctx, name: &'static str, pass: Pass| -> Result<usize> {
        if off.contains(&name) {
            return Ok(0);
        }
        let n = pass(cx)?;
        cx.compact();
        *stats.0.entry(name).or_default() += n;
        Ok(n)
    };
    let level1: [(&'static str, Pass); 4] = [
        ("const_fold", fold::const_fold),
        ("identity", fold::identity),
        ("bn_into_conv", conv::bn_into_conv),
        ("conv_bias_add", conv::conv_bias_add),
    ];
    for _ in 0..10 {
        let mut changed = 0;
        for (name, pass) in level1 {
            changed += run(&mut cx, name, pass)?;
        }
        if changed == 0 {
            break;
        }
    }
    run(&mut cx, "dq_matmul", dq_matmul::dq_matmul)?;
    run(&mut cx, "matmul_bias_add", matmul_bias::matmul_bias_add)?;
    run(&mut cx, "conv_activation", conv::conv_activation)?;
    run(&mut cx, "conv_prelu", conv::conv_prelu)?;
    run(&mut cx, "conv_swish", conv::conv_swish)?;
    run(&mut cx, "gelu", gelu::gelu)?;
    run(&mut cx, "layer_norm", layer_norm::layer_norm)?;
    run(&mut cx, "quick_gelu", gelu::quick_gelu)?;
    run(&mut cx, "conv_residual_add", conv::conv_residual_add)?;
    cx.compact();
    cx.drop_unread_initializers();
    Ok(stats)
}

/// The passes `spec` (the `DISABLE_OPT_ENV` value) switches off.
fn disabled(spec: Option<&str>) -> Result<Vec<&'static str>> {
    let mut off = Vec::new();
    for part in spec.unwrap_or("").split(',').map(str::trim) {
        match part {
            "" => {}
            "all" => return Ok(PASSES.to_vec()),
            _ => match PASSES.iter().find(|&&p| p == part) {
                Some(&p) => off.push(p),
                None => {
                    return Err(TurbonnxError::Model(format!(
                        "{DISABLE_OPT_ENV}: unknown pass '{part}' (known: all, {})",
                        PASSES.join(", ")
                    )));
                }
            },
        }
    }
    Ok(off)
}

/// The graph being rewritten, with who reads and who writes each value.
/// Every edit goes through `set_input`, `push_input`, `set_output` and
/// `remove`, which keep those indexes current. A pass marks nodes removed;
/// the driver compacts them away after each pass, so every pass starts on a
/// clean graph.
pub(crate) struct Ctx<'a> {
    graph: &'a mut GraphProto,
    init: &'a mut HashMap<String, Tensor>,
    opset: i64,
    removed: Vec<bool>,
    inputs: HashSet<String>,
    outputs: HashSet<String>,
    /// Each value's live `(node, input slot)` readers.
    readers: HashMap<String, Vec<(usize, usize)>>,
    /// Each value's live producing node.
    producer: HashMap<String, usize>,
    /// The multiply-adds constant folding has spent on this load, across its passes.
    fold_muladds: usize,
}

impl<'a> Ctx<'a> {
    fn new(graph: &'a mut GraphProto, init: &'a mut HashMap<String, Tensor>, opset: i64) -> Self {
        let inputs = graph.input.iter().map(|v| v.name.clone()).collect();
        let outputs = graph.output.iter().map(|v| v.name.clone()).collect();
        let mut cx = Ctx {
            graph,
            init,
            opset,
            removed: Vec::new(),
            inputs,
            outputs,
            readers: HashMap::new(),
            producer: HashMap::new(),
            fold_muladds: 0,
        };
        cx.compact();
        cx
    }
}

impl Ctx<'_> {
    fn node(&self, i: usize) -> &NodeProto {
        &self.graph.node[i]
    }

    fn remove(&mut self, i: usize) {
        self.removed[i] = true;
        let node = &self.graph.node[i];
        for (s, name) in node.input.iter().enumerate() {
            if let Some(r) = self.readers.get_mut(name) {
                r.retain(|&e| e != (i, s));
            }
        }
        for name in &node.output {
            if self.producer.get(name) == Some(&i) {
                self.producer.remove(name);
            }
        }
    }

    /// Drops removed nodes and rebuilds the indexes.
    fn compact(&mut self) {
        let mut keep = self.removed.iter().map(|r| !r);
        self.graph.node.retain(|_| keep.next().unwrap_or(true));
        self.removed = vec![false; self.graph.node.len()];
        self.readers.clear();
        self.producer.clear();
        for (i, n) in self.graph.node.iter().enumerate() {
            for (s, name) in n.input.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
                self.readers.entry(name.clone()).or_default().push((i, s));
            }
            for name in n.output.iter().filter(|n| !n.is_empty()) {
                self.producer.insert(name.clone(), i);
            }
        }
    }

    fn set_input(&mut self, i: usize, s: usize, name: &str) {
        let old = std::mem::replace(&mut self.graph.node[i].input[s], name.to_string());
        if let Some(r) = self.readers.get_mut(&old) {
            r.retain(|&e| e != (i, s));
        }
        if !name.is_empty() {
            self.readers
                .entry(name.to_string())
                .or_default()
                .push((i, s));
        }
    }

    /// Sets input `s` of node `i`, adding empty inputs before it as needed.
    fn put_input(&mut self, i: usize, s: usize, name: &str) {
        let ins = &mut self.graph.node[i].input;
        if ins.len() <= s {
            ins.resize(s + 1, String::new());
        }
        self.set_input(i, s, name);
    }

    /// Makes node `i` write `name` as its only output.
    fn set_output(&mut self, i: usize, name: &str) {
        for old in std::mem::replace(&mut self.graph.node[i].output, vec![name.to_string()]) {
            if self.producer.get(&old) == Some(&i) {
                self.producer.remove(&old);
            }
        }
        self.producer.insert(name.to_string(), i);
    }

    /// Makes node `i` write `new` where it wrote `old`.
    fn rename_output(&mut self, i: usize, old: &str, new: &str) {
        for o in self.graph.node[i].output.iter_mut().filter(|o| *o == old) {
            *o = new.to_string();
        }
        self.producer.remove(old);
        self.producer.insert(new.to_string(), i);
    }

    /// Makes node `i` the op `domain::op` reading `inputs` and writing `out`
    /// alone, with `attribute` as its attributes. The nodes it absorbs must
    /// be removed first.
    fn rewrite(
        &mut self,
        i: usize,
        (domain, op): (&str, &str),
        inputs: Vec<String>,
        attribute: Vec<AttributeProto>,
        out: &str,
    ) {
        for s in 0..self.graph.node[i].input.len() {
            self.set_input(i, s, "");
        }
        let n = &mut self.graph.node[i];
        n.domain = domain.to_string();
        n.op_type = op.to_string();
        n.attribute = attribute;
        n.input = inputs;
        for (s, name) in n.input.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
            self.readers.entry(name.clone()).or_default().push((i, s));
        }
        self.set_output(i, out);
    }

    fn is_input(&self, name: &str) -> bool {
        self.inputs.contains(name)
    }

    fn is_output(&self, name: &str) -> bool {
        self.outputs.contains(name)
    }

    /// The fixed value of `name`: an initializer no feed can replace (ORT's
    /// `NodeArgIsConstant`).
    fn constant(&self, name: &str) -> Option<&Tensor> {
        if name.is_empty() || self.is_input(name) {
            return None;
        }
        self.init.get(name)
    }

    fn f32_constant(&self, name: &str) -> Option<&ndarray::ArrayD<f32>> {
        match self.constant(name)? {
            Tensor::F32(a) => Some(a),
            _ => None,
        }
    }

    /// Every live `(node, input slot)` that reads `name`.
    fn readers(&self, name: &str) -> &[(usize, usize)] {
        self.readers.get(name).map_or(&[], Vec::as_slice)
    }

    /// The one live `(node, slot)` reading `name`, when `name` has exactly
    /// one reader and is not a graph output (ORT's `CheckOutputEdges(.., 1)`).
    fn lone_reader(&self, name: &str) -> Option<(usize, usize)> {
        if name.is_empty() || self.is_output(name) {
            return None;
        }
        match self.readers(name) {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// Node `i`'s one output: the first, named, with any others empty
    /// (unused optional outputs).
    fn sole_output(&self, i: usize) -> Option<&str> {
        let out = &self.graph.node[i].output;
        let first = out.first().filter(|o| !o.is_empty())?;
        out.iter()
            .skip(1)
            .all(String::is_empty)
            .then_some(first.as_str())
    }

    /// Node `i` has between `lo` and `hi` inputs.
    fn arity(&self, i: usize, lo: usize, hi: usize) -> bool {
        (lo..=hi).contains(&self.graph.node[i].input.len())
    }

    /// The value of `name` when it is a constant F32 holding one element in at
    /// most `max_rank` dims.
    fn scalar(&self, name: &str, max_rank: usize) -> Option<f32> {
        let t = self.f32_constant(name)?;
        (t.ndim() <= max_rank && t.len() == 1).then(|| t.iter().next().copied())?
    }

    fn producer(&self, name: &str) -> Option<usize> {
        self.producer.get(name).copied()
    }

    /// Node `i` is the ONNX op `op` at a version ORT's rewrite accepts:
    /// `since` is the first opset whose version of `op` it lists.
    fn is_op(&self, i: usize, op: &str, since: i64) -> bool {
        let n = &self.graph.node[i];
        !self.removed[i] && n.op_type == op && ops::is_onnx_domain(&n.domain) && self.opset >= since
    }

    fn attr(&self, i: usize, name: &str) -> Option<&AttributeProto> {
        self.graph.node[i].attribute.iter().find(|a| a.name == name)
    }

    /// Adds `t` as a new initializer named after `base`, unique in the graph.
    fn add_initializer(&mut self, base: &str, t: Tensor) -> String {
        let name = (0..)
            .map(|k| format!("{base}__tnx{k}"))
            .find(|n| {
                !self.init.contains_key(n) && !self.is_input(n) && !self.producer.contains_key(n)
            })
            .expect("an unused name");
        self.init.insert(name.clone(), t);
        name
    }

    /// Drops each initializer no node reads any more, unless a feed can
    /// replace it or it is a graph output.
    fn drop_unread_initializers(&mut self) {
        let Ctx {
            init,
            readers,
            inputs,
            outputs,
            ..
        } = self;
        init.retain(|k, _| {
            readers.get(k).is_some_and(|r| !r.is_empty())
                || inputs.contains(k)
                || outputs.contains(k)
        });
    }
}

fn float_attr(name: &str, f: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        f,
        r#type: AttributeType::Float as i32,
        ..Default::default()
    }
}

fn int_attr(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i,
        r#type: AttributeType::Int as i32,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::{PASSES, disabled};

    #[test]
    fn disabled_parses_names_and_all() {
        assert_eq!(disabled(None).unwrap(), Vec::<&str>::new());
        assert_eq!(disabled(Some("")).unwrap(), Vec::<&str>::new());
        assert_eq!(
            disabled(Some(" identity ,const_fold")).unwrap(),
            vec!["identity", "const_fold"]
        );
        assert_eq!(disabled(Some("identity,all")).unwrap(), PASSES.to_vec());
        assert!(disabled(Some("conv")).is_err());
    }
}
