//! `Session`: validates a loaded `ModelProto`, computes an execution order,
//! and runs it by dispatching each node to `crate::ops::run_op`.

use std::collections::{HashMap, HashSet};

use crate::error::{Result, TurbonnxError};
use crate::onnx::{GraphProto, ModelProto, OperatorSetIdProto};
use crate::ops::{self, Node};
use crate::tensor::Tensor;

/// A validated, ready-to-run graph: node domains/ops are all supported,
/// every input resolves to an initializer/graph input/earlier node output,
/// and the execution order is fixed.
#[derive(Debug)]
pub struct Session {
    graph: GraphProto,
    /// Resolved opset version per node, parallel to `graph.node`.
    node_opset: Vec<i64>,
    /// Node indices (into `graph.node`) in execution order.
    order: Vec<usize>,
}

fn is_onnx_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

/// The `opset_import` version for `domain`, treating an empty domain and
/// `"ai.onnx"` as the same domain. Unlisted domains default to 1, matching
/// ONNX's "absent opset_import entry" convention.
fn resolve_opset(imports: &[OperatorSetIdProto], domain: &str) -> i64 {
    for imp in imports {
        if imp.domain == domain {
            return imp.version;
        }
    }
    if is_onnx_domain(domain) {
        for imp in imports {
            if is_onnx_domain(&imp.domain) {
                return imp.version;
            }
        }
    }
    1
}

impl Session {
    /// Validates `model` and builds a ready-to-run `Session`.
    ///
    /// Fails with `Err(Unsupported{..})` naming the first node (in file
    /// order) whose domain isn't `ai.onnx` or whose op isn't implemented,
    /// and with `Err(Model)` when a node reads a value that no input,
    /// initializer, or any node produces, when two nodes share an output
    /// name, or when the graph has a cycle.
    pub fn new(mut model: ModelProto) -> Result<Session> {
        let graph = model
            .graph
            .take()
            .ok_or_else(|| TurbonnxError::Model("model has no graph".to_string()))?;

        for node in &graph.node {
            if !is_onnx_domain(&node.domain) || !ops::is_supported(&node.domain, &node.op_type) {
                let opset = resolve_opset(&model.opset_import, &node.domain);
                return Err(TurbonnxError::Unsupported {
                    op: node.op_type.clone(),
                    domain: node.domain.clone(),
                    opset,
                });
            }
        }

        let mut seen_outputs: HashSet<&str> = HashSet::new();
        for node in &graph.node {
            for out in &node.output {
                if out.is_empty() {
                    continue;
                }
                if !seen_outputs.insert(out.as_str()) {
                    return Err(TurbonnxError::Model(format!(
                        "duplicate output name '{out}'"
                    )));
                }
            }
        }

        let mut known: HashSet<&str> = HashSet::new();
        known.extend(graph.initializer.iter().map(|t| t.name.as_str()));
        known.extend(graph.input.iter().map(|vi| vi.name.as_str()));
        known.extend(seen_outputs.iter().copied());
        for node in &graph.node {
            for name in &node.input {
                if !name.is_empty() && !known.contains(name.as_str()) {
                    return Err(TurbonnxError::Model(format!(
                        "node '{}' reads undefined value '{name}'",
                        node.name
                    )));
                }
            }
        }

        let order = topological_order(&graph)?;

        let node_opset = graph
            .node
            .iter()
            .map(|node| resolve_opset(&model.opset_import, &node.domain))
            .collect();

        Ok(Session {
            graph,
            node_opset,
            order,
        })
    }

    /// Graph inputs that are not initializers.
    pub fn input_names(&self) -> Vec<String> {
        let initializers: HashSet<&str> = self
            .graph
            .initializer
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        self.graph
            .input
            .iter()
            .filter(|vi| !initializers.contains(vi.name.as_str()))
            .map(|vi| vi.name.clone())
            .collect()
    }

    /// Runs the graph against `inputs`, returning outputs in graph-output
    /// order. Each intermediate value is dropped after its last consumer.
    pub fn run(&self, inputs: Vec<(String, Tensor)>) -> Result<Vec<(String, Tensor)>> {
        let mut values: HashMap<String, Tensor> = HashMap::new();
        for t in &self.graph.initializer {
            values.insert(t.name.clone(), Tensor::from_proto(t)?);
        }
        for (name, tensor) in inputs {
            values.insert(name, tensor);
        }

        // Last position (index into `order`) at which each value is read.
        // Graph outputs get position `order.len()` (one past the last real
        // node) so they survive the per-node drop below and are still
        // there for the final gather.
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (pos, &idx) in self.order.iter().enumerate() {
            for name in &self.graph.node[idx].input {
                if !name.is_empty() {
                    last_use.insert(name.as_str(), pos);
                }
            }
        }
        for out in &self.graph.output {
            last_use.insert(out.name.as_str(), self.order.len());
        }

        for (pos, &idx) in self.order.iter().enumerate() {
            let node_proto = &self.graph.node[idx];
            let node = Node {
                op_type: node_proto.op_type.as_str(),
                opset: self.node_opset[idx],
                proto: node_proto,
            };
            let in_refs: Vec<Option<&Tensor>> = node_proto
                .input
                .iter()
                .map(|name| {
                    if name.is_empty() {
                        None
                    } else {
                        values.get(name)
                    }
                })
                .collect();

            let outputs = ops::run_op(&node, &in_refs)?;

            for (name, tensor) in node_proto.output.iter().zip(outputs) {
                if !name.is_empty() {
                    values.insert(name.clone(), tensor);
                }
            }

            let to_drop: Vec<String> = values
                .keys()
                .filter(|k| last_use.get(k.as_str()).copied() == Some(pos))
                .cloned()
                .collect();
            for k in to_drop {
                values.remove(&k);
            }
        }

        let mut result = Vec::with_capacity(self.graph.output.len());
        for out in &self.graph.output {
            let tensor = values.remove(&out.name).ok_or_else(|| {
                TurbonnxError::Model(format!("graph output '{}' was never produced", out.name))
            })?;
            result.push((out.name.clone(), tensor));
        }
        Ok(result)
    }
}

/// Kahn's algorithm, but scanning left-to-right each pass instead of a
/// queue: an already-sorted ONNX file (the common case) comes out in the
/// same order. Every input has already been checked against `known`
/// (initializers/graph inputs/some node's output), so failing to place
/// every node here means a cycle, not a dangling reference.
fn topological_order(graph: &GraphProto) -> Result<Vec<usize>> {
    let n = graph.node.len();
    let mut produced: HashSet<&str> = HashSet::new();
    produced.extend(graph.initializer.iter().map(|t| t.name.as_str()));
    produced.extend(graph.input.iter().map(|vi| vi.name.as_str()));

    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    loop {
        let mut progressed = false;
        for (i, node) in graph.node.iter().enumerate() {
            if done[i] {
                continue;
            }
            let ready = node
                .input
                .iter()
                .all(|name| name.is_empty() || produced.contains(name.as_str()));
            if ready {
                done[i] = true;
                order.push(i);
                produced.extend(
                    node.output
                        .iter()
                        .filter(|o| !o.is_empty())
                        .map(String::as_str),
                );
                progressed = true;
            }
        }
        if order.len() == n || !progressed {
            break;
        }
    }

    if order.len() != n {
        return Err(TurbonnxError::Model(
            "graph has a cycle: topological sort could not complete".to_string(),
        ));
    }
    Ok(order)
}
