// Ported from onnxruntime v1.32.0 onnxruntime/core/framework/tensorprotoutils.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! `Session`: validates a loaded model, computes an execution order,
//! and runs it node by node.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ndarray::{ArrayD, IxDyn};

use crate::error::{BudgetKind, Result, TurbonnxError};
use crate::model_info::{self, ValueInfo};
use crate::onnx::{self, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto};
use crate::ops::arena::{self, Arena};
use crate::ops::budget::{self, Budget};
use crate::ops::{self, ArenaStats, Node, NodeCache};
use crate::optimize::{OptStats, optimize};
use crate::tensor::Tensor;

/// Tensors by name: a run's feeds or its outputs.
pub type NamedTensors = Vec<(String, Tensor)>;

/// One executed node's kernel time, from `Session::run_profiled`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeTiming {
    pub op_type: String,
    pub node_name: String,
    pub nanos: u64,
}

/// How `Session::from_path_with_options` and `Session::from_bytes` build a session.
/// `Default` is what `Session::from_path` uses: memory first, within the host's memory
/// (`max_session_bytes`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SessionOptions {
    prefer_speed: bool,
    max_session_bytes: Option<u64>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        SessionOptions {
            prefer_speed: false,
            max_session_bytes: budget::default_session_bytes(),
        }
    }
}

impl SessionOptions {
    /// The most memory, in bytes, the session may hold at once; `None` sets no limit beyond
    /// the per-tensor cap (`TURBONNX_MAX_TENSOR_BYTES`).
    ///
    /// What counts against it: the weights the session keeps (each initializer as decoded, the
    /// constants folded at load, and the packed and Winograd forms built from them), and, while
    /// a run is in progress, the run's inputs, each value a node computes until its last reader
    /// has run, and the buffers an op allocates as it runs. Runs in progress at once share the
    /// one budget. Not counted: the activation slots a session keeps between runs (at most
    /// `TURBONNX_ARENA_BYTES`; `Session::trim` frees them), what the allocator keeps after a
    /// free, and the scratch a kernel takes on a pool worker, which the per-tensor cap bounds.
    /// Sessions running at once on one Rayon pool: a worker running one session's op that
    /// picks up a piece of another session's op while it waits counts what that piece
    /// allocates against the first session until the op ends. The counts still balance, but a
    /// budget is exact for its own session only when no other session runs on the pool at once.
    ///
    /// Going over is an error. Every weight a load keeps, and every buffer an op allocates
    /// through the shared size check (its declared outputs among them), is checked before it
    /// is allocated; anything else an op makes is counted once the op has run.
    /// `Session::from_path_with_options`, `Session::from_bytes` and `Session::run` then return
    /// `Err(TurbonnxError::Budget { what, needed, used, limit, kind: BudgetKind::Session, .. })`:
    /// `what` names the initializer, node or op, `needed` the bytes it asked for, `used` the
    /// bytes the session held and `limit` this budget. Its message reads `initializer 'w':
    /// 4294967296 bytes more would take this session past its memory budget of 1073741824 bytes
    /// (0 in use; raise it with SessionOptions::max_session_bytes or
    /// TURBONNX_MAX_SESSION_BYTES)`. A constant that would go over when folded at load is not
    /// folded (it runs with the graph). Folding comes before the packed forms are charged, so
    /// when `from_path_with_options` or `from_bytes` folded constants and then went over, that
    /// load is dropped and the model loaded once more without folding, which is the session
    /// returned when it fits (the error otherwise). A run that fails this way leaves the
    /// session as it was.
    ///
    /// ```
    /// use turbonnx_onnx::{BudgetKind, TurbonnxError};
    ///
    /// /// How far over the session budget `err` went, if that is what it is.
    /// fn over_budget(err: &TurbonnxError) -> Option<u64> {
    ///     match err {
    ///         TurbonnxError::Budget { needed, used, limit, kind: BudgetKind::Session, .. } => {
    ///             Some((used + needed).saturating_sub(*limit))
    ///         }
    ///         _ => None,
    ///     }
    /// }
    /// # assert_eq!(over_budget(&TurbonnxError::Model(String::new())), None);
    /// ```
    ///
    /// The default is `TURBONNX_MAX_SESSION_BYTES` when that is set to a byte count (`0`: no
    /// budget), else the host's memory limit: physical RAM, and on Linux the smaller of that
    /// and the process's cgroup limit (v2 `memory.max`, v1 `memory.limit_in_bytes`); 4 GiB where
    /// neither can be read.
    #[must_use]
    pub fn max_session_bytes(mut self, bytes: Option<u64>) -> Self {
        self.max_session_bytes = bytes;
        self
    }

    /// Faster convolutions for more resident memory. On, the session holds every eligible
    /// 3x3 convolution's weight in Winograd's form, not only those within the default budget
    /// (what they add may reach 3/10 of the model's f32 weights). A weight in that form takes
    /// roughly 16/9 of its size, so each conv this adds costs about 7/9 of its weight in
    /// memory. Off by default. On AuraFace (M2 Pro) it measured about 1.15-1.4x faster for
    /// about 22% more load memory. Every other rule that picks a conv for Winograd still
    /// holds, and the outputs are the same bits at any thread count. Winograd runs on aarch64
    /// only: elsewhere this changes nothing.
    #[must_use]
    pub fn prefer_speed(mut self, on: bool) -> Self {
        self.prefer_speed = on;
        self
    }
}

/// A validated, ready-to-run graph: node domains/ops are all supported,
/// every input resolves to an initializer/graph input/earlier node output,
/// and the execution order and per-position eviction plan are both fixed.
#[derive(Debug)]
pub struct Session {
    graph: GraphProto,
    /// Initializers, decoded once here rather than on every `run` -- some
    /// M1 models carry hundreds of MB of weights, and `run` is benchmarked
    /// against ONNX Runtime.
    initializers: HashMap<String, Tensor>,
    /// Resolved opset version per node, parallel to `graph.node`.
    node_opset: Vec<i64>,
    /// Per-node prepared data, parallel to `graph.node`.
    caches: Vec<NodeCache>,
    /// Node indices (into `graph.node`) in execution order.
    order: Vec<usize>,
    /// `drop_at[pos]`: the non-output, non-initializer value names to evict
    /// from the live value map right after the node at `order[pos]` runs.
    /// Precomputed once here (see `compute_drop_plan`), not rebuilt by
    /// every `run` call.
    drop_at: Vec<Vec<String>>,
    /// `owned_at[pos]`: the input indices the node at `order[pos]` takes by
    /// value (see `compute_owned_plan`).
    owned_at: Vec<Vec<usize>>,
    opt_stats: OptStats,
    /// `SessionOptions::max_session_bytes`, charged with what the session holds after load.
    budget: Option<Arc<Budget>>,
    /// The activation slots and their plans (see `ops::arena`). A run takes
    /// them out for itself and puts them back when it ends, so two runs at
    /// once never share them: a run that finds them out allocates plainly.
    arena: Mutex<Parked>,
}

/// Where a session's slots are between runs.
#[derive(Debug, Default)]
enum Parked {
    /// None yet, or freed by `trim`.
    #[default]
    Empty,
    Idle(Box<Arena>),
    /// A run has them.
    Busy,
}

fn lock(slots: &Mutex<Parked>) -> std::sync::MutexGuard<'_, Parked> {
    // The slots only hold free blocks: ones a panicking run left are fine.
    slots.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes the slots out for a run (a new set when there are none), with the
/// guard that gives them back; `None` while another run has them.
fn take_slots(slots: &Mutex<Parked>, cap: usize) -> Option<(Arena, Unbusy<'_>)> {
    let mine = match std::mem::replace(&mut *lock(slots), Parked::Busy) {
        Parked::Idle(a) => *a,
        Parked::Empty => Arena::new(cap),
        Parked::Busy => return None,
    };
    Some((mine, Unbusy { slots, armed: true }))
}

/// A run's hold on the slots. `park` gives them back; dropped still armed
/// (the run unwound), it puts `Parked::Empty` back.
struct Unbusy<'a> {
    slots: &'a Mutex<Parked>,
    armed: bool,
}

impl Unbusy<'_> {
    /// Parks `mine`, or `Empty` when the run lost it, and disarms under the
    /// same lock: once the slots are parked another run may take them, and a
    /// later drop must not undo that run's `Busy`.
    fn park(&mut self, mine: Option<Arena>) {
        let mut p = lock(self.slots);
        *p = mine.map_or(Parked::Empty, |a| Parked::Idle(Box::new(a)));
        self.armed = false;
    }
}

impl Drop for Unbusy<'_> {
    fn drop(&mut self) {
        if self.armed {
            *lock(self.slots) = Parked::Empty;
        }
    }
}

/// `Session::hold_slots`: puts the slots back when dropped.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct SlotsHeld<'a>(&'a Session, Parked);

#[cfg(feature = "test-hooks")]
impl Drop for SlotsHeld<'_> {
    fn drop(&mut self) {
        *self.0.lock_arena() = std::mem::take(&mut self.1);
    }
}

/// The `opset_import` version for `domain`, treating an empty domain and
/// `"ai.onnx"` as the same domain. An exact string match on `domain` wins
/// over an ONNX-domain-equivalence match (so an import list carrying both
/// `""` and `"ai.onnx"` at different versions resolves by the node's own
/// spelling, not file order). A domain with no matching `opset_import`
/// entry at all is only tolerated for a non-ONNX domain (M1 never executes
/// those; the reported version is purely diagnostic for the `Unsupported`
/// error). The ONNX domain itself always needs a real entry: with none,
/// the model never declared what opset its built-in ops run against, which
/// is an invalid model, not something to silently default.
fn resolve_opset(imports: &[OperatorSetIdProto], domain: &str) -> Result<i64> {
    for imp in imports {
        if imp.domain == domain {
            return Ok(imp.version);
        }
    }
    if ops::is_onnx_domain(domain) {
        for imp in imports {
            if ops::is_onnx_domain(&imp.domain) {
                return Ok(imp.version);
            }
        }
        let named = if domain.is_empty() {
            "ai.onnx (default domain)"
        } else {
            domain
        };
        return Err(TurbonnxError::Model(format!(
            "no opset_import entry for domain '{named}'"
        )));
    }
    Ok(1)
}

/// Densifies one `sparse_initializer` entry into a (name, dense `Tensor`)
/// pair, the way ORT does: `indices` is either `[NNZ]` (linear indices into
/// the dense tensor) or `[NNZ, rank]` (per-dimension coordinates), and
/// `dims` gives the dense shape. An index outside the dense tensor's bounds
/// is `Err(Model)` -- a malformed model, not a panic.
fn densify_sparse_initializer(sparse: &SparseTensorProto) -> Result<(String, Tensor)> {
    let values_proto = sparse
        .values
        .as_ref()
        .ok_or_else(|| TurbonnxError::Model("sparse_initializer has no 'values'".to_string()))?;
    let indices_proto = sparse
        .indices
        .as_ref()
        .ok_or_else(|| TurbonnxError::Model("sparse_initializer has no 'indices'".to_string()))?;
    let name = values_proto.name.clone();
    if name.is_empty() {
        return Err(TurbonnxError::Model(
            "sparse_initializer 'values' tensor has no name".to_string(),
        ));
    }

    let values = Tensor::from_proto(values_proto)?;
    if values.shape().len() != 1 {
        return Err(TurbonnxError::Model(format!(
            "sparse_initializer '{name}': values must be rank 1, got shape {:?}",
            values.shape()
        )));
    }
    let nnz = values.len();

    let indices_tensor = Tensor::from_proto(indices_proto)?;
    // ORT also allows I8 sparse indices, unlike the I64/I32-only contract of
    // `Tensor::as_i64_vec` (shared with every ONNX shape/index input, which
    // the spec restricts to I64/I32).
    let indices: Vec<i64> = match &indices_tensor {
        Tensor::I8(a) => a.iter().map(|&v| i64::from(v)).collect(),
        other => other.as_i64_vec().map_err(|_| {
            TurbonnxError::Model(format!(
                "sparse_initializer '{name}': indices must be I64, I32, or I8"
            ))
        })?,
    };
    let indices_shape = indices_tensor.shape();

    let dense_dims: Vec<usize> = sparse
        .dims
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| {
                TurbonnxError::Model(format!(
                    "sparse_initializer '{name}': negative dense dim {d}"
                ))
            })
        })
        .collect::<Result<_>>()?;
    // `dims` comes straight from the model: a value like [i64::MAX, 3]
    // overflows usize on multiply. Caught here, before any allocation
    // sized by the product, as Err(Model) -- not a wraparound that would
    // either panic downstream (debug) or silently build the wrong-size
    // dense tensor (release).
    let dense_len: usize = dense_dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            TurbonnxError::Model(format!(
                "sparse_initializer '{name}': dense shape {dense_dims:?} overflows usize"
            ))
        })
    })?;

    let linear_indices: Vec<usize> = match indices_shape {
        [n] => {
            if *n != nnz {
                return Err(TurbonnxError::Model(format!(
                    "sparse_initializer '{name}': indices length {n} does not match {nnz} values"
                )));
            }
            indices
                .iter()
                .map(|&idx| {
                    if idx < 0 || idx as usize >= dense_len {
                        return Err(TurbonnxError::Model(format!(
                            "sparse_initializer '{name}': index {idx} out of range for {dense_len} dense elements"
                        )));
                    }
                    Ok(idx as usize)
                })
                .collect::<Result<_>>()?
        }
        [n, rank] => {
            if *n != nnz {
                return Err(TurbonnxError::Model(format!(
                    "sparse_initializer '{name}': indices outer dim {n} does not match {nnz} values"
                )));
            }
            if *rank != dense_dims.len() {
                return Err(TurbonnxError::Model(format!(
                    "sparse_initializer '{name}': indices rank {rank} does not match dense rank {}",
                    dense_dims.len()
                )));
            }
            // Row-major strides, e.g. shape [2,3,4] -> strides [12,4,1].
            let mut strides = vec![1usize; *rank];
            for r in (0..rank.saturating_sub(1)).rev() {
                strides[r] = strides[r + 1].checked_mul(dense_dims[r + 1]).ok_or_else(|| {
                    TurbonnxError::Model(format!(
                        "sparse_initializer '{name}': dense shape {dense_dims:?} overflows usize"
                    ))
                })?;
            }
            (0..nnz)
                .map(|i| {
                    let mut linear = 0usize;
                    for (j, &stride) in strides.iter().enumerate() {
                        let coord = indices[i * rank + j];
                        if coord < 0 || coord as usize >= dense_dims[j] {
                            return Err(TurbonnxError::Model(format!(
                                "sparse_initializer '{name}': coordinate {coord} out of range for dim {j} (size {})",
                                dense_dims[j]
                            )));
                        }
                        linear += coord as usize * stride;
                    }
                    Ok(linear)
                })
                .collect::<Result<_>>()?
        }
        other => {
            return Err(TurbonnxError::Model(format!(
                "sparse_initializer '{name}': indices must be rank 1 or 2, got shape {other:?}"
            )));
        }
    };

    // onnx.proto3 requires sparse indices "in ascending order without
    // duplication". A duplicate is ambiguous (which value wins?), so it's
    // Err(Model); unsorted-but-unique indices are unambiguous and accepted
    // (some exporters don't sort).
    let mut seen_linear = HashSet::with_capacity(linear_indices.len());
    for &lin in &linear_indices {
        if !seen_linear.insert(lin) {
            return Err(TurbonnxError::Model(format!(
                "sparse_initializer '{name}': duplicate index {lin}"
            )));
        }
    }

    macro_rules! densify {
        ($variant:ident, $zero:expr) => {{
            let Tensor::$variant(arr) = &values else {
                unreachable!("values dtype already matched")
            };
            let mut dense = ops::try_filled_vec("sparse_initializer", dense_len, $zero)?;
            for (flat, &lin) in arr.iter().zip(linear_indices.iter()) {
                dense[lin] = *flat;
            }
            Tensor::$variant(
                ArrayD::from_shape_vec(IxDyn(&dense_dims), dense).map_err(|e| {
                    TurbonnxError::Model(format!(
                        "sparse_initializer '{name}': failed to build dense tensor: {e}"
                    ))
                })?,
            )
        }};
    }

    let dense = match &values {
        Tensor::F32(_) => densify!(F32, 0.0f32),
        Tensor::F64(_) => densify!(F64, 0.0f64),
        Tensor::I64(_) => densify!(I64, 0i64),
        Tensor::I32(_) => densify!(I32, 0i32),
        Tensor::I8(_) => densify!(I8, 0i8),
        Tensor::U8(_) => densify!(U8, 0u8),
        Tensor::Bool(_) => densify!(Bool, false),
    };

    Ok((name, dense))
}

/// The bytes a tensor of ONNX type `data_type` and shape `dims` decodes to; `None` for a type,
/// dim or size the decode refuses anyway, with its own error.
fn decoded_bytes(data_type: i32, dims: &[i64]) -> Option<usize> {
    let size = crate::tensor::DType::from_onnx(data_type).ok()?.size();
    dims.iter()
        .try_fold(size, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
}

/// What a session holds once loaded: its initializers and each packing once.
fn held_bytes(initializers: &HashMap<String, Tensor>, caches: &[NodeCache]) -> usize {
    let mut seen = HashSet::new();
    let mut packed = 0usize;
    for c in caches {
        let mut add = |ptr: usize, bytes: usize| {
            if seen.insert(ptr) {
                packed = packed.saturating_add(bytes);
            }
        };
        if let Some(p) = &c.packed_b {
            add(Arc::as_ptr(p) as usize, p.bytes());
        }
        if let Some(p) = &c.packed_f32 {
            add(Arc::as_ptr(p) as usize, p.bytes());
        }
        if let Some(p) = &c.conv_t {
            add(Arc::as_ptr(p) as usize, p.len() * 4);
        }
        if let Some(p) = &c.winograd {
            add(Arc::as_ptr(p) as usize, p.bytes());
        }
    }
    let weights: usize = initializers.values().map(Tensor::nbytes).sum();
    weights.saturating_add(packed)
}

/// What a run holds against its session's budget: released as values go, and all of it when
/// dropped (the run returned its outputs, failed, or unwound).
struct Held<'b> {
    budget: Option<&'b Budget>,
    bytes: usize,
}

impl Held<'_> {
    fn add(&mut self, bytes: usize) {
        if let Some(b) = self.budget {
            b.add(bytes);
            self.bytes += bytes;
        }
    }

    fn charge(&mut self, bytes: usize, what: impl FnOnce() -> String) -> Result<()> {
        if let Some(b) = self.budget {
            b.charge_with(bytes, what)?;
            self.bytes += bytes;
        }
        Ok(())
    }

    fn release(&mut self, bytes: usize) {
        if let Some(b) = self.budget {
            let bytes = bytes.min(self.bytes);
            b.release(bytes);
            self.bytes -= bytes;
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.release(self.bytes);
    }
}

/// Every node of `model` that `Session::new` would refuse as unsupported
/// (`ops::check_node`), in file order, so a tool can list them all instead
/// of stopping at the first. A node whose domain has no opset import is
/// skipped: that's a model error, not an unsupported op. `ModelInfo::unsupported` is the
/// public form.
#[doc(hidden)]
pub fn unsupported_nodes(model: &ModelProto) -> Vec<TurbonnxError> {
    let Some(graph) = model.graph.as_ref() else {
        return Vec::new();
    };
    graph
        .node
        .iter()
        .filter_map(|node| {
            let opset = resolve_opset(&model.opset_import, &node.domain).ok()?;
            ops::check_node(node, opset).err()
        })
        .collect()
}

/// `Session::run` calls in progress, of every session in this process.
static RUNS: AtomicUsize = AtomicUsize::new(0);

/// Counts one run in `RUNS` until it is dropped, however the run ends.
struct Running;

impl Drop for Running {
    fn drop(&mut self) {
        RUNS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Runs handed to a pool worker so far.
static HANDED_OFF: AtomicU64 = AtomicU64::new(0);

/// Runs so far, of every session in this process, whose nodes ran on a
/// pool worker rather than the caller's thread: the probe tests use to
/// prove the hand-off happened, or did not.
#[doc(hidden)]
pub fn handed_off_runs() -> u64 {
    HANDED_OFF.load(Ordering::Relaxed)
}

impl Session {
    /// Validates `model` and builds a ready-to-run `Session`. Fails as `from_path` describes.
    ///
    /// Hidden: it takes the generated protobuf type, which is not public API (`__private`).
    /// `from_path` is the public way in.
    #[doc(hidden)]
    pub fn new(model: ModelProto) -> Result<Session> {
        Session::with_options(model, SessionOptions::default())
    }

    /// `new`, built as `opts` asks: `new(model)` is
    /// `with_options(model, SessionOptions::default())`.
    ///
    /// A panic inside turbonnx while it loads (an op run by constant folding, say) is returned
    /// as `Err(Model)` naming the panic, as `run` does; see there.
    #[doc(hidden)]
    pub fn with_options(model: ModelProto, opts: SessionOptions) -> Result<Session> {
        catch_panic("loading the model", || {
            Session::build(model, opts, true, &mut false)
        })
    }

    /// Builds a session from `decode()`'s model. A load that folded constants and then went
    /// over the session budget (folding is charged before the packed forms are, so a fold
    /// can take room a packing needs) is dropped whole, and the model is decoded again and
    /// built without folding: the retry starts from nothing held, so it never holds two
    /// loads at once, and a load that succeeds or folds nothing decodes once, as before.
    fn load(decode: impl Fn() -> Result<ModelProto>, opts: SessionOptions) -> Result<Session> {
        let mut folded = false;
        match Session::build(decode()?, opts.clone(), true, &mut folded) {
            Err(TurbonnxError::Budget {
                kind: BudgetKind::Session,
                ..
            }) if folded => Session::build(decode()?, opts, false, &mut folded),
            r => r,
        }
    }

    /// `fold` false leaves out constant folding; `folded` is set once folding has made a
    /// constant.
    fn build(
        mut model: ModelProto,
        opts: SessionOptions,
        fold: bool,
        folded: &mut bool,
    ) -> Result<Session> {
        turbonnx_cpu::isa::check_env().map_err(|e| TurbonnxError::Model(e.to_string()))?;
        let mut graph = model
            .graph
            .take()
            .ok_or_else(|| TurbonnxError::Model("model has no graph".to_string()))?;

        // Resolved here, once per node, rather than deferred to the
        // `node_opset` pass below: a missing opset_import entry for the
        // ONNX domain must fail every node in that domain, not just the
        // ones that happen to use an unsupported op.
        let mut node_opset = Vec::with_capacity(graph.node.len());
        for node in &graph.node {
            let opset = resolve_opset(&model.opset_import, &node.domain)?;
            ops::check_node(node, opset)?;
            node_opset.push(opset);
        }

        let mut known: HashSet<&str> = HashSet::new();
        let sparse_names = graph
            .sparse_initializer
            .iter()
            .filter_map(|s| s.values.as_ref().map(|v| v.name.as_str()));
        for name in graph
            .initializer
            .iter()
            .map(|t| t.name.as_str())
            .chain(sparse_names)
        {
            if !known.insert(name) {
                return Err(TurbonnxError::Model(format!(
                    "initializer '{name}' is defined more than once"
                )));
            }
        }
        known.extend(graph.input.iter().map(|vi| vi.name.as_str()));
        let mut seen_outputs: HashSet<&str> = HashSet::new();
        for node in &graph.node {
            for out in &node.output {
                if out.is_empty() {
                    continue;
                }
                if known.contains(out.as_str()) {
                    return Err(TurbonnxError::Model(format!(
                        "node '{}' output '{out}' redefines a graph input or initializer",
                        node.name
                    )));
                }
                if !seen_outputs.insert(out.as_str()) {
                    return Err(TurbonnxError::Model(format!(
                        "duplicate output name '{out}'"
                    )));
                }
            }
        }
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

        // A cycle in the file is an error before anything is decoded.
        topological_order(&graph)?;

        // Every initializer is charged before any is decoded, so a file whose weights would go
        // over the budget allocates none of them.
        let budget = opts.max_session_bytes.map(Budget::new);
        if let Some(b) = &budget {
            for t in &graph.initializer {
                if let Some(bytes) = decoded_bytes(t.data_type, &t.dims) {
                    b.charge_with(bytes, || format!("initializer '{}'", t.name))?;
                }
            }
            for s in &graph.sparse_initializer {
                if let Some(v) = &s.values
                    && let Some(bytes) = decoded_bytes(v.data_type, &s.dims)
                {
                    b.charge_with(bytes, || format!("sparse initializer '{}'", v.name))?;
                }
            }
        }

        // Decode initializers once, here, instead of on every `run`, one at
        // a time: each raw TensorProto is dropped, and its pages of a
        // mapped model file released, right after its own decode, so the
        // encoded and decoded copies of the weights never coexist.
        // `input_names` reads `initializers`' keys, not these protos.
        let mut initializers = HashMap::with_capacity(graph.initializer.len());
        for t in std::mem::take(&mut graph.initializer) {
            let tensor = Tensor::from_proto(&t)?;
            onnx::release_pages(&t.raw_data);
            initializers.insert(t.name, tensor);
        }
        for sparse in std::mem::take(&mut graph.sparse_initializer) {
            let (name, tensor) = densify_sparse_initializer(&sparse)?;
            for part in sparse.values.iter().chain(sparse.indices.iter()) {
                onnx::release_pages(&part.raw_data);
            }
            initializers.insert(name, tensor);
        }
        onnx::detach_from_file(&mut graph);

        // The optimiser gives every ONNX node one opset; a model that
        // imports "" and "ai.onnx" at different versions is left as it is.
        // ponytail: such a file is hypothetical; give the optimiser
        // per-node opsets if one turns up.
        let onnx_opsets: HashSet<i64> = graph
            .node
            .iter()
            .zip(&node_opset)
            .filter(|(n, _)| ops::is_onnx_domain(&n.domain))
            .map(|(_, &v)| v)
            .collect();
        // Constant folding runs ops: what they allocate is charged as at run time.
        let metered = budget::meter(budget.as_ref());
        let opt_stats = match onnx_opsets.iter().collect::<Vec<_>>()[..] {
            [&opset] => optimize(&mut graph, &mut initializers, opset, fold)?,
            _ => OptStats::default(),
        };
        drop(metered);
        *folded = opt_stats.0.get("const_fold").is_some_and(|&n| n > 0);
        if let Some(b) = &budget {
            let bytes = initializers.values().map(Tensor::nbytes).sum();
            b.resync("the initializers left after optimizing", bytes)?;
        }
        // Internal nodes run at the model's ONNX opset, so any ONNX op
        // they fall back on (FusedConv's Add) behaves as in the file.
        let onnx_opset = onnx_opsets.iter().next().copied().unwrap_or(1);
        let node_opset: Vec<i64> = graph
            .node
            .iter()
            .map(|n| match n.domain.as_str() {
                ops::INTERNAL_DOMAIN => Ok(onnx_opset),
                d => resolve_opset(&model.opset_import, d),
            })
            .collect::<Result<_>>()?;
        let order = topological_order(&graph)?;

        let drop_at = compute_drop_plan(&graph, &order, &initializers);
        let owned_at = compute_owned_plan(&graph, &order, &drop_at);
        // A conv holding Winograd's form (16 values a 3x3 filter) drops its weight (9), and U's
        // first nine planes take W's own buffer, so each grows the session by 7 a filter, packed
        // node by node. The growth may reach 3/10 of the f32 weights, or 4 Mi values when that
        // is more: the largest share whose AuraFace load peak stayed at most 5% under its bar
        // (1.3x the weights + 30 MiB = 353.2 MiB; 335.5 MiB): 330.8-332.6 MiB over 20 fresh
        // loads of this build (0.305 reached 335.5; G1 Task 7b). The convs come in graph
        // order, so the early layers, whose large outputs save the most per packed value, take
        // it first (`ops::winograd_stored`); the rest take im2col.
        // ponytail: graph order stands in for output size; rank by `ops::static_hw` if a model
        // puts its large outputs late.
        // `prefer_speed` lifts the budget only: every other rule of `winograd_stored` holds.
        let winograd = crate::optimize::enabled("winograd")?.then(|| {
            if opts.prefer_speed {
                return usize::MAX;
            }
            let f32_values: usize = initializers
                .values()
                .filter_map(|t| match t {
                    Tensor::F32(a) => Some(a.len()),
                    _ => None,
                })
                .sum();
            (f32_values / 10 * 3).max(4 << 20)
        });
        let caches = prepare_nodes(&graph, &mut initializers, winograd, budget.as_deref())?;
        if let Some(b) = &budget {
            b.resync(
                "the weights and their packed forms",
                held_bytes(&initializers, &caches),
            )?;
        }
        let mut opt_stats = opt_stats;
        opt_stats.0.insert(
            "winograd",
            caches.iter().filter(|c| c.winograd.is_some()).count(),
        );

        Ok(Session {
            graph,
            initializers,
            node_opset,
            caches,
            order,
            drop_at,
            owned_at,
            opt_stats,
            budget,
            arena: Mutex::new(Parked::Empty),
        })
    }

    /// Frees the activation buffers this session keeps between runs.
    ///
    /// Each run keeps its activation buffers of 64 KiB and more in slots,
    /// planned per input shape (at most 4 shapes) as ONNX Runtime's memory
    /// pattern is, so a session holds about one run's large buffers between
    /// runs (at most `TURBONNX_ARENA_BYTES`, 1 GiB by default; `0` keeps
    /// none). Smaller buffers go back to the allocator, which reuses them
    /// itself. The slots are freed when the session is dropped, or now by
    /// `trim`; the next run then learns them afresh. A run in progress keeps
    /// its own.
    ///
    /// What happens to the memory depends on the platform:
    /// - Linux with glibc: when `trim` frees slots that hold memory, it also
    ///   asks glibc to give all the free memory it holds back to the OS
    ///   (`malloc_trim`), so the process RSS falls at once, by the slots and by
    ///   what earlier runs freed (G1 Task 9c, 2-CPU arm64: STT int8 25 MiB
    ///   lower than with the slots freed alone; a `trim` after a run took
    ///   0.1-0.9 ms).
    /// - macOS: the buffers go back to libmalloc, not to the OS, so the RSS
    ///   need not fall. libmalloc keeps freed large regions resident and gives
    ///   them back later, if at all (PP-OCRv6 det: 297-302 MiB right after
    ///   `trim`, 217-297 MiB two seconds later).
    /// - musl and other platforms: the buffers go back to the allocator, which
    ///   decides when the OS gets them.
    ///
    /// Other allocations reuse the freed memory either way. turbonnx never
    /// changes the allocator's settings.
    pub fn trim(&self) {
        let mut p = self.lock_arena();
        let held = match &*p {
            Parked::Idle(a) => a.stats().held,
            _ => return,
        };
        *p = Parked::Empty;
        drop(p);
        // An arena of empty slots freed nothing worth a process-wide trim.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if held > 0 {
            // SAFETY: `malloc_trim` only releases memory glibc holds free; no
            // live block is touched.
            unsafe {
                libc::malloc_trim(0);
            }
        }
        #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
        let _ = held;
    }

    /// What the slots parked in this session have done, `None` when no run
    /// has parked any (none yet, since `trim`, or while a run has them).
    #[doc(hidden)]
    pub fn arena_stats(&self) -> Option<ArenaStats> {
        match &*self.lock_arena() {
            Parked::Idle(a) => Some(a.stats()),
            _ => None,
        }
    }

    /// Takes this session's slots out as a running run does, until the
    /// guard drops: a run meanwhile finds them out.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn hold_slots(&self) -> SlotsHeld<'_> {
        let p = std::mem::replace(&mut *self.lock_arena(), Parked::Busy);
        SlotsHeld(self, p)
    }

    fn lock_arena(&self) -> std::sync::MutexGuard<'_, Parked> {
        lock(&self.arena)
    }

    /// The bytes charged to this session's memory budget right now, `None` without one
    /// (`SessionOptions::max_session_bytes`).
    #[doc(hidden)]
    pub fn budget_used(&self) -> Option<usize> {
        self.budget.as_ref().map(|b| b.used())
    }

    /// What the load-time optimiser rewrote, per pass.
    pub fn opt_stats(&self) -> &OptStats {
        &self.opt_stats
    }

    /// Loads the model at `path` and builds its session, decoding the
    /// weights straight from a read-only mapping of the file one tensor at a
    /// time and releasing each one's pages as it goes, so the load peaks
    /// near 1x the weight bytes (a load that reads the whole file first peaks
    /// near 2x: the file stays in memory until the last weight is
    /// decoded). The mapping is closed before this returns; the session
    /// never reads the file again.
    ///
    /// Fails with `Err(Unsupported{..})` naming the first node (in file
    /// order) whose domain isn't `ai.onnx`, whose op isn't implemented, or
    /// whose attributes ask for something turbonnx doesn't implement,
    /// and with `Err(Model)` when a node reads a value that no input,
    /// initializer, or any node produces, when a node output reuses the
    /// name of another node's output, an initializer or a graph input (the
    /// graph must be SSA, as ORT requires), when two initializers (dense or
    /// sparse) share a name, when the graph has a cycle, or when an
    /// initializer itself fails to decode. A node in
    /// the `turbonnx.internal` domain is refused as `Unsupported`: only the
    /// load-time optimiser, which runs after these checks, may create one.
    /// `TURBONNX_DISABLE_OPT` switches its passes off (see `OptStats`); a
    /// value naming no pass is `Err(Model)`. So is a `TURBONNX_ISA` that is
    /// empty, unknown or of the other arch, with the text of
    /// `turbonnx_cpu::isa::check_env`'s refusal, which names this arch's levels.
    /// The file, and any external data it names, must be readable (`Err(Io)` otherwise) and
    /// a valid ONNX model (`Err(Model)`).
    pub fn from_path(path: &Path) -> Result<Session> {
        Session::from_path_with_options(path, SessionOptions::default())
    }

    /// `from_path`, built as `opts` asks.
    ///
    /// A panic inside turbonnx while it loads (an op run by constant folding, say) is returned
    /// as `Err(Model)` naming the panic, as `run` does; see there.
    pub fn from_path_with_options(path: &Path, opts: SessionOptions) -> Result<Session> {
        catch_panic("loading the model", || {
            Session::load(|| onnx::load_model_mapped(path), opts)
        })
    }

    /// Builds a session from an ONNX model held in memory (`bytes` is the content of a
    /// `.onnx` file), as `opts` asks: `from_path_with_options` for a model that is not in a
    /// file. The session copies what it keeps, so `bytes` may be dropped once this returns.
    /// For a large model prefer `from_path`, which maps the file instead of copying it.
    ///
    /// Fails as `from_path` describes, and with `Err(Model)` when any tensor is stored as
    /// external data: with no file, there is no model directory to read that data from. Load
    /// such a model with `from_path`, or save it with its data inside. A panic inside
    /// turbonnx while it loads is returned as `Err(Model)`, as `run` does; see there.
    pub fn from_bytes(bytes: &[u8], opts: SessionOptions) -> Result<Session> {
        catch_panic("loading the model", || {
            Session::load(|| onnx::decode_model(bytes), opts)
        })
    }

    /// The graph's declared inputs, initializer-backed ones included, in file order.
    pub fn graph_inputs(&self) -> Vec<ValueInfo> {
        self.graph
            .input
            .iter()
            .map(model_info::value_info)
            .collect()
    }

    /// How many nodes hold a prepacked int8 weight, and for how many of them
    /// the session still holds the decoded initializer too: the probe tests
    /// use to prove each weight is held once.
    #[doc(hidden)]
    pub fn prepacked_weights(&self) -> (usize, usize) {
        self.held_packed(|c| c.packed_b.is_some())
    }

    /// `prepacked_weights` for the f32 weights packed for MatMul and Gemm.
    #[doc(hidden)]
    pub fn prepacked_f32_weights(&self) -> (usize, usize) {
        self.held_packed(|c| c.packed_f32.is_some())
    }

    /// `prepacked_weights` for the Conv weights held in Winograd's form.
    #[doc(hidden)]
    pub fn prepacked_winograd_weights(&self) -> (usize, usize) {
        self.held_packed(|c| c.winograd.is_some())
    }

    /// The first output of each node that holds its weight in Winograd's form, in graph order.
    #[doc(hidden)]
    pub fn winograd_outputs(&self) -> Vec<String> {
        let held = self.graph.node.iter().zip(&self.caches);
        held.filter(|(_, c)| c.winograd.is_some())
            .filter_map(|(n, _)| n.output.first().cloned())
            .collect()
    }

    /// The weights held in Winograd's form, by name, each once, with their f32 value count
    /// (`c_out * c_in * 9`), in graph order.
    #[doc(hidden)]
    pub fn winograd_weights(&self) -> Vec<(String, usize)> {
        let mut seen = HashSet::new();
        let held = self.graph.node.iter().zip(&self.caches);
        held.filter_map(|(n, c)| Some((n.input.get(1)?, c.winograd.as_ref()?)))
            .filter(|(w, _)| seen.insert(w.as_str()))
            .map(|(w, u)| (w.clone(), u.c_out() * u.c_in() * 9))
            .collect()
    }

    /// `prepacked_weights` for the ConvTranspose weights transposed at load.
    #[doc(hidden)]
    pub fn prepacked_conv_t_weights(&self) -> (usize, usize) {
        self.held_packed(|c| c.conv_t.is_some())
    }

    /// How many nodes keep their f32 products on the gemm crate
    /// (`NodeCache::gemm_crate`).
    #[doc(hidden)]
    pub fn gemm_crate_nodes(&self) -> usize {
        self.caches.iter().filter(|c| c.gemm_crate).count()
    }

    /// How many distinct packings the nodes hold, int8 and f32: one per
    /// weight and layout however many nodes read it.
    #[doc(hidden)]
    pub fn distinct_packings(&self) -> (usize, usize) {
        let count = |ptrs: Vec<usize>| ptrs.into_iter().collect::<HashSet<_>>().len();
        let int8 = self.caches.iter().filter_map(|c| c.packed_b.as_ref());
        let f32 = self.caches.iter().filter_map(|c| c.packed_f32.as_ref());
        (
            count(int8.map(|p| Arc::as_ptr(p) as usize).collect()),
            count(f32.map(|p| Arc::as_ptr(p) as usize).collect()),
        )
    }

    fn held_packed(&self, which: impl Fn(&NodeCache) -> bool) -> (usize, usize) {
        let packed = self
            .graph
            .node
            .iter()
            .zip(&self.caches)
            .filter(|(_, c)| which(c));
        packed.fold((0, 0), |(n, held), (node, _)| {
            let kept = node
                .input
                .get(1)
                .is_some_and(|w| self.initializers.contains_key(w));
            (n + 1, held + usize::from(kept))
        })
    }

    /// Graph inputs that are not initializers.
    pub fn input_names(&self) -> Vec<String> {
        self.graph
            .input
            .iter()
            .filter(|vi| !self.initializers.contains_key(&vi.name))
            .map(|vi| vi.name.clone())
            .collect()
    }

    /// Runs the graph against `inputs`, returning outputs in graph-output
    /// order. Each intermediate value is dropped after its last consumer
    /// (per the precomputed `drop_at` plan); initializers are never
    /// dropped and are never re-decoded.
    ///
    /// Every feed must name a graph input, at most once (an initializer
    /// that is also listed as a graph input may be fed, overriding it, as
    /// in ORT); every graph input without an initializer must be fed.
    ///
    /// The kernels use rayon's current pool (`RAYON_NUM_THREADS` sizes the
    /// global one); with one thread every node runs on the caller's thread
    /// alone. With more than one, a run started from outside the pool while
    /// no other run (of any session) is in progress runs its nodes on one of
    /// the pool's workers while the caller waits: each kernel's parallel
    /// region then starts inside the pool, which saves its hand-off from
    /// the caller. Runs that overlap another run, and runs called from a
    /// pool worker, run their nodes on the calling thread, so concurrent
    /// callers share the pool kernel by kernel: a caller waits at most for
    /// another's kernel, not its whole run (one narrow race aside: a run
    /// that starts in the instant between a lone run's hand-off and a
    /// worker taking it). The outputs are the same bits either way.
    ///
    /// `Session` is `Sync`: any number of threads may call `run` on one
    /// session, or on several, at once.
    ///
    /// A panic inside an op (a bug, which a hostile model might reach), on this thread or on a
    /// pool worker, is returned as `Err(Model)` naming the panic, and the session stays
    /// usable: the run's activation slots are freed (the next run makes new ones) and what it
    /// held against the memory budget is released. The panic message still goes to the panic
    /// hook (stderr by default). A build with `panic = "abort"` has no such boundary: the
    /// panic ends the process.
    pub fn run(&self, inputs: NamedTensors) -> Result<NamedTensors> {
        self.run_inner(inputs, None)
    }

    /// `run`, plus one `NodeTiming` per executed node, in execution order.
    /// Each timing covers only that node's kernel, not the value-map inserts
    /// and evictions around it.
    pub fn run_profiled(&self, inputs: NamedTensors) -> Result<(NamedTensors, Vec<NodeTiming>)> {
        let mut timings = Vec::with_capacity(self.order.len());
        let outputs = self.run_inner(inputs, Some(&mut timings))?;
        Ok((outputs, timings))
    }

    fn run_inner(
        &self,
        inputs: NamedTensors,
        timings: Option<&mut Vec<NodeTiming>>,
    ) -> Result<NamedTensors> {
        catch_panic("the run", || self.run_unguarded(inputs, timings))
    }

    fn run_unguarded(
        &self,
        inputs: NamedTensors,
        timings: Option<&mut Vec<NodeTiming>>,
    ) -> Result<NamedTensors> {
        let mut values: HashMap<String, Tensor> = HashMap::new();
        for (name, tensor) in inputs {
            if !self.graph.input.iter().any(|vi| vi.name == name) {
                return Err(TurbonnxError::Model(format!("invalid input name: {name}")));
            }
            if values.contains_key(&name) {
                return Err(TurbonnxError::Model(format!(
                    "input '{name}' is fed more than once"
                )));
            }
            values.insert(name, tensor);
        }
        for name in self.input_names() {
            if !values.contains_key(&name) {
                return Err(TurbonnxError::Model(format!("missing input: {name}")));
            }
        }
        // A lone run from outside the pool runs its nodes on a pool worker,
        // so each kernel's parallel region starts and ends inside the pool:
        // no hand-off from this thread and back per region, which cost each
        // region 10-30 us. Not when another run is in progress: a worker
        // waiting inside one run may pick up a handed-off run whole, and the
        // first run would then wait for all of the second (measured: p95 up
        // to 3x with 4 callers). Overlapping runs, one thread, or a caller
        // already on a worker run the nodes right here. Where the nodes run
        // never changes how a kernel splits its work, so never a bit.
        // ponytail: a run that starts just after a handed-off run is queued
        // but before a worker takes it can still be overtaken by it once.
        let lone = RUNS.fetch_add(1, Ordering::AcqRel) == 0;
        let _running = Running;
        if lone && rayon::current_num_threads() > 1 && rayon::current_thread_index().is_none() {
            HANDED_OFF.fetch_add(1, Ordering::Relaxed);
            let (outputs, [direct, winograd]) =
                rayon::scope(|_| ops::counting_direct(|| self.run_nodes(values, timings)));
            ops::add_direct(direct);
            ops::add_winograd(winograd);
            return outputs;
        }
        self.run_nodes(values, timings)
    }

    /// `run_inner` after the feeds are checked: every node in order, with
    /// the session's slots installed on this thread, or none (plain
    /// allocation) while another run has them.
    fn run_nodes(
        &self,
        values: HashMap<String, Tensor>,
        timings: Option<&mut Vec<NodeTiming>>,
    ) -> Result<NamedTensors> {
        let cap = arena::arena_cap();
        if cap == 0 {
            // Off: no slots at all, so every allocation is plain.
            return self.run_nodes_in(values, timings);
        }
        let Some((mut mine, mut unbusy)) = take_slots(&self.arena, cap) else {
            // Another run has the slots. None installed here, so a run nested
            // on a worker inside one with slots does not take from them.
            return arena::scoped(None, || self.run_nodes_in(values, timings)).0;
        };
        let key = self
            .graph
            .input
            .iter()
            .filter_map(|vi| values.get(&vi.name))
            .map(|t| (t.dtype().onnx_code(), t.shape().to_vec()))
            .collect();
        mine.begin_run(key);
        let (outputs, mut mine) = arena::scoped(Some(mine), || self.run_nodes_in(values, timings));
        if let Some(mine) = &mut mine {
            mine.end_run(outputs.is_ok());
        }
        unbusy.park(mine);
        outputs
    }

    /// Every node in order. On an error, the values still live go back to
    /// their slots before it is returned.
    fn run_nodes_in(
        &self,
        mut values: HashMap<String, Tensor>,
        timings: Option<&mut Vec<NodeTiming>>,
    ) -> Result<NamedTensors> {
        let r = self.run_nodes_with(&mut values, timings);
        if r.is_err() {
            for (_, t) in values.drain() {
                arena::recycle(t);
            }
        }
        r
    }

    fn run_nodes_with(
        &self,
        values: &mut HashMap<String, Tensor>,
        mut timings: Option<&mut Vec<NodeTiming>>,
    ) -> Result<NamedTensors> {
        arena::note_inputs(values.values());
        let _shared = ops::SharedAScope::enter();
        let _metered = budget::meter(self.budget.as_ref());
        let mut held = Held {
            budget: self.budget.as_deref(),
            bytes: 0,
        };
        held.add(values.values().map(Tensor::nbytes).sum());
        for (pos, &idx) in self.order.iter().enumerate() {
            let node_proto = &self.graph.node[idx];
            let node = Node {
                op_type: node_proto.op_type.as_str(),
                opset: self.node_opset[idx],
                proto: node_proto,
                cache: &self.caches[idx],
            };
            // This node is the last reader of these: move them in. Most
            // nodes take none, and then no `moved` is allocated.
            let mut moved: Vec<Option<Tensor>> = Vec::new();
            let mut moved_bytes = 0;
            if !self.owned_at[pos].is_empty() {
                moved.resize_with(node_proto.input.len(), || None);
                for &i in &self.owned_at[pos] {
                    moved[i] = values.remove(&node_proto.input[i]);
                    moved_bytes += moved[i].as_ref().map_or(0, Tensor::nbytes);
                }
            }
            let ins: Vec<Option<Cow<'_, Tensor>>> = node_proto
                .input
                .iter()
                .enumerate()
                .map(|(i, name)| match moved.get_mut(i).and_then(Option::take) {
                    Some(t) => Some(Cow::Owned(t)),
                    None if name.is_empty() => None,
                    None => values
                        .get(name)
                        .or_else(|| self.initializers.get(name))
                        .map(Cow::Borrowed),
                })
                .collect();

            arena::before_node(pos);
            let outputs = match timings.as_deref_mut() {
                None => ops::run_op(&node, ins)?,
                Some(timings) => {
                    let start = Instant::now();
                    let outputs = ops::run_op(&node, ins)?;
                    let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    timings.push(NodeTiming {
                        op_type: node_proto.op_type.clone(),
                        node_name: node_proto.name.clone(),
                        nanos,
                    });
                    outputs
                }
            };

            // What the op charged as it ran gives way to what it returned.
            budget::settle();
            held.release(moved_bytes);
            held.charge(outputs.iter().map(Tensor::nbytes).sum(), || {
                format!("{} node '{}'", node_proto.op_type, node_proto.name)
            })?;

            arena::note_outputs(&outputs);
            for (name, tensor) in node_proto.output.iter().zip(outputs) {
                if !name.is_empty() {
                    values.insert(name.clone(), tensor);
                }
            }

            for name in &self.drop_at[pos] {
                if let Some(t) = values.remove(name) {
                    held.release(t.nbytes());
                    arena::recycle(t);
                }
            }
        }

        let mut result = Vec::with_capacity(self.graph.output.len());
        for out in &self.graph.output {
            // A graph output listed twice gets the first one's value again.
            let earlier = || result.iter().find(|(n, _)| *n == out.name).map(|(_, t)| t);
            let tensor = match values.remove(&out.name) {
                Some(t) => arena::fit(t),
                None => earlier()
                    .or_else(|| self.initializers.get(&out.name))
                    .cloned()
                    .ok_or_else(|| {
                        TurbonnxError::Model(format!(
                            "graph output '{}' was never produced",
                            out.name
                        ))
                    })?,
            };
            result.push((out.name.clone(), tensor));
        }
        Ok(result)
    }
}

/// `f()`, with a panic inside it returned as `Err(Model)`. What `f` had taken is put back as
/// it unwinds: the slots go back as `Parked::Empty` (`Unbusy`), the thread's arena and budget
/// meter as they were (`arena::scoped`, `budget::Metered`), the budget's charge (`Held`).
fn catch_panic<T>(during: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic with no message".to_string());
        Err(TurbonnxError::Model(format!("{during} panicked: {msg}")))
    })
}

/// Kahn's algorithm with a min-heap on file position: of the nodes ready
/// at each step, the earliest in the file runs first, so an already-sorted
/// ONNX file (the common case) keeps its own order. O((n + edges) log n).
/// Every input has already been checked against `known` and outputs are
/// SSA, so failing to place every node here means a cycle, not a dangling
/// reference.
pub(crate) fn topological_order(graph: &GraphProto) -> Result<Vec<usize>> {
    let n = graph.node.len();
    let mut producer: HashMap<&str, usize> = HashMap::new();
    for (i, node) in graph.node.iter().enumerate() {
        for out in node.output.iter().filter(|o| !o.is_empty()) {
            producer.insert(out.as_str(), i);
        }
    }

    let mut in_degree = vec![0usize; n];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in graph.node.iter().enumerate() {
        for name in &node.input {
            if let Some(&p) = producer.get(name.as_str()) {
                in_degree[i] += 1;
                consumers[p].push(i);
            }
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> =
        (0..n).filter(|&i| in_degree[i] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &c in &consumers[i] {
            in_degree[c] -= 1;
            if in_degree[c] == 0 {
                ready.push(Reverse(c));
            }
        }
    }

    if order.len() != n {
        return Err(TurbonnxError::Model(
            "graph has a cycle: topological sort could not complete".to_string(),
        ));
    }
    Ok(order)
}

/// Builds each node's cache, and drops each initializer every reader of
/// which now holds it prepacked, so the weight is held once. One that is
/// also a graph input or output, or that some reader takes as is, stays.
/// Drops go one weight at a time, so the decoded and packed copies of all
/// the weights never coexist.
fn prepare_nodes(
    graph: &GraphProto,
    initializers: &mut HashMap<String, Tensor>,
    winograd: Option<usize>,
    budget: Option<&Budget>,
) -> Result<Vec<NodeCache>> {
    let in_graph_io = |name: &str| {
        graph.input.iter().any(|vi| vi.name == name)
            || graph.output.iter().any(|vi| vi.name == name)
    };
    // Per initializer: readers not yet prepared, and whether every
    // prepared one holds it packed.
    let mut readers: HashMap<&str, (usize, bool)> = HashMap::new();
    for name in graph.node.iter().flat_map(|node| &node.input) {
        if initializers.contains_key(name) {
            readers.entry(name).or_insert((0, true)).0 += 1;
        }
    }
    let feeds_dql = feeds_dynamic_quantize(graph);
    let is_dqmm =
        |n: &NodeProto| n.domain == ops::INTERNAL_DOMAIN && n.op_type == "DynamicQuantizeMatMul";
    let mut quantised: HashMap<&str, usize> = HashMap::new();
    for n in graph.node.iter().filter(|n| is_dqmm(n)) {
        if let Some(x) = n.input.first() {
            *quantised.entry(x).or_default() += 1;
        }
    }
    // A value fed by name replaces its initializer, so only an initializer that is not also a
    // graph input is fixed enough to prepare for.
    let fed = |name: &str| graph.input.iter().any(|vi| vi.name == name);
    let stored = match winograd {
        Some(budget) => {
            let fixed = |name: &str| (!fed(name)).then(|| initializers.get(name)).flatten();
            let hw = ops::static_hw(graph, &topological_order(graph)?, fixed);
            Some(ops::winograd_stored(graph, fixed, &feeds_dql, &hw, budget))
        }
        None => None,
    };
    let mut packings = ops::Packings::default();
    let mut caches = Vec::with_capacity(graph.node.len());
    let mut charged: HashSet<&str> = HashSet::new();
    for (node, &feeds) in graph.node.iter().zip(&feeds_dql) {
        // Input 1's initializer, when this node is its last reader, every
        // earlier one held it packed, and the session may drop it: the
        // node's packing may take its buffer.
        let weight = node.input.get(1).map(String::as_str);
        let owned = weight
            .filter(|&w| readers.get(w) == Some(&(1, true)) && !in_graph_io(w))
            .and_then(|w| initializers.remove(w));
        // The first reader of a weight held in Winograd's form packs U: 16 values a 3x3
        // filter, of which the first 9 are W's own buffer when this node owns W.
        if let (Some(b), Some(held), Some(w)) = (budget, stored.as_ref(), weight)
            && held.contains(w)
            && charged.insert(w)
        {
            let w_bytes = owned.as_ref().or_else(|| initializers.get(w));
            let w_bytes = w_bytes.map_or(0, Tensor::nbytes);
            let grows = w_bytes / 9 * if owned.is_some() { 7 } else { 16 };
            b.charge_with(grows, || format!("the Winograd form of weight '{w}'"))?;
        }
        let fixed = |name: &str| (!fed(name)).then(|| initializers.get(name)).flatten();
        let (mut cache, back) =
            ops::node_cache(node, fixed, feeds, stored.as_ref(), &mut packings, owned);
        cache.reaches_quantize = feeds
            && match node.op_type.as_str() {
                "Softmax" | "Erf" => ops::is_onnx_domain(&node.domain),
                "Gelu" => node.domain == ops::INTERNAL_DOMAIN,
                _ => false,
            };
        if is_dqmm(node) {
            cache.a_readers = node.input.first().map_or(0, |x| quantised[x.as_str()]);
        }
        if let (Some(w), Some(t)) = (weight, back) {
            initializers.insert(w.to_string(), t);
        }
        // Only an op that never reads a weight it holds packed may let the
        // weight go.
        if cache.holds_packed() && !ops::reads_weight_only_packed(node) {
            return Err(TurbonnxError::Model(format!(
                "node '{}' ({}) holds a packed weight but is not listed as running from it alone",
                node.name, node.op_type
            )));
        }
        for (i, name) in node.input.iter().enumerate() {
            let Some((left, packed)) = readers.get_mut(name.as_str()) else {
                continue;
            };
            *left -= 1;
            *packed &= i == 1 && cache.holds_packed();
            if *left == 0 && *packed && !in_graph_io(name) {
                initializers.remove(name);
            }
        }
        caches.push(cache);
    }
    Ok(caches)
}

/// Per node, whether a dynamic quantize (`DynamicQuantizeLinear`, or the
/// optimiser's `DynamicQuantizeMatMul` built from one) reads what it
/// computes, directly or through other nodes: with a constant weight, such
/// a MatMul, Gemm or ConvTranspose is `NodeCache::gemm_crate`, such a Conv
/// takes no Winograd, a Softmax keeps its libm arithmetic and an Erf MLAS's
/// scalar-loop arithmetic (`NodeCache::reaches_quantize`), at load and when
/// constant folding runs it.
///
/// ponytail: every ancestor, not only the nearest weight layer on each path.
/// O2 Task 8e kept 7 of stt_int8's 8 convs on the gemm crate and its argmax
/// failed with the optimiser off; only the whole set passed both ways (the
/// convs left the gemm crate in G1 Task 9c, for bits that do not follow the
/// host). An f32 backbone under one int8 head loses own-SGEMM speed, not
/// bits; `docs/bench/o2.md` "Scope choices" has the measurement.
pub(crate) fn feeds_dynamic_quantize(graph: &GraphProto) -> Vec<bool> {
    let producer: HashMap<&str, usize> = graph
        .node
        .iter()
        .enumerate()
        .flat_map(|(i, node)| node.output.iter().map(move |o| (o.as_str(), i)))
        .collect();
    let mut upstream = vec![false; graph.node.len()];
    let mut stack: Vec<usize> = graph
        .node
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            matches!(
                (n.domain.as_str(), n.op_type.as_str()),
                ("" | "ai.onnx", "DynamicQuantizeLinear")
                    | (ops::INTERNAL_DOMAIN, "DynamicQuantizeMatMul")
            )
        })
        .map(|(i, _)| i)
        .collect();
    while let Some(i) = stack.pop() {
        for input in &graph.node[i].input {
            if let Some(&p) = producer.get(input.as_str())
                && !upstream[p]
            {
                upstream[p] = true;
                stack.push(p);
            }
        }
    }
    upstream
}

/// Precomputes, for each position in `order`, the non-output,
/// non-initializer value names to evict right after that node runs:
/// each such value's *last* consumer position, or (if it has no consumer
/// at all) the position that produced it. Graph outputs are never
/// scheduled here -- `run` gathers them from the live map once the loop
/// ends, then returns.
fn compute_drop_plan(
    graph: &GraphProto,
    order: &[usize],
    initializers: &HashMap<String, Tensor>,
) -> Vec<Vec<String>> {
    let output_names: HashSet<&str> = graph.output.iter().map(|o| o.name.as_str()).collect();
    let is_droppable = |name: &str| {
        !name.is_empty() && !output_names.contains(name) && !initializers.contains_key(name)
    };

    let mut last_use: HashMap<&str, usize> = HashMap::new();
    for (pos, &idx) in order.iter().enumerate() {
        for name in &graph.node[idx].input {
            if is_droppable(name) {
                last_use.insert(name.as_str(), pos);
            }
        }
    }

    let mut drop_at: Vec<Vec<String>> = vec![Vec::new(); order.len()];
    for (&name, &pos) in &last_use {
        drop_at[pos].push(name.to_string());
    }

    // A value with no consumer at all (dead, but still produced) is never
    // in `last_use`; drop it right after its own production instead.
    for (pos, &idx) in order.iter().enumerate() {
        for name in &graph.node[idx].output {
            if is_droppable(name) && !last_use.contains_key(name.as_str()) {
                drop_at[pos].push(name.clone());
            }
        }
    }

    drop_at
}

/// For each position in `order`, the input indices its node may take by
/// value: a value it is the last reader of (so it is in `drop_at[pos]`,
/// which never holds an initializer or a graph output) and that it lists
/// exactly once -- `Add(x, x)` must see `x` twice, so it borrows both.
fn compute_owned_plan(
    graph: &GraphProto,
    order: &[usize],
    drop_at: &[Vec<String>],
) -> Vec<Vec<usize>> {
    order
        .iter()
        .zip(drop_at)
        .map(|(&idx, drops)| {
            let inputs = &graph.node[idx].input;
            (0..inputs.len())
                .filter(|&i| {
                    drops.contains(&inputs[i])
                        && inputs.iter().filter(|n| **n == inputs[i]).count() == 1
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{NodeProto, TensorProto, ValueInfoProto};
    use ndarray::{ArrayD, IxDyn};

    fn value_info(name: &str) -> ValueInfoProto {
        ValueInfoProto {
            name: name.to_string(),
            ..Default::default()
        }
    }

    fn identity(input: &str, output: &str) -> NodeProto {
        NodeProto {
            input: vec![input.to_string()],
            output: vec![output.to_string()],
            op_type: "Identity".to_string(),
            ..Default::default()
        }
    }

    fn sorted(mut v: Vec<String>) -> Vec<String> {
        v.sort();
        v
    }

    /// `x` is consumed twice (by the `t` and `dead` branches), `t` is
    /// consumed once (by `y`), `dead` is produced but never consumed, and
    /// `y` is the sole graph output.
    fn chain_with_a_dead_branch() -> GraphProto {
        GraphProto {
            node: vec![
                identity("x", "t"),
                identity("x", "dead"),
                identity("t", "y"),
            ],
            input: vec![value_info("x")],
            output: vec![value_info("y")],
            ..Default::default()
        }
    }

    #[test]
    fn drop_plan_evicts_each_value_right_after_its_last_use() {
        let graph = chain_with_a_dead_branch();
        let order = topological_order(&graph).expect("no cycle");
        let drop_at = compute_drop_plan(&graph, &order, &HashMap::new());

        assert_eq!(drop_at.len(), 3);
        // pos 0: Identity(x) -> t. `x` is read again at pos 1, so it must
        // not be dropped yet.
        assert_eq!(sorted(drop_at[0].clone()), Vec::<String>::new());
        // pos 1: Identity(x) -> dead. This is `x`'s last use, and `dead`
        // has no consumer at all -- both drop here.
        assert_eq!(
            sorted(drop_at[1].clone()),
            sorted(vec!["dead".to_string(), "x".to_string()])
        );
        // pos 2: Identity(t) -> y. `t`'s last (only) use; `y` is the graph
        // output and must never be scheduled for eviction.
        assert_eq!(drop_at[2], vec!["t".to_string()]);
    }

    #[test]
    fn drop_plan_never_evicts_an_initializer() {
        // `w` only needs to be structurally available for
        // `topological_order` (a graph input serves that here); the
        // `initializers` map passed to `compute_drop_plan` below is what
        // actually drives the "never evict" behavior under test.
        let graph = GraphProto {
            node: vec![identity("w", "y")],
            input: vec![value_info("w")],
            output: vec![value_info("y")],
            ..Default::default()
        };
        let order = topological_order(&graph).expect("no cycle");
        let mut initializers = HashMap::new();
        initializers.insert(
            "w".to_string(),
            Tensor::F32(ArrayD::from_elem(IxDyn(&[]), 1.0)),
        );

        let drop_at = compute_drop_plan(&graph, &order, &initializers);

        assert_eq!(drop_at, vec![Vec::<String>::new()]);
    }

    #[test]
    fn initializers_are_decoded_once_and_the_raw_bytes_are_freed() {
        let tensor_proto = TensorProto {
            name: "w".to_string(),
            dims: vec![],
            data_type: 1, // FLOAT
            float_data: vec![2.5],
            ..Default::default()
        };
        // Add(w, x), not Identity(w): a node reading only constants folds
        // away at load, taking the initializer with it.
        let graph = GraphProto {
            node: vec![NodeProto {
                op_type: "Add".to_string(),
                input: vec!["w".to_string(), "x".to_string()],
                ..identity("w", "y")
            }],
            initializer: vec![tensor_proto],
            input: vec![value_info("x")],
            output: vec![value_info("y")],
            ..Default::default()
        };
        let model = ModelProto {
            ir_version: 10,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 14,
            }],
            graph: Some(graph),
            ..Default::default()
        };

        let session = Session::new(model).expect("Identity with an initializer is supported");

        match session.initializers.get("w") {
            Some(Tensor::F32(arr)) => {
                assert_eq!(arr.iter().next().copied(), Some(2.5));
            }
            other => panic!("expected a decoded F32 initializer, got {other:?}"),
        }
        assert!(
            session.graph.initializer.is_empty(),
            "the raw TensorProto should be freed once decoded"
        );
    }

    /// `Session::load` decodes again only after a load that folded: a load that succeeds, or
    /// goes over its budget with nothing folded, decodes the model once.
    #[test]
    fn a_load_decodes_again_only_after_folding() {
        // Add(w, x): nothing folds, and w's 4 KiB go over a 1 KiB budget.
        let w = TensorProto {
            name: "w".to_string(),
            dims: vec![1024],
            data_type: 1, // FLOAT
            float_data: vec![1.0; 1024],
            ..Default::default()
        };
        let graph = GraphProto {
            node: vec![NodeProto {
                op_type: "Add".to_string(),
                input: vec!["w".to_string(), "x".to_string()],
                ..identity("w", "y")
            }],
            initializer: vec![w],
            input: vec![value_info("x")],
            output: vec![value_info("y")],
            ..Default::default()
        };
        let model = ModelProto {
            ir_version: 10,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 14,
            }],
            graph: Some(graph),
            ..Default::default()
        };
        let decodes = std::cell::Cell::new(0);
        let decode = || {
            decodes.set(decodes.get() + 1);
            Ok(model.clone())
        };
        let roomy = SessionOptions::default().max_session_bytes(Some(1 << 20));
        Session::load(decode, roomy).expect("4 KiB fit 1 MiB");
        assert_eq!(decodes.replace(0), 1, "a load that fits");
        let tight = SessionOptions::default().max_session_bytes(Some(1 << 10));
        let err = Session::load(decode, tight).expect_err("4 KiB over 1 KiB");
        assert!(matches!(err, TurbonnxError::Budget { .. }), "{err:?}");
        assert_eq!(decodes.get(), 1, "a load over budget with nothing folded");
    }

    #[test]
    fn resolve_opset_prefers_exact_domain_spelling_over_equivalence() {
        // Both spellings of the ONNX domain are present, at different
        // versions. A node spelled "" must resolve to the "" entry (9),
        // and a node spelled "ai.onnx" must resolve to the "ai.onnx" entry
        // (13) -- not whichever of the two comes first in the list.
        let imports = vec![
            OperatorSetIdProto {
                domain: String::new(),
                version: 9,
            },
            OperatorSetIdProto {
                domain: "ai.onnx".to_string(),
                version: 13,
            },
        ];
        assert_eq!(resolve_opset(&imports, "").unwrap(), 9);
        assert_eq!(resolve_opset(&imports, "ai.onnx").unwrap(), 13);
    }

    #[test]
    fn resolve_opset_missing_empty_domain_names_ai_onnx_default() {
        // No opset_import entry at all; the node's domain is the empty
        // string (ONNX's "default domain" spelling). The error must name
        // it as such, not just echo the unhelpful empty string back.
        let err = resolve_opset(&[], "").expect_err("a missing ONNX opset_import must error");
        match err {
            TurbonnxError::Model(msg) => assert!(
                msg.contains("ai.onnx (default domain)"),
                "expected the error to name the default domain, got: {msg}"
            ),
            other => panic!("expected Model, got {other:?}"),
        }
    }

    /// Run A parks its slots and run B takes them before A's guard drops.
    /// The drop must leave B's `Busy`, so a run C meanwhile allocates
    /// plainly instead of building a second set of slots.
    #[test]
    fn a_parked_runs_guard_leaves_the_next_runs_busy() {
        let slots = Mutex::new(Parked::Empty);
        let (a_slots, mut a) = take_slots(&slots, 1 << 20).expect("A takes the slots");
        a.park(Some(a_slots));
        let (b_slots, mut b) = take_slots(&slots, 1 << 20).expect("B takes A's slots");
        drop(a);
        assert!(
            matches!(*lock(&slots), Parked::Busy),
            "A's guard undid B's Busy"
        );
        assert!(
            take_slots(&slots, 1 << 20).is_none(),
            "C got slots while B has them"
        );
        b.park(Some(b_slots));
        assert!(matches!(*lock(&slots), Parked::Idle(_)));
    }

    /// A run that unwinds holding the slots leaves `Empty`, not `Busy`.
    #[test]
    fn an_unwound_runs_guard_frees_the_slots() {
        let slots = Mutex::new(Parked::Empty);
        let (_mine, guard) = take_slots(&slots, 1 << 20).expect("takes the slots");
        drop(guard);
        assert!(matches!(*lock(&slots), Parked::Empty));
    }
}
