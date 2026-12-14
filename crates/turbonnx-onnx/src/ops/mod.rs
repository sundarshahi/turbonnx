//! Op dispatch: `Node` pairs a `NodeProto` with its resolved opset, and
//! `run_op` matches on `op_type` to call the implementation.

pub(crate) mod arena;
pub(crate) mod budget;
mod cast;
mod conv;
pub(crate) mod elementwise;
mod fused;
mod fused_conv;
mod layer_norm;
mod matmul;
mod quant;
mod reduce;
pub(crate) mod resize;
mod shape;
mod softmax;
mod topk;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::error::{Result, TurbonnxError};
use crate::onnx::{AttributeProto, NodeProto};
use crate::tensor::Tensor;
use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{BinOp, PackedB, PackedF32, WinogradWeights};

#[doc(hidden)]
pub use arena::{ARENA_BYTES_ENV, ArenaStats, DEFAULT_ARENA_CAP};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use arena::{arena_calls, set_arena_poison};
pub use budget::MAX_SESSION_BYTES_ENV;
pub(crate) use conv::per_channel;
pub(crate) use fused::SharedAScope;
#[doc(hidden)]
pub use fused::i32_intermediates;

/// Per-node data `Session::new` prepares once, so `run` doesn't redo it.
#[derive(Debug, Default)]
pub(crate) struct NodeCache {
    /// MatMulInteger's B or ConvInteger's W, packed for the int8 GEMM;
    /// shared by every node that reads the weight the same way (`Packings`).
    pub(crate) packed_b: Option<Arc<PackedB>>,
    /// MatMul's or Gemm's constant f32 B, packed for `turbonnx_cpu::Sgemm`;
    /// shared as `packed_b` is.
    pub(crate) packed_f32: Option<Arc<PackedF32>>,
    /// The shape of the weight `packed_b` or `conv_t` holds, so the node can
    /// run once the session has dropped the weight itself.
    pub(crate) weight_shape: Vec<usize>,
    /// A ConvTranspose's constant f32 W, each group's `W^T` as the run's GEMM
    /// reads it (`conv_transpose::pack_conv_transpose_w`), transposed once at
    /// load; shared as `packed_b` is. The session then drops W, so one copy is held.
    pub(crate) conv_t: Option<Arc<Vec<f32>>>,
    /// The node's f32 products run on the gemm crate, never `Sgemm`: a MatMul,
    /// Gemm or ConvTranspose layer with a constant weight (input 1) whose
    /// output a dynamic quantize reads, directly or through other nodes
    /// (`Session::new`). The quantize's rounding turns last-bit differences
    /// into whole levels, so such a node keeps the summation order it had
    /// before Task 8e. A Conv or FusedConv never is: the gemm crate sizes its
    /// blocks from the host's caches, so its bits, and stt_int8's argmax, moved
    /// with the host (G1 Task 9c: 0.9799 on a glibc VM, 1.0000 on macOS); on
    /// `Sgemm` stt_int8's logits are the same bits on every host.
    pub(crate) gemm_crate: bool,
    /// A DynamicQuantizeMatMul's count of DynamicQuantizeMatMuls (itself
    /// included) quantising the same input: from 2 they quantise and pack it
    /// once per run (`fused::shared_a`).
    pub(crate) a_readers: usize,
    /// A Softmax, Erf or fused Gelu whose output a dynamic quantize reads,
    /// directly or through other nodes (`Session::new`, the `gemm_crate`
    /// mask). Such a Softmax runs the guarded Softmax (a left-to-right sum,
    /// and turbonnx's correctly rounded exp since G2-R5), never MLAS's; such
    /// an Erf or Gelu keeps MLAS's scalar-loop erf (`erf_in_place`), not the
    /// fused vector body every other one runs (G2-R4). On stt_int8 and
    /// rfdetr_nano_int8 every Softmax reaches one through its attention MatMul;
    /// with MLAS's bits there, stt_int8's argmax fell to 0.9933 with the
    /// optimiser off and rfdetr_nano_int8's min IoU to 0.9641 (G1 Task 6).
    /// Constant folding sets it the same way (`optimize::fold::const_fold`).
    pub(crate) reaches_quantize: bool,
    /// A Conv's or FusedConv's constant 3x3 weight in Winograd's form, when the node's static
    /// attributes and weight fit its class (G-R13: `conv::winograd_fits`), the node is not
    /// `gemm_crate`, the target is aarch64, `TURBONNX_DISABLE_OPT` does not name `winograd`
    /// and `winograd_stored` holds it (its output's static size and the session's budget).
    /// The node runs from U at every output size and the session drops W (one copy,
    /// `holds_packed`); U's first nine planes are W's own buffer where the node was W's last
    /// reader. Nodes sharing the weight share one packing, charged once.
    pub(crate) winograd: Option<Arc<WinogradWeights>>,
}

impl NodeCache {
    /// Whether the node holds its input 1 packed, int8 or f32.
    pub(crate) fn holds_packed(&self) -> bool {
        self.packed_b.is_some()
            || self.packed_f32.is_some()
            || self.conv_t.is_some()
            || self.winograd.is_some()
    }
}

/// The cache of a node run outside a `Session` (`Node::new`).
static EMPTY_CACHE: NodeCache = NodeCache {
    packed_b: None,
    packed_f32: None,
    weight_shape: Vec::new(),
    conv_t: None,
    gemm_crate: false,
    a_readers: 0,
    reaches_quantize: false,
    winograd: None,
};

/// The weights one `Session::new` has packed so far, by initializer name and
/// the layout packed for, so a weight several nodes read is packed and held
/// once.
#[derive(Default)]
pub(crate) struct Packings {
    /// By (name, transposed).
    f32: HashMap<(String, bool), Arc<PackedF32>>,
    /// By (name, ConvInteger's group, or `None` for the MatMul family).
    int8: HashMap<(String, Option<i64>), Arc<PackedB>>,
    /// By name.
    winograd: HashMap<String, Arc<WinogradWeights>>,
    /// By (name, ConvTranspose's group).
    conv_t: HashMap<(String, i64), Arc<Vec<f32>>>,
}

/// The packing under `key`, made by `pack` the first time it is asked for.
fn shared<K: Eq + Hash, T>(
    made: &mut HashMap<K, Arc<T>>,
    key: K,
    pack: impl FnOnce() -> Option<T>,
) -> Option<Arc<T>> {
    if let Some(p) = made.get(&key) {
        return Some(Arc::clone(p));
    }
    let p = Arc::new(pack()?);
    made.insert(key, Arc::clone(&p));
    Some(p)
}

/// What `Session::new` prepares for `proto`. `fixed(name)` is the value an
/// input always has -- an initializer no feed can replace -- or `None`.
/// `feeds_quantize`: a dynamic quantize reads what the node computes; with a
/// constant weight that makes a Conv, ConvTranspose, MatMul, Gemm or
/// FusedConv `NodeCache::gemm_crate`. `owned` is input
/// 1's initializer when this node is its last reader and the session may
/// drop it: a packing may then take its buffer. Whatever is not taken comes
/// back. `winograd`: `None` when Winograd is off, else the weights the session holds in
/// Winograd's form (`winograd_stored`); a node that reads one of them packs it, in W's own
/// buffer when it is W's last reader (`owned`), or shares its packing (`NodeCache::winograd`).
pub(crate) fn node_cache<'t>(
    proto: &NodeProto,
    fixed: impl Fn(&str) -> Option<&'t Tensor>,
    feeds_quantize: bool,
    winograd: Option<&HashSet<String>>,
    packings: &mut Packings,
    mut owned: Option<Tensor>,
) -> (NodeCache, Option<Tensor>) {
    #[cfg(feature = "test-hooks")]
    panic_hook::maybe_panic(&format!("prepare:{}", proto.name));
    let Some(name) = proto.input.get(1) else {
        return (NodeCache::default(), owned);
    };
    let internal = proto.domain == INTERNAL_DOMAIN;
    let onnx = is_onnx_domain(&proto.domain);
    // Only the ops whose f32 products `matmul::own_sgemm` places carry it.
    let sgemm_op = match proto.op_type.as_str() {
        "Conv" | "ConvTranspose" | "MatMul" | "Gemm" => onnx,
        "FusedConv" | "MatMulBias" => internal,
        _ => false,
    };
    let conv = matches!(proto.op_type.as_str(), "Conv" | "FusedConv");
    let gemm_crate = feeds_quantize && sgemm_op && !conv;
    let trans_b = proto
        .attribute
        .iter()
        .find(|a| a.name == "transB")
        .is_some_and(|a| a.i != 0);
    let f32_key = (name.clone(), trans_b && proto.op_type == "Gemm");
    // A transposed Gemm weight this node alone reads is packed in its own
    // buffer, so the decoded and packed copies never coexist.
    if onnx
        && !gemm_crate
        && proto.op_type == "Gemm"
        && trans_b
        && matches!(owned, Some(Tensor::F32(_)))
        && !packings.f32.contains_key(&f32_key)
        && let Some(Tensor::F32(w)) = owned.take()
    {
        match matmul::pack_gemm_b_owned(w) {
            Ok(p) => {
                packings.f32.insert(f32_key.clone(), Arc::new(p));
            }
            Err(w) => owned = Some(Tensor::F32(w)),
        }
    }
    if winograd.is_some_and(|held| held.contains(name))
        && !packings.winograd.contains_key(name)
        && let Some(Tensor::F32(w)) = owned.take()
    {
        match conv::pack_winograd_owned(w) {
            Ok(u) => {
                WINOGRAD_IN_W.set(WINOGRAD_IN_W.get() + 1);
                let u = Arc::new(u);
                packings.winograd.insert(name.clone(), Arc::clone(&u));
                let cache = NodeCache {
                    weight_shape: vec![u.c_out(), u.c_in(), 3, 3],
                    winograd: Some(u),
                    ..NodeCache::default()
                };
                return (cache, None);
            }
            Err(w) => owned = Some(Tensor::F32(w)),
        }
    }
    let weight = match owned.as_ref() {
        Some(w) => Some(w),
        None => fixed(name),
    };
    let packed_f32 = match proto.op_type.as_str() {
        _ if gemm_crate => None,
        "MatMul" if onnx => shared(&mut packings.f32, f32_key, || {
            matmul::pack_matmul_b_f32(weight?)
        }),
        "MatMulBias" if internal => shared(&mut packings.f32, f32_key, || {
            matmul::pack_matmul_b_f32(weight?)
        }),
        "Gemm" if onnx => shared(&mut packings.f32, f32_key, || {
            matmul::pack_gemm_b(weight?, trans_b)
        }),
        _ => None,
    };
    if packed_f32.is_some() {
        let cache = NodeCache {
            packed_f32,
            ..NodeCache::default()
        };
        return (cache, owned);
    }
    // No constant weight: never `gemm_crate` (a product of two activations).
    let Some(weight) = weight else {
        return (NodeCache::default(), owned);
    };
    let name = name.clone();
    let packed_b = match proto.op_type.as_str() {
        "MatMulIntegerToFloat" | "DynamicQuantizeMatMul" if internal => {
            shared(&mut packings.int8, (name, None), || {
                quant::pack_matmul_b(weight)
            })
        }
        "ConvIntegerToFloat" if internal => shared(&mut packings.int8, (name, Some(1)), || {
            conv::pack_conv_w(weight, 1)
        }),
        _ if !onnx => None,
        "MatMulInteger" => shared(&mut packings.int8, (name, None), || {
            quant::pack_matmul_b(weight)
        }),
        "ConvInteger" => {
            let group = proto
                .attribute
                .iter()
                .find(|a| a.name == "group")
                .map_or(1, |a| a.i);
            shared(&mut packings.int8, (name, Some(group)), || {
                conv::pack_conv_w(weight, group)
            })
        }
        _ => None,
    };
    let conv_t = (proto.op_type == "ConvTranspose" && onnx)
        .then(|| {
            let group = proto
                .attribute
                .iter()
                .find(|a| a.name == "group")
                .map_or(1, |a| a.i);
            shared(
                &mut packings.conv_t,
                (proto.input[1].clone(), group),
                || conv::pack_conv_transpose_w(proto, weight),
            )
        })
        .flatten();
    let winograd = winograd
        .filter(|held| held.contains(&proto.input[1]))
        .and_then(|_| {
            shared(&mut packings.winograd, proto.input[1].clone(), || {
                conv::pack_winograd(weight)
            })
        });
    let weight_shape = match (&packed_b, &conv_t, &winograd) {
        (None, None, None) => Vec::new(),
        _ => weight.shape().to_vec(),
    };
    let cache = NodeCache {
        packed_b,
        packed_f32: None,
        weight_shape,
        conv_t,
        gemm_crate,
        a_readers: 0,
        reaches_quantize: false,
        winograd,
    };
    (cache, owned)
}

/// Whether a node with constant weight `weight` may take Winograd: a Conv or FusedConv on
/// aarch64 whose output no dynamic quantize reads (`feeds_quantize`, the `gemm_crate` mask) and
/// whose attributes and weight fit the class (G-R13: `conv::winograd_fits`).
fn winograd_candidate(proto: &NodeProto, weight: &Tensor, feeds_quantize: bool) -> bool {
    let conv_op = match proto.op_type.as_str() {
        "Conv" => is_onnx_domain(&proto.domain),
        "FusedConv" => proto.domain == INTERNAL_DOMAIN,
        _ => false,
    };
    conv_op
        && !feeds_quantize
        && cfg!(target_arch = "aarch64")
        && conv::winograd_fits(proto, weight)
}

/// The smallest static output side a conv stores U for: 7x7 (16 tiles) measured 1.80x / 1.72x of
/// im2col at 1 / default threads (512 -> 512), 8x6 (12 tiles) 0.96-1.05x / 0.92-1.13x
/// (192 -> 192), under G-R13's 1.15x (G1 Task 7b).
const WINOGRAD_MIN_SIDE: usize = 7;

/// The weights a session holds in Winograd's form, by name: those whose every reader is a
/// Winograd candidate reading it as W whose output is not known (`hw`, from `static_hw`) to be
/// under `WINOGRAD_MIN_SIDE` a side, so every reader runs from U, at any size it meets (partial
/// tiles), and the session drops W; not a graph output. Each adds what U holds beyond W, 7
/// values a 3x3 filter, or a whole U, 16, when more than one node reads it (its first reader
/// packs a copy, so W stays beside U until its last), charged once, first-fit within `budget`
/// in graph order, so the early layers, whose large outputs save the most per value, come
/// first. `fixed` and `feeds` as `node_cache`'s.
pub(crate) fn winograd_stored<'t>(
    graph: &crate::onnx::GraphProto,
    fixed: impl Fn(&str) -> Option<&'t Tensor>,
    feeds: &[bool],
    hw: &HashMap<String, [usize; 2]>,
    mut budget: usize,
) -> HashSet<String> {
    let mut ok: HashMap<&str, bool> = HashMap::new();
    let mut readers: HashMap<&str, usize> = HashMap::new();
    for (node, &feeds) in graph.node.iter().zip(feeds) {
        for (i, name) in node.input.iter().enumerate() {
            *readers.entry(name).or_default() += 1;
            let fits = i == 1
                && fixed(name).is_some_and(|w| winograd_candidate(node, w, feeds))
                && node
                    .output
                    .first()
                    .and_then(|y| hw.get(y))
                    .is_none_or(|&[h, w]| h >= WINOGRAD_MIN_SIDE && w >= WINOGRAD_MIN_SIDE);
            *ok.entry(name).or_insert(true) &= fits;
        }
    }
    let mut held = HashSet::new();
    for node in &graph.node {
        let Some(name) = node.input.get(1) else {
            continue;
        };
        let per_filter = if readers.get(name.as_str()) > Some(&1) {
            16
        } else {
            7
        };
        let growth = fixed(name).map_or(usize::MAX, |w| w.len() / 9 * per_filter);
        if ok.get(name.as_str()) == Some(&true)
            && !held.contains(name)
            && !graph.output.iter().any(|o| &o.name == name)
            && growth <= budget
        {
            budget -= growth;
            held.insert(name.clone());
        }
    }
    held
}

/// The static height and width of the 4-D values whose size the graph fixes: from the graph's
/// inputs and `value_info`, carried in `order` through convs (`conv::conv_output_hw`), ops
/// whose output has their input 0's shape, and elementwise ops whose operands all have one
/// size (or are constants of size 1 in both). Anything else is unknown.
/// ponytail: no pools, resizes or reshapes; add an op here when a model needs one.
pub(crate) fn static_hw<'t>(
    graph: &crate::onnx::GraphProto,
    order: &[usize],
    fixed: impl Fn(&str) -> Option<&'t Tensor>,
) -> HashMap<String, [usize; 2]> {
    let mut hw = HashMap::new();
    for vi in graph.input.iter().chain(&graph.value_info) {
        use crate::onnx::{tensor_shape_proto::dimension::Value::DimValue, type_proto};
        let Some(type_proto::Value::TensorType(t)) =
            vi.r#type.as_ref().and_then(|t| t.value.as_ref())
        else {
            continue;
        };
        let side = |d: &crate::onnx::tensor_shape_proto::Dimension| match d.value {
            Some(DimValue(v)) => usize::try_from(v).ok().filter(|&v| v > 0),
            _ => None,
        };
        if let Some([_, _, h, w]) = t.shape.as_ref().map(|s| &s.dim[..])
            && let (Some(h), Some(w)) = (side(h), side(w))
        {
            hw.insert(vi.name.clone(), [h, w]);
        }
    }
    for &i in order {
        let node = &graph.node[i];
        let Some(y) = node.output.first().filter(|y| !hw.contains_key(*y)) else {
            continue;
        };
        let x = node.input.first().and_then(|x| hw.get(x)).copied();
        let out = match node.op_type.as_str() {
            "Conv" | "FusedConv" => x.and_then(|x| {
                let w = fixed(node.input.get(1)?)?;
                let &[_, _, kh, kw] = w.shape() else {
                    return None;
                };
                conv::conv_output_hw(node, x, [kh, kw])
            }),
            "BatchNormalization" | "PRelu" | "Relu" | "LeakyRelu" | "Sigmoid" | "HardSigmoid"
            | "HardSwish" | "Clip" | "Identity" | "Erf" | "Tanh" | "Elu" | "Softplus" => x,
            "Add" | "Sub" | "Mul" | "Div" => {
                let same = node.input.iter().all(|v| match (hw.get(v), fixed(v)) {
                    (Some(&s), _) => Some(s) == x,
                    (None, Some(c)) => c.shape().iter().rev().take(2).all(|&d| d == 1),
                    (None, None) => false,
                });
                x.filter(|_| same)
            }
            _ => None,
        };
        if let Some(out) = out {
            hw.insert(y.clone(), out);
        }
    }
    hw
}

/// The ops that, holding their input 1 packed (`NodeCache::holds_packed`),
/// never read the input itself, so the session may drop it.
/// `Session::new` refuses a node outside this list that holds a packed
/// weight.
const PACKED_WEIGHT_OPS: &[(&str, &str)] = &[
    ("", "MatMul"),
    ("", "Gemm"),
    ("", "MatMulInteger"),
    ("", "ConvInteger"),
    ("", "ConvTranspose"),
    ("", "Conv"),
    (INTERNAL_DOMAIN, "FusedConv"),
    (INTERNAL_DOMAIN, "MatMulBias"),
    (INTERNAL_DOMAIN, "MatMulIntegerToFloat"),
    (INTERNAL_DOMAIN, "DynamicQuantizeMatMul"),
    (INTERNAL_DOMAIN, "ConvIntegerToFloat"),
];

/// Whether `proto` runs from its packed input 1 alone once it holds one.
pub(crate) fn reads_weight_only_packed(proto: &NodeProto) -> bool {
    let domain = if is_onnx_domain(&proto.domain) {
        ""
    } else {
        proto.domain.as_str()
    };
    PACKED_WEIGHT_OPS.contains(&(domain, proto.op_type.as_str()))
}

/// A graph node paired with the opset version resolved for its domain (see
/// `Session::new`'s per-domain lookup), for opset-gated or attribute-driven
/// op implementations.
pub struct Node<'a> {
    pub op_type: &'a str,
    pub opset: i64,
    pub proto: &'a NodeProto,
    pub(crate) cache: &'a NodeCache,
}

/// Elements copied out of whole input tensors so far, by every op in this
/// process: the probe tests use to prove a value was moved, not copied.
static COPIED: AtomicU64 = AtomicU64::new(0);

#[doc(hidden)]
pub fn copied_elements() -> u64 {
    COPIED.load(Ordering::Relaxed)
}

pub(crate) fn count_copy(elements: usize) {
    COPIED.fetch_add(elements as u64, Ordering::Relaxed);
}

/// Conv column-buffer bytes alive now, the most alive at once, and the
/// largest one buffer, since the last `reset_conv_scratch_peak`.
static SCRATCH_LIVE: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_PEAK: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_ONE: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_ALLOCS: AtomicUsize = AtomicUsize::new(0);

/// `(largest one, most in use at once)`, in bytes, of the im2col column
/// buffers Conv units have used since the last `reset_conv_scratch_peak`,
/// process wide: the probe tests use to prove conv scratch is bounded.
#[doc(hidden)]
pub fn conv_scratch_peak() -> (usize, usize) {
    (
        SCRATCH_ONE.load(Ordering::Relaxed),
        SCRATCH_PEAK.load(Ordering::Relaxed),
    )
}

/// Column buffers Conv has allocated since the last
/// `reset_conv_scratch_peak` (a thread reuses its own; see `conv.rs`).
#[doc(hidden)]
pub fn conv_scratch_allocs() -> usize {
    SCRATCH_ALLOCS.load(Ordering::Relaxed)
}

#[doc(hidden)]
pub fn reset_conv_scratch_peak() {
    SCRATCH_ONE.store(0, Ordering::Relaxed);
    SCRATCH_ALLOCS.store(0, Ordering::Relaxed);
    SCRATCH_PEAK.store(SCRATCH_LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
}

pub(crate) fn scratch_taken(bytes: usize) {
    let live = SCRATCH_LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    SCRATCH_PEAK.fetch_max(live, Ordering::Relaxed);
    SCRATCH_ONE.fetch_max(bytes, Ordering::Relaxed);
}

pub(crate) fn scratch_allocated() {
    SCRATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn scratch_given_back(bytes: usize) {
    SCRATCH_LIVE.fetch_sub(bytes, Ordering::Relaxed);
}

thread_local! {
    static DIRECT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Conv and pool nodes this thread has run on the direct 2-D kernels
/// (`turbonnx_cpu::depthwise_conv2d_f32` and the 2-D pools): the probe
/// tests use to prove the fast path ran. Per calling thread, so concurrent
/// tests do not mix counts: a session that runs its nodes on a pool worker
/// adds that run's count to its caller's (`counting_direct`).
#[doc(hidden)]
pub fn direct_window_runs() -> u64 {
    DIRECT.get()
}

thread_local! {
    static WINOGRAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Conv nodes this thread has run on Winograd (`turbonnx_cpu::winograd_3x3_f32`): the probe
/// tests use to prove that path ran. Per calling thread, as `direct_window_runs`.
#[doc(hidden)]
pub fn winograd_runs() -> u64 {
    WINOGRAD.get()
}

thread_local! {
    static WINOGRAD_IN_W: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Conv weights this thread's sessions have packed for Winograd in W's own buffer
/// (`conv::pack_winograd_owned`): the probe tests use to prove one copy by construction.
#[doc(hidden)]
pub fn winograd_packed_in_w() -> u64 {
    WINOGRAD_IN_W.get()
}

pub(crate) fn count_winograd() {
    WINOGRAD.set(WINOGRAD.get() + 1);
}

pub(crate) fn add_winograd(n: u64) {
    WINOGRAD.set(WINOGRAD.get() + n);
}

pub(crate) fn count_direct() {
    add_direct(1);
}

pub(crate) fn add_direct(n: u64) {
    DIRECT.set(DIRECT.get() + n);
}

/// `f`'s result and the direct-kernel and Winograd runs it counted on this thread,
/// leaving this thread's own count as it was: a run nested inside another
/// on one pool worker counts for its own caller only. Put back also when `f` panics.
pub(crate) fn counting_direct<R>(f: impl FnOnce() -> R) -> (R, [u64; 2]) {
    struct Restore(u64, u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIRECT.set(self.0);
            WINOGRAD.set(self.1);
        }
    }
    let restore = Restore(DIRECT.replace(0), WINOGRAD.replace(0));
    let r = f();
    let counted = [DIRECT.get(), WINOGRAD.get()];
    drop(restore);
    (r, counted)
}

/// The tensor itself when this node owns it, else a counted copy.
pub(crate) fn into_owned(t: Cow<'_, Tensor>) -> Tensor {
    match t {
        Cow::Owned(t) => t,
        Cow::Borrowed(t) => {
            count_copy(t.len());
            arena::clone_tensor(t)
        }
    }
}

/// Takes input `i` out of `inputs`, with `Node::input`'s error when it is
/// missing.
pub(crate) fn take_input<'t>(
    inputs: &mut [Option<Cow<'t, Tensor>>],
    i: usize,
) -> Result<Cow<'t, Tensor>> {
    inputs
        .get_mut(i)
        .and_then(Option::take)
        .ok_or_else(|| missing_input(i))
}

fn missing_input(i: usize) -> TurbonnxError {
    TurbonnxError::Model(format!("required input #{i} is missing"))
}

impl<'a> Node<'a> {
    /// A node with an empty cache, for running one op outside a `Session`.
    pub fn new(op_type: &'a str, opset: i64, proto: &'a NodeProto) -> Node<'a> {
        Node {
            op_type,
            opset,
            proto,
            cache: &EMPTY_CACHE,
        }
    }

    fn attr(&self, name: &str) -> Option<&AttributeProto> {
        self.proto.attribute.iter().find(|a| a.name == name)
    }

    pub fn attr_i(&self, name: &str) -> Option<i64> {
        self.attr(name).map(|a| a.i)
    }

    pub fn attr_f(&self, name: &str) -> Option<f32> {
        self.attr(name).map(|a| a.f)
    }

    pub fn attr_s(&self, name: &str) -> Option<String> {
        self.attr(name)
            .map(|a| String::from_utf8_lossy(&a.s).into_owned())
    }

    pub fn attr_ints(&self, name: &str) -> Option<Vec<i64>> {
        self.attr(name).map(|a| a.ints.clone())
    }

    pub fn attr_floats(&self, name: &str) -> Option<Vec<f32>> {
        self.attr(name).map(|a| a.floats.clone())
    }

    pub fn attr_t(&self, name: &str) -> Option<Result<Tensor>> {
        self.attr(name).map(|a| match &a.t {
            Some(t) => Tensor::from_proto(t),
            None => Err(TurbonnxError::Model(format!(
                "attribute '{name}' has no tensor value"
            ))),
        })
    }

    /// Fetches input `i`, erroring when it is required but missing: absent
    /// entirely (beyond the node's own input list, or an empty name), or a
    /// named input that was never fed/produced.
    pub fn input<'b>(inputs: &[Option<&'b Tensor>], i: usize) -> Result<&'b Tensor> {
        match inputs.get(i) {
            Some(Some(t)) => Ok(*t),
            _ => Err(missing_input(i)),
        }
    }
}

/// Test probe, compiled only with the `test-hooks` feature: a forced panic inside an op.
#[cfg(feature = "test-hooks")]
mod panic_hook {
    use std::sync::Mutex;

    static NODES: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// While `armed`, `run_op` panics, on a pool worker, in every node named `name`, as a bug
    /// in an op's code would; `prepare:<node name>` panics as the load prepares that node.
    /// Each name is armed and disarmed on its own, so tests that run at once, each with its
    /// own node name, do not undo each other's.
    pub fn set_panic_node(name: &str, armed: bool) {
        let mut nodes = NODES.lock().unwrap_or_else(|e| e.into_inner());
        nodes.retain(|n| n != name);
        if armed {
            nodes.push(name.to_string());
        }
    }

    pub(super) fn maybe_panic(name: &str) {
        let armed = NODES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|n| n == name);
        if armed {
            rayon::scope(|s| s.spawn(|_| panic!("forced panic in node '{name}'")));
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use panic_hook::set_panic_node;

/// Ops with a working implementation; equal to `tools/m1_ops.txt`.
pub const SUPPORTED: &[&str] = &[
    "Identity",
    "Dropout",
    "Constant",
    "Clip",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Sqrt",
    "Exp",
    "Erf",
    "Sin",
    "Cos",
    "Relu",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "PRelu",
    "Not",
    "And",
    "Equal",
    "Greater",
    "Less",
    "Where",
    "Cast",
    "Shape",
    "Reshape",
    "Flatten",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Concat",
    "Split",
    "Slice",
    "Gather",
    "GatherElements",
    "Expand",
    "Tile",
    "Range",
    "ConstantOfShape",
    "ScatterND",
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "Softmax",
    "LayerNormalization",
    "BatchNormalization",
    "InstanceNormalization",
    "GlobalAveragePool",
    "TopK",
    "MatMul",
    "Gemm",
    "Conv",
    "ConvTranspose",
    "MaxPool",
    "AveragePool",
    "Resize",
    "GridSample",
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "ConvInteger",
];

/// Normalizes a (possibly negative) ONNX axis against `rank`, the number of
/// valid positions: `axis` in `[-rank, rank)` maps to `[0, rank)`; anything
/// else is `Err(Model)`. Reduce, softmax, conv and resize reuse
/// this -- callers whose op allows an axis equal to the input rank
/// (Unsqueeze, which works on the *output* rank) must pass that rank
/// instead, rather than a second normalizer.
pub(crate) fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(TurbonnxError::Model(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(a as usize)
}

pub(crate) fn shape_overflow(op: &str) -> TurbonnxError {
    TurbonnxError::Shape(format!("{op}: a size calculation overflows"))
}

/// Checked total element count of `dims`: guards the `usize` multiply
/// itself against overflow (`Err(Shape)` instead of silently wrapping),
/// and the product of the non-zero dims against `isize::MAX`, which
/// ndarray refuses (with a panic, at an `expect`) even for an empty array,
/// such as `[0, 2^40, 2^40]`. An element count that fits `usize` can still be far too
/// large to allocate, so a buffer sized from a model goes through
/// `checked_alloc` (or `try_filled_vec`/`try_reserved_vec`) instead.
pub(crate) fn checked_product(op: &str, dims: &[usize]) -> Result<usize> {
    dims.iter()
        .filter(|&&d| d != 0)
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| shape_overflow(op))?;
    Ok(if dims.contains(&0) {
        0
    } else {
        dims.iter().product()
    })
}

/// The environment variable that overrides the per-tensor byte cap.
pub const MAX_TENSOR_BYTES_ENV: &str = "TURBONNX_MAX_TENSOR_BYTES";

/// Default per-tensor byte cap: 4 GiB, the same limit ORT's Tile kernel
/// enforces on its output.
const DEFAULT_MAX_TENSOR_BYTES: usize = 4 << 30;

/// Parses a `TURBONNX_MAX_TENSOR_BYTES` value: unset means the default, and
/// anything set must be a plain positive byte count.
fn parse_max_tensor_bytes(raw: Option<&str>) -> std::result::Result<usize, String> {
    match raw {
        None => Ok(DEFAULT_MAX_TENSOR_BYTES),
        Some(s) => match s.trim().parse::<usize>() {
            Ok(v) if v > 0 => Ok(v),
            _ => Err(format!(
                "{MAX_TENSOR_BYTES_ENV} must be a positive byte count, got {s:?}"
            )),
        },
    }
}

/// The per-tensor byte cap, read from the environment once per process.
fn max_tensor_bytes() -> Result<usize> {
    static CAP: std::sync::OnceLock<std::result::Result<usize, String>> =
        std::sync::OnceLock::new();
    CAP.get_or_init(|| parse_max_tensor_bytes(std::env::var(MAX_TENSOR_BYTES_ENV).ok().as_deref()))
        .clone()
        .map_err(TurbonnxError::Shape)
}

/// The one gate every tensor-sized allocation passes: `len` elements of
/// `elem_size` bytes each must fit both `isize::MAX` bytes and the
/// per-tensor cap (default 4 GiB, `TURBONNX_MAX_TENSOR_BYTES` overrides
/// it), and, on the thread running a session's nodes, that session's
/// memory budget (`budget`), which the bytes are charged to until the op
/// returns. Over the cap or the budget is `Err(TurbonnxError::Budget)`, its `kind`
/// saying which. Checked before allocating, because the allocator on macOS grants
/// reservations of many terabytes and the failure only shows up as swap
/// once the buffer is written.
pub fn check_tensor_bytes(op: &str, len: usize, elem_size: usize) -> Result<()> {
    let cap = max_tensor_bytes()?;
    let bytes = len.checked_mul(elem_size);
    match bytes {
        Some(b) if b <= cap && b <= isize::MAX as usize => budget::charge_pending(op, b),
        _ => Err(TurbonnxError::Budget {
            what: op.to_string(),
            // A product past `usize` is past any cap: report it saturated.
            needed: u64::try_from(len as u128 * elem_size as u128).unwrap_or(u64::MAX),
            used: 0,
            limit: cap.min(isize::MAX as usize) as u64,
            kind: crate::error::BudgetKind::Tensor,
        }),
    }
}

/// `check_tensor_bytes` for `len` elements of `T`.
pub(crate) fn check_alloc<T>(op: &str, len: usize) -> Result<()> {
    check_tensor_bytes(op, len, std::mem::size_of::<T>())
}

/// `checked_product` of `dims`, then `check_alloc::<T>` on it: for an
/// output built through ndarray (`from_elem`, `from_shape_fn`, a broadcast
/// `to_owned`, a `collect`) rather than through `try_filled_vec`.
pub(crate) fn checked_alloc<T>(op: &str, dims: &[usize]) -> Result<usize> {
    let len = checked_product(op, dims)?;
    check_alloc::<T>(op, len)?;
    Ok(len)
}

/// `checked_alloc` for an output of `dims` with `like`'s element type, for
/// a generic body where `T` is only known through an array.
pub(crate) fn check_out<T>(_like: &ArrayD<T>, op: &str, dims: &[usize]) -> Result<()> {
    checked_alloc::<T>(op, dims).map(|_| ())
}

/// Allocates a `Vec<T>` of `len` elements set to `val`, after the
/// `check_alloc` byte cap. `Vec::try_reserve_exact` then turns genuine
/// allocator failure into `Err` rather than a panic or abort.
pub(crate) fn try_filled_vec<T: Clone + 'static>(op: &str, len: usize, val: T) -> Result<Vec<T>> {
    let mut v = try_reserved_vec(op, len)?;
    v.resize(len, val);
    Ok(v)
}

/// Row-major strides of an operand of shape `own` inside a broadcast shape of `rank` axes:
/// right-aligned (numpy), 0 on every axis the operand broadcasts along (its size-1 dims and the
/// leading dims it does not reach), so each output coordinate maps to the one stored value.
pub(crate) fn broadcast_strides(own: &[usize], rank: usize) -> Vec<usize> {
    let mut strides = vec![0usize; rank];
    let mut step = 1;
    for (d, &n) in own.iter().enumerate().rev() {
        if n != 1 {
            strides[rank - own.len() + d] = step;
        }
        step *= n;
    }
    strides
}

/// Like `try_filled_vec`, but reserves capacity without writing any
/// element: for a buffer the caller is about to fill itself (e.g. by
/// `push`ing), where pre-filling would mean every element is written
/// twice. A free block of the session's arena serves it when one fits
/// (`arena::alloc`): still empty, so the caller writes every element it
/// reads either way.
pub(crate) fn try_reserved_vec<T: 'static>(op: &str, len: usize) -> Result<Vec<T>> {
    check_alloc::<T>(op, len)?;
    if let Some(v) = arena::alloc(len) {
        return Ok(v);
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| shape_overflow(op))?;
    Ok(v)
}

/// Advances `pos` to the next row-major position in `dims` (last axis
/// fastest), carrying into earlier axes like an odometer; past the last
/// position it wraps to all zeros. `pos` must be a position in `dims`
/// (`pos[d] < dims[d]` on every axis), so every dim is at least 1.
pub(crate) fn odometer_step(pos: &mut [usize], dims: &[usize]) {
    for d in (0..dims.len()).rev() {
        // Bounded: `pos[d] < dims[d] <= usize::MAX` before the step.
        pos[d] += 1;
        if pos[d] < dims[d] {
            return;
        }
        pos[d] = 0;
    }
}

/// An empty domain and `"ai.onnx"` are the same domain (the ONNX built-in
/// op set); every other domain is unsupported in M1. `Session` reuses this
/// to resolve a node's opset and to decide whether a node is supported.
pub fn is_onnx_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

/// The domain of the fused ops only the load-time optimiser creates. A
/// model file may never name it: `check_node` refuses such a node.
pub const INTERNAL_DOMAIN: &str = "turbonnx.internal";

pub fn is_supported(domain: &str, op_type: &str) -> bool {
    is_onnx_domain(domain) && SUPPORTED.contains(&op_type)
}

/// The attributes `Constant` can take its value from that turbonnx
/// implements.
const CONSTANT_VALUE_ATTRS: &[&str] = &[
    "value",
    "value_float",
    "value_floats",
    "value_int",
    "value_ints",
];

/// `Err(Unsupported)` when this build can't run `proto` at `opset`, decided
/// from the node alone: an op it doesn't implement, or an implemented op
/// with an attribute (or opset) it doesn't. `Session::new` stops at the
/// first such node; `turbonnx info` lists them all. Limits that depend on
/// input shapes (GridSample 5-D, cubic Resize on a channels-last layout)
/// only show up at run time.
pub fn check_node(proto: &NodeProto, opset: i64) -> Result<()> {
    let unsupported = |op: &str| TurbonnxError::Unsupported {
        op: op.to_string(),
        domain: proto.domain.clone(),
        opset,
    };
    if proto.domain == INTERNAL_DOMAIN {
        return Err(unsupported(&format!(
            "{INTERNAL_DOMAIN}::{} is internal",
            proto.op_type
        )));
    }
    if !is_supported(&proto.domain, &proto.op_type) {
        return Err(unsupported(&proto.op_type));
    }
    let node = Node::new(&proto.op_type, opset, proto);
    let err = match node.op_type {
        "Resize" => resize::static_unsupported(&node),
        "GridSample" => resize::grid_sample_static_unsupported(&node),
        "Constant" if !CONSTANT_VALUE_ATTRS.iter().any(|a| node.attr(a).is_some()) => {
            Some(unsupported("Constant"))
        }
        _ => None,
    };
    err.map_or(Ok(()), Err)
}

/// Dispatches a single node to its implementation. `inputs[i]` is `None`
/// when input `i` is absent (an empty name, or past the end of the node's
/// own input list).
///
/// `Cow::Owned` hands the node a value no one reads after it (`Session`
/// moves a value into its last reader, never an initializer or a graph
/// output), so an op may reuse that buffer; every other op just borrows.
pub fn run_op(node: &Node, mut inputs: Vec<Option<Cow<'_, Tensor>>>) -> Result<Vec<Tensor>> {
    #[cfg(feature = "test-hooks")]
    panic_hook::maybe_panic(&node.proto.name);
    if node.proto.domain == INTERNAL_DOMAIN {
        let lend = elementwise::lend;
        return match node.op_type {
            "FusedConv" => fused_conv::fused_conv(node, inputs),
            "MatMulBias" => {
                let refs = lend(&inputs);
                let out = matmul::matmul_bias(node, &refs);
                drop(refs);
                arena::recycle_owned(inputs);
                out
            }
            "Gelu" => fused::gelu(node, inputs),
            "QuickGelu" => fused::quick_gelu(node, inputs),
            "MatMulIntegerToFloat" | "DynamicQuantizeMatMul" | "ConvIntegerToFloat" => {
                let refs = lend(&inputs);
                let out = match node.op_type {
                    "DynamicQuantizeMatMul" => fused::dynamic_quantize_matmul(node, &refs),
                    "ConvIntegerToFloat" => conv::conv_integer_to_float(node, &refs),
                    _ => fused::matmul_integer_to_float(node, &refs),
                };
                drop(refs);
                arena::recycle_owned(inputs);
                out
            }
            other => Err(TurbonnxError::Unsupported {
                op: other.to_string(),
                domain: INTERNAL_DOMAIN.to_string(),
                opset: node.opset,
            }),
        };
    }
    match node.op_type {
        "Identity" => return Ok(vec![into_owned(take_input(&mut inputs, 0)?)]),
        "Dropout" => return dropout(node, inputs),
        "Reshape" => return shape::reshape(node, inputs),
        "Flatten" => return shape::flatten(node, inputs),
        "Squeeze" => return shape::squeeze(node, inputs),
        "Unsqueeze" => return shape::unsqueeze(node, inputs),
        "Add" => return elementwise::binary(node, inputs, BinOp::Add, elementwise::add),
        "Sub" => return elementwise::binary(node, inputs, BinOp::Sub, elementwise::sub),
        "Mul" => return elementwise::binary(node, inputs, BinOp::Mul, elementwise::mul),
        "Div" => return elementwise::binary(node, inputs, BinOp::Div, elementwise::div),
        "Pow" => return elementwise::binary(node, inputs, BinOp::Pow, elementwise::pow),
        "PRelu" => return elementwise::binary(node, inputs, BinOp::PRelu, elementwise::prelu),
        "Clip" => return elementwise::unary(node, inputs, elementwise::clip),
        "Sqrt" => return elementwise::unary(node, inputs, elementwise::sqrt),
        "Exp" => return elementwise::unary(node, inputs, elementwise::exp),
        "Erf" => return elementwise::unary(node, inputs, elementwise::erf),
        "Relu" => return elementwise::unary(node, inputs, elementwise::relu),
        "Sigmoid" => return elementwise::unary(node, inputs, elementwise::sigmoid),
        "HardSigmoid" => return elementwise::unary(node, inputs, elementwise::hard_sigmoid),
        "HardSwish" => return elementwise::unary(node, inputs, elementwise::hard_swish),
        "BatchNormalization" => return layer_norm::batch_normalization_owned(node, inputs),
        "InstanceNormalization" => return layer_norm::instance_normalization(node, inputs),
        "Softmax" => return softmax::softmax(node, inputs),
        _ => {}
    }
    let refs: Vec<Option<&Tensor>> = inputs.iter().map(|t| t.as_deref()).collect();
    let out = run_lent(node, &refs);
    drop(refs);
    // The values this node was the last reader of: their buffers go to the
    // session's arena rather than the allocator.
    arena::recycle_owned(inputs);
    out
}

/// `run_op` for the ops that only read their inputs.
fn run_lent(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    match node.op_type {
        "Constant" => constant(node, inputs),
        "Mod" => elementwise::modulo(node, inputs),
        "Sin" => elementwise::sin(node, inputs),
        "Cos" => elementwise::cos(node, inputs),
        "Not" => elementwise::not(node, inputs),
        "And" => elementwise::and(node, inputs),
        "Equal" => elementwise::equal(node, inputs),
        "Greater" => elementwise::greater(node, inputs),
        "Less" => elementwise::less(node, inputs),
        "Where" => elementwise::where_op(node, inputs),
        "Cast" => cast::cast(node, inputs),
        "Shape" => shape::shape(node, inputs),
        "Transpose" => shape::transpose(node, inputs),
        "Concat" => shape::concat(node, inputs),
        "Split" => shape::split(node, inputs),
        "Slice" => shape::slice(node, inputs),
        "Gather" => shape::gather(node, inputs),
        "GatherElements" => shape::gather_elements(node, inputs),
        "Expand" => shape::expand(node, inputs),
        "Tile" => shape::tile(node, inputs),
        "Range" => shape::range(node, inputs),
        "ConstantOfShape" => shape::constant_of_shape(node, inputs),
        "ScatterND" => shape::scatter_nd(node, inputs),
        "ReduceSum" => reduce::reduce_sum(node, inputs),
        "ReduceMean" => reduce::reduce_mean(node, inputs),
        "ReduceMax" => reduce::reduce_max(node, inputs),
        "LayerNormalization" => layer_norm::layer_normalization(node, inputs),
        "GlobalAveragePool" => reduce::global_average_pool(node, inputs),
        "TopK" => topk::top_k(node, inputs),
        "MatMul" => matmul::matmul(node, inputs),
        "Gemm" => matmul::gemm(node, inputs),
        "Conv" => conv::conv(node, inputs),
        "ConvTranspose" => conv::conv_transpose(node, inputs),
        "MaxPool" => conv::max_pool(node, inputs),
        "AveragePool" => conv::average_pool(node, inputs),
        "Resize" => resize::resize(node, inputs),
        "GridSample" => resize::grid_sample(node, inputs),
        "DynamicQuantizeLinear" => quant::dynamic_quantize_linear(node, inputs),
        "MatMulInteger" => quant::matmul_integer(node, inputs),
        "ConvInteger" => conv::conv_integer(node, inputs),
        other => Err(TurbonnxError::Unsupported {
            op: other.to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        }),
    }
}

/// A Dropout `ratio` input's value: one F32 or F64 in [0, 1), else `Err`.
/// Stricter than ORT's default session, which removes the node before its
/// kernel checks; matches ORT with optimisations off (`GetRatioOrDefault`).
/// Checked either way so turbonnx gives one result with its optimiser on
/// and off. The `ratio` attribute of opsets 7-11 is not checked, as in ORT.
pub(crate) fn dropout_ratio(r: &Tensor) -> Result<f64> {
    let v = match r {
        Tensor::F32(a) if a.len() == 1 => a.iter().next().map(|&v| f64::from(v)),
        Tensor::F64(a) if a.len() == 1 => a.iter().next().copied(),
        _ => None,
    };
    v.filter(|v| (0.0..1.0).contains(v)).ok_or_else(|| {
        TurbonnxError::Model(format!(
            "Dropout: 'ratio' must be one value in [0, 1), got {:?} of shape {:?}",
            r.dtype(),
            r.shape()
        ))
    })
}

/// Dropout at inference: Y is X, moved when the node owns it. A mask output,
/// when the node names one, is what onnxruntime 1.32.0 writes: zeros of X's
/// type at opsets 7-9, false at 10 and 11, true from 12. Below 7 ORT has no
/// Dropout kernel; the zeros of opsets 7-9 there are extrapolated. Training
/// mode with a nonzero ratio drops at random: `Err(Unsupported)`, never X.
fn dropout(node: &Node, mut inputs: Vec<Option<Cow<'_, Tensor>>>) -> Result<Vec<Tensor>> {
    let given = |i: usize| inputs.get(i).and_then(Option::as_deref);
    let training = match given(2) {
        None => false,
        Some(Tensor::Bool(t)) => t.iter().any(|&b| b),
        Some(t) => {
            return Err(TurbonnxError::Type(format!(
                "Dropout: 'training_mode' must be bool, got {:?}",
                t.dtype()
            )));
        }
    };
    let ratio = given(1).map(dropout_ratio).transpose()?;
    if training && ratio.unwrap_or(0.5) != 0.0 {
        return Err(TurbonnxError::Unsupported {
            op: "Dropout (training_mode)".to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    let y = into_owned(take_input(&mut inputs, 0)?);
    arena::recycle_owned(inputs);
    if node.proto.output.get(1).is_none_or(String::is_empty) {
        return Ok(vec![y]);
    }
    fn filled<T: Clone + 'static>(like: &Tensor, v: T) -> Result<ArrayD<T>> {
        let v = try_filled_vec("Dropout", like.len(), v)?;
        Ok(ArrayD::from_shape_vec(IxDyn(like.shape()), v).expect("length matches shape"))
    }
    let mask = match (node.opset, &y) {
        (12.., _) => Tensor::Bool(filled(&y, true)?),
        (10 | 11, _) => Tensor::Bool(filled(&y, false)?),
        (_, Tensor::F32(_)) => Tensor::F32(filled(&y, 0.0)?),
        (_, Tensor::F64(_)) => Tensor::F64(filled(&y, 0.0)?),
        (_, t) => {
            return Err(TurbonnxError::Type(format!(
                "Dropout: no mask of {:?} before opset 10",
                t.dtype()
            )));
        }
    };
    Ok(vec![y, mask])
}

fn constant(node: &Node, _inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if let Some(t) = node.attr_t("value") {
        return Ok(vec![t?]);
    }
    if let Some(f) = node.attr_f("value_float") {
        return Ok(vec![Tensor::F32(ArrayD::from_elem(IxDyn(&[]), f))]);
    }
    if let Some(fs) = node.attr_floats("value_floats") {
        let n = fs.len();
        return Ok(vec![Tensor::F32(
            ArrayD::from_shape_vec(IxDyn(&[n]), fs).expect("length matches shape"),
        )]);
    }
    if let Some(i) = node.attr_i("value_int") {
        return Ok(vec![Tensor::I64(ArrayD::from_elem(IxDyn(&[]), i))]);
    }
    if let Some(ints) = node.attr_ints("value_ints") {
        let n = ints.len();
        return Ok(vec![Tensor::I64(
            ArrayD::from_shape_vec(IxDyn(&[n]), ints).expect("length matches shape"),
        )]);
    }
    // `sparse_value`, `value_string` and `value_strings` are real Constant
    // attributes turbonnx doesn't implement: fall through to Unsupported
    // rather than panic.
    Err(TurbonnxError::Unsupported {
        op: "Constant".to_string(),
        domain: node.proto.domain.clone(),
        opset: node.opset,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_TENSOR_BYTES_ENV, check_alloc, odometer_step, parse_max_tensor_bytes, try_filled_vec,
        try_reserved_vec,
    };

    /// A run nested inside another on one thread (a pool worker that picks
    /// up a handed-off run while it waits) reports only its own count, and
    /// the outer run's count so far survives it.
    #[test]
    fn counting_direct_nests() {
        let start = super::direct_window_runs();
        super::count_direct();
        let ((), [outer, _]) = super::counting_direct(|| {
            super::count_direct();
            let ((), [inner, _]) = super::counting_direct(|| {
                super::add_direct(3);
            });
            assert_eq!(inner, 3);
            super::count_direct();
        });
        assert_eq!(outer, 2);
        assert_eq!(super::direct_window_runs(), start + 1);
    }

    #[test]
    fn odometer_step_walks_row_major_and_wraps() {
        let dims = [2usize, 3];
        let mut pos = vec![0usize; 2];
        let mut seen = vec![pos.clone()];
        for _ in 0..6 {
            odometer_step(&mut pos, &dims);
            seen.push(pos.clone());
        }
        let want: Vec<Vec<usize>> = vec![
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![1, 0],
            vec![1, 1],
            vec![1, 2],
            vec![0, 0],
        ];
        assert_eq!(seen, want);
    }

    /// An element count that fits `usize` (so `checked_product` alone
    /// would wave it through) can still be too large to actually allocate.
    #[test]
    fn try_filled_vec_rejects_an_unallocatable_length() {
        // 2^62 elements of `f32` is ~4.6e18 * 4 bytes, past `isize::MAX`
        // bytes on a 64-bit target -- a plain `vec![0.0f32; len]` panics
        // with "capacity overflow" here; `try_filled_vec` must not.
        let huge = 1usize << 62;
        assert!(try_filled_vec::<f32>("Test", huge, 0.0).is_err());
    }

    #[test]
    fn try_filled_vec_accepts_a_small_length() {
        assert_eq!(try_filled_vec("Test", 3, 7i32).unwrap(), vec![7, 7, 7]);
    }

    /// 2^38 f32 elements is 1 TiB: far past the 4 GiB default cap, but an
    /// allocation macOS would grant. The cap must refuse it before any
    /// reservation, naming the size, the cap and the override variable.
    #[test]
    fn a_terabyte_request_is_refused_by_the_byte_cap() {
        let err = try_reserved_vec::<f32>("Test", 1usize << 38).unwrap_err();
        assert!(
            matches!(
                err,
                crate::TurbonnxError::Budget {
                    needed: 1099511627776,
                    used: 0,
                    limit: 4294967296,
                    kind: crate::BudgetKind::Tensor,
                    ..
                }
            ),
            "{err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains("1099511627776 bytes"), "{msg}");
        assert!(msg.contains("4294967296 bytes"), "{msg}");
        assert!(msg.contains(MAX_TENSOR_BYTES_ENV), "{msg}");
    }

    #[test]
    fn the_byte_cap_counts_bytes_not_elements() {
        // 2^30 elements: within the cap as u8 (1 GiB), past it as f64 (8 GiB).
        assert!(check_alloc::<u8>("Test", 1 << 30).is_ok());
        assert!(check_alloc::<f64>("Test", 1 << 30).is_err());
    }

    #[test]
    fn max_tensor_bytes_parses_the_override() {
        assert_eq!(parse_max_tensor_bytes(None), Ok(4 << 30));
        assert_eq!(parse_max_tensor_bytes(Some("1024")), Ok(1024));
        assert!(parse_max_tensor_bytes(Some("0")).is_err());
        assert!(parse_max_tensor_bytes(Some("4G")).is_err());
    }
}
