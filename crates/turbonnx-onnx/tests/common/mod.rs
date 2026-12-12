//! Shared test helpers for building and comparing `Tensor`s. Included from
//! integration test files with `mod common;`. Not every test file uses every
//! helper, hence the blanket dead-code allow.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use ndarray::{ArrayD, IxDyn};
use prost::Message;
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto, load_model,
};
use turbonnx_onnx::__private::ops;
use turbonnx_onnx::{Session, Tensor};

/// A graph value declared as a tensor of `elem_type` and static `dims`, so a session knows its
/// size at load (`Session::new` stores Winograd's U only for a conv whose output size it knows).
pub fn vi_dims(name: &str, elem_type: i32, dims: &[usize]) -> ValueInfoProto {
    use turbonnx_onnx::__private::onnx::tensor_shape_proto::{Dimension, dimension::Value};
    use turbonnx_onnx::__private::onnx::{TensorShapeProto, TypeProto, type_proto};
    let dim = dims
        .iter()
        .map(|&d| Dimension {
            value: Some(Value::DimValue(d as i64)),
            ..Default::default()
        })
        .collect();
    ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub fn t_f32(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_f64(shape: &[usize], data: Vec<f64>) -> Tensor {
    Tensor::F64(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_i64(shape: &[usize], data: Vec<i64>) -> Tensor {
    Tensor::I64(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_bool(shape: &[usize], data: Vec<bool>) -> Tensor {
    Tensor::Bool(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_i8(shape: &[usize], data: Vec<i8>) -> Tensor {
    Tensor::I8(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_i32(shape: &[usize], data: Vec<i32>) -> Tensor {
    Tensor::I32(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_u8(shape: &[usize], data: Vec<u8>) -> Tensor {
    Tensor::U8(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

/// Reads and decodes a vendored `.pb` fixture (a raw serialized `TensorProto`,
/// not wrapped in anything else) into a `Tensor`.
pub fn read_pb(path: impl AsRef<Path>) -> Tensor {
    let path = path.as_ref();
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let proto =
        TensorProto::decode(bytes.as_slice()).unwrap_or_else(|e| panic!("decode {path:?}: {e}"));
    Tensor::from_proto(&proto).unwrap_or_else(|e| panic!("from_proto {path:?}: {e}"))
}

/// Like `read_pb`, but returns `Err` instead of panicking on a missing or
/// corrupt fixture file. `read_pb` itself stays panicking (the vendored node
/// tests trust their own fixtures); this is for a caller that walks many
/// independent model directories (see `real_models.rs`) and wants to record
/// one broken fixture as a failure and keep checking the rest.
pub fn try_read_pb(path: impl AsRef<Path>) -> Result<Tensor, String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| format!("read {path:?}: {e}"))?;
    let proto =
        TensorProto::decode(bytes.as_slice()).map_err(|e| format!("decode {path:?}: {e}"))?;
    Tensor::from_proto(&proto).map_err(|e| format!("from_proto {path:?}: {e}"))
}

/// Asserts `got` equals `want`: same dtype, same shape, and element-wise
/// close (floats, within `rtol`/`atol`, NaN == NaN) or exactly equal
/// (integers, bool). Panics with `label`, the index, `got` and `want` on the
/// first mismatch.
pub fn assert_close(label: &str, got: &Tensor, want: &Tensor, rtol: f64, atol: f64) {
    if let Err(msg) = close(label, got, want, rtol, atol) {
        panic!("{msg}");
    }
}

/// Non-panicking version of `assert_close`: returns `Err(reason)` on the
/// first mismatch instead of aborting, so a test runner (see
/// `run_node_tests`) can record a failure without taking down the whole run.
pub fn close(label: &str, got: &Tensor, want: &Tensor, rtol: f64, atol: f64) -> Result<(), String> {
    if got.dtype() != want.dtype() {
        return Err(format!(
            "{label}: dtype mismatch: got {got:?}, want {want:?}"
        ));
    }
    if got.shape() != want.shape() {
        return Err(format!(
            "{label}: shape mismatch: got {got:?}, want {want:?}"
        ));
    }

    match (got, want) {
        (Tensor::F32(g), Tensor::F32(w)) => close_f32(label, g, w, rtol, atol),
        (Tensor::F64(g), Tensor::F64(w)) => close_f64(label, g, w, rtol, atol),
        (Tensor::I64(g), Tensor::I64(w)) => close_exact(label, g, w),
        (Tensor::I32(g), Tensor::I32(w)) => close_exact(label, g, w),
        (Tensor::I8(g), Tensor::I8(w)) => close_exact(label, g, w),
        (Tensor::U8(g), Tensor::U8(w)) => close_exact(label, g, w),
        (Tensor::Bool(g), Tensor::Bool(w)) => close_exact(label, g, w),
        _ => unreachable!("dtype equality already checked above"),
    }
}

fn close_exact<T: PartialEq + std::fmt::Debug + Copy>(
    label: &str,
    g: &ArrayD<T>,
    w: &ArrayD<T>,
) -> Result<(), String> {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        if gv != wv {
            return Err(format!(
                "{label}: mismatch at index {i}: got {gv:?}, want {wv:?}"
            ));
        }
    }
    Ok(())
}

fn close_f32(
    label: &str,
    g: &ArrayD<f32>,
    w: &ArrayD<f32>,
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        let close = (gv.is_nan() && wv.is_nan())
            || if gv.is_infinite() || wv.is_infinite() {
                // Any infinity is only "close" to an exactly equal (same-sign)
                // infinity -- never to a finite value, and never to an
                // infinity of the opposite sign. The tolerance formula below
                // can't tell those apart (inf - inf and inf - finite are both
                // inf, and rtol * inf is inf), so it must not run here.
                gv == wv
            } else {
                (f64::from(gv) - f64::from(wv)).abs() <= atol + rtol * f64::from(wv).abs()
            };
        if !close {
            return Err(format!(
                "{label}: mismatch at index {i}: got {gv}, want {wv}"
            ));
        }
    }
    Ok(())
}

fn close_f64(
    label: &str,
    g: &ArrayD<f64>,
    w: &ArrayD<f64>,
    rtol: f64,
    atol: f64,
) -> Result<(), String> {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        let close = (gv.is_nan() && wv.is_nan())
            || if gv.is_infinite() || wv.is_infinite() {
                gv == wv
            } else {
                (gv - wv).abs() <= atol + rtol * wv.abs()
            };
        if !close {
            return Err(format!(
                "{label}: mismatch at index {i}: got {gv}, want {wv}"
            ));
        }
    }
    Ok(())
}

/// Builds and runs a one-node model: `inputs[i]` feeds a graph input named
/// `in{i}`, and the node produces `n_out` outputs named `out{0..n_out}`,
/// returned in that order.
pub fn run_node(
    op: &str,
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: Vec<Tensor>,
    n_out: usize,
) -> turbonnx_onnx::Result<Vec<Tensor>> {
    run_node_with_inits(op, opset, attrs, inputs, n_out, &[])
}

/// `run_node`, with the inputs at positions `inits` stored as initializers
/// instead of fed.
pub fn run_node_with_inits(
    op: &str,
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: Vec<Tensor>,
    n_out: usize,
    inits: &[usize],
) -> turbonnx_onnx::Result<Vec<Tensor>> {
    let input_names: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
    let output_names: Vec<String> = (0..n_out).map(|i| format!("out{i}")).collect();

    let node = NodeProto {
        input: input_names.clone(),
        output: output_names.clone(),
        op_type: op.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let (mut feed, mut initializer) = (Vec::new(), Vec::new());
    for (i, (name, t)) in input_names.into_iter().zip(inputs).enumerate() {
        if inits.contains(&i) {
            initializer.push(t.to_proto(&name));
        } else {
            feed.push((name, t));
        }
    }
    let graph = GraphProto {
        node: vec![node],
        initializer,
        input: feed
            .iter()
            .map(|(name, t)| vi_dims(name, t.dtype().onnx_code(), t.shape()))
            .collect(),
        output: output_names
            .iter()
            .map(|name| ValueInfoProto {
                name: name.clone(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: opset,
        }],
        graph: Some(graph),
        ..Default::default()
    };

    let session = Session::new(model)?;
    let mut outputs = session.run(feed)?;
    outputs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(outputs.into_iter().map(|(_, t)| t).collect())
}

/// Tallies one run of the vendored ONNX node-test suite. A candidate test
/// is `active` when every op it uses is supported (split into `passed` and
/// `failed`); otherwise it is `inactive` when its unsupported ops all lie
/// within the `only_ops` passed to `run_node_tests`, or `blocked` when at
/// least one unsupported op lies outside `only_ops`.
#[derive(Debug, Default)]
pub struct NodeSummary {
    pub active: usize,
    pub passed: usize,
    pub failed: Vec<String>,
    pub known_gap: usize,
    /// `(test_name, error)` for each known gap, so a caller can check how
    /// it fails.
    pub known_gap_errors: Vec<(String, String)>,
    /// `"{test_name}: {unsupported ops, comma-separated}"` for each
    /// candidate test that isn't active, so a caller can report exactly
    /// which op(s) are missing without re-deriving it.
    pub inactive: Vec<String>,
    pub blocked: Vec<String>,
}

const NODE_DATA_DIR: &str = "tests/data/node";
const KNOWN_GAPS_PATH: &str = "tests/node_known_gaps.txt";

fn load_known_gaps() -> HashSet<String> {
    let content = fs::read_to_string(KNOWN_GAPS_PATH).unwrap_or_default();
    content
        .lines()
        .filter_map(|line| {
            let name = line.split('#').next().unwrap_or("").trim();
            if name.is_empty() {
                None
            } else {
                Some(name.to_string())
            }
        })
        .collect()
}

/// Formats one `inactive` entry: the test name followed by its sorted,
/// deduplicated unsupported op names, so a failure message naming `inactive`
/// tests doesn't need to re-derive which op(s) are missing.
// ponytail: drops the op domain, reporting only the op name; every vendored
// test is single-domain (empty/"ai.onnx") today, so that's unambiguous. Add
// the domain to this message once the first non-default-domain node test
// lands.
fn inactive_entry(test_name: &str, unsupported: &[&(String, String)]) -> String {
    let mut ops: Vec<&str> = unsupported.iter().map(|(_, op)| op.as_str()).collect();
    ops.sort_unstable();
    ops.dedup();
    format!("{test_name}: {}", ops.join(", "))
}

fn vendored_node_tests(root: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(root)
        .unwrap_or_else(|e| panic!("read_dir {root:?}: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    out.sort();
    out
}

/// Runs every data set of one node test, feeding `Session::input_names()` in
/// order to `input_<i>.pb` and comparing outputs (in graph-output order) to
/// `output_<i>.pb` with the node tolerances (rtol 1e-3, atol 1e-5).
fn run_one_node_test(
    model: ModelProto,
    test_dir: &Path,
    output_names: &[String],
) -> Result<(), String> {
    let session = Session::new(model).map_err(|e| format!("Session::new: {e}"))?;
    let input_names = session.input_names();

    let mut data_sets: Vec<PathBuf> = fs::read_dir(test_dir)
        .map_err(|e| format!("read_dir {test_dir:?}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("test_data_set_"))
        })
        .collect();
    data_sets.sort();
    if data_sets.is_empty() {
        return Err("no test_data_set_* directories".to_string());
    }

    for data_set in &data_sets {
        let feed: Vec<(String, Tensor)> = input_names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                (
                    name.clone(),
                    read_pb(data_set.join(format!("input_{i}.pb"))),
                )
            })
            .collect();

        let outputs = session
            .run(feed)
            .map_err(|e| format!("{data_set:?}: run failed: {e}"))?;
        let output_map: HashMap<String, Tensor> = outputs.into_iter().collect();

        for (i, name) in output_names.iter().enumerate() {
            let want = read_pb(data_set.join(format!("output_{i}.pb")));
            let got = output_map
                .get(name)
                .ok_or_else(|| format!("{data_set:?}: output '{name}' missing from result"))?;
            close(&format!("{data_set:?} output_{i}"), got, &want, 1e-3, 1e-5)?;
        }
    }
    Ok(())
}

/// Runs the vendored `tests/data/node` suite.
///
/// `only_ops` narrows which tests are even candidates (an op-family test
/// file passes its own ops); `None` means every vendored test is a candidate. A
/// candidate not active because of an op outside `only_ops` is `blocked`
/// (someone else's work to add later, reported but not failed); with
/// `only_ops: None` there is no "outside", so every non-active candidate
/// lands in `inactive` and `blocked` stays empty.
pub fn run_node_tests(only_ops: Option<&[&str]>) -> NodeSummary {
    let known_gaps = load_known_gaps();
    run_node_tests_in(Path::new(NODE_DATA_DIR), &known_gaps, only_ops)
}

/// The guts of `run_node_tests`, parameterized over the test-directory root
/// and the known-gaps set so the `node_known_gaps.txt`/`inactive`-vs-
/// `blocked` branches can be exercised against a synthetic directory
/// instead of the real vendored suite. `run_node_tests` is the only public
/// entry point other test files use; its signature/behavior are unchanged.
pub fn run_node_tests_in(
    root: &Path,
    known_gaps: &HashSet<String>,
    only_ops: Option<&[&str]>,
) -> NodeSummary {
    let mut summary = NodeSummary::default();

    for dir in vendored_node_tests(root) {
        let test_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();

        let model = match load_model(&dir.join("model.onnx")) {
            Ok(m) => m,
            Err(e) => {
                summary.failed.push(format!("{test_name}: load_model: {e}"));
                continue;
            }
        };
        let graph = match &model.graph {
            Some(g) => g,
            None => {
                summary
                    .failed
                    .push(format!("{test_name}: model has no graph"));
                continue;
            }
        };

        let used_ops: Vec<(String, String)> = graph
            .node
            .iter()
            .map(|n| (n.domain.clone(), n.op_type.clone()))
            .collect();
        let output_names: Vec<String> = graph.output.iter().map(|o| o.name.clone()).collect();

        let is_candidate = match only_ops {
            None => true,
            Some(ops) => used_ops.iter().any(|(_, op)| ops.contains(&op.as_str())),
        };
        if !is_candidate {
            continue;
        }

        let unsupported: Vec<&(String, String)> = used_ops
            .iter()
            .filter(|(domain, op)| !ops::is_supported(domain, op))
            .collect();

        if !unsupported.is_empty() {
            match only_ops {
                None => summary
                    .inactive
                    .push(inactive_entry(&test_name, &unsupported)),
                Some(ops) => {
                    let all_within = unsupported.iter().all(|(_, op)| ops.contains(&op.as_str()));
                    if all_within {
                        summary
                            .inactive
                            .push(inactive_entry(&test_name, &unsupported));
                    } else {
                        summary.blocked.push(test_name);
                    }
                }
            }
            continue;
        }

        summary.active += 1;
        match run_one_node_test(model, &dir, &output_names) {
            Ok(()) => {
                if known_gaps.contains(&test_name) {
                    summary
                        .failed
                        .push(format!("{test_name}: remove from node_known_gaps.txt"));
                } else {
                    summary.passed += 1;
                }
            }
            Err(msg) => {
                if known_gaps.contains(&test_name) {
                    summary.known_gap += 1;
                    summary.known_gap_errors.push((test_name, msg));
                } else {
                    summary.failed.push(format!("{test_name}: {msg}"));
                }
            }
        }
    }

    summary
}

/// How many Conv nodes of `model` have a weight Winograd may take, counted from the file: an
/// f32 initializer of shape `[m, c, 3, 3]` with both sides at least 32 channels, one group,
/// stride and dilation 1 (G-R13's class, `conv::winograd_fits`). It does not check output
/// sizes, dynamic quantizes or shared weights.
pub fn winograd_eligible_convs(model: &ModelProto) -> usize {
    let Some(graph) = model.graph.as_ref() else {
        return 0;
    };
    let ints = |n: &NodeProto, name: &str| {
        n.attribute
            .iter()
            .find(|a| a.name == name)
            .map(|a| (a.i, a.ints.clone()))
    };
    let eligible = |n: &&NodeProto| {
        let Some(w) = n
            .input
            .get(1)
            .and_then(|w| graph.initializer.iter().find(|t| &t.name == w))
        else {
            return false;
        };
        let ones = |name| ints(n, name).is_none_or(|(_, v)| v.iter().all(|&x| x == 1));
        w.data_type == 1
            && matches!(w.dims[..], [m, c, 3, 3] if m >= 32 && c >= 32)
            && ints(n, "group").is_none_or(|(g, _)| g == 1)
            && ones("strides")
            && ones("dilations")
    };
    graph
        .node
        .iter()
        .filter(|n| n.op_type == "Conv")
        .filter(eligible)
        .count()
}

/// The peak resident bytes of this process so far; `None` off Unix, where it is not measured.
/// On Linux this is the process's own `VmHWM` (`/proc/self/status`), not `ru_maxrss`: a child
/// started from a test process takes over, at exec, the peak of the memory it replaced, so a
/// small child of a large parent would report the parent's peak. Elsewhere `ru_maxrss` (bytes on
/// macOS, KiB on the BSDs).
pub fn peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        if cfg!(target_os = "linux") {
            let status = fs::read_to_string("/proc/self/status").expect("/proc/self/status");
            let kib: u64 = status
                .lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
                .expect("VmHWM in /proc/self/status");
            return Some(kib * 1024);
        }
        // SAFETY: `getrusage` only writes the plain-integer struct it is handed.
        let usage = unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
            usage
        };
        let raw = u64::try_from(usage.ru_maxrss).unwrap_or(0);
        Some(if cfg!(target_vendor = "apple") {
            raw
        } else {
            raw * 1024
        })
    }
    #[cfg(not(unix))]
    None
}

/// What a child process prints for its peak: `PEAK_RSS=<bytes>`, or `PEAK_RSS=unmeasured` off
/// Unix.
pub fn print_peak_rss() {
    match peak_rss_bytes() {
        Some(b) => println!("PEAK_RSS={b}"),
        None => println!("PEAK_RSS=unmeasured"),
    }
}

/// The peak a child printed with [`print_peak_rss`]; `None` when it was unmeasured. A child
/// that printed neither fails the test.
pub fn child_peak_rss(stdout: &str) -> Option<u64> {
    let v = stdout
        .lines()
        .find_map(|l| l.strip_prefix("PEAK_RSS="))
        .unwrap_or_else(|| panic!("no PEAK_RSS in {stdout}"))
        .trim();
    (v != "unmeasured").then(|| v.parse().unwrap_or_else(|_| panic!("PEAK_RSS={v}")))
}

/// Asserts a measured `peak` is under `limit`; an unmeasured one (off Unix) is reported as
/// such, not passed.
pub fn assert_peak_under(peak: Option<u64>, limit: u64, what: &str) {
    match peak {
        Some(p) => assert!(p < limit, "{what}: peak RSS {} MiB", p >> 20),
        None => eprintln!("{what}: peak RSS unmeasured on this platform; bar not checked"),
    }
}

/// Bytes the allocator has handed out and not had back: over every zone on Apple targets
/// (`malloc_zone_statistics`), and on Linux with glibc over every arena plus its mmapped blocks
/// (`mallinfo2`, glibc 2.33 and later: `uordblks + hblkhd`). Unlike the peak RSS it grows by what
/// is leaked, rounded to the allocator's size class, even when the leak lands in pages the
/// allocator already keeps resident. `None` on other allocators (G-R10). The glibc read is
/// unverified on this branch's development host (macOS); G1 Task 10c checks it in a glibc
/// container.
pub fn malloc_in_use_bytes() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: a null zone sums every zone into the plain-integer struct it is handed.
        let st = unsafe {
            let mut st: libc::malloc_statistics_t = std::mem::zeroed();
            libc::malloc_zone_statistics(std::ptr::null_mut(), &mut st);
            st
        };
        Some(st.size_in_use as u64)
    }
    // Looked up at run time: `mallinfo2` is glibc 2.33 and later, and a direct call would stop
    // the test binaries linking on an older glibc. `None` there.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: a lookup by a NUL-terminated name in the loaded objects; no side effects.
        let sym = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"mallinfo2".as_ptr()) };
        if sym.is_null() {
            return None;
        }
        // SAFETY: glibc's `mallinfo2` takes no arguments and returns `struct mallinfo2`, the
        // plain-integer struct `libc::mallinfo2` mirrors.
        let mi = unsafe {
            let f: extern "C" fn() -> libc::mallinfo2 = std::mem::transmute(sym);
            f()
        };
        Some((mi.uordblks + mi.hblkhd) as u64)
    }
    #[cfg(not(any(target_vendor = "apple", all(target_os = "linux", target_env = "gnu"))))]
    None
}
