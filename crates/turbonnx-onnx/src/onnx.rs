//! Generated ONNX protobuf types, plus a path-safe model loader.

// The generated code below carries over onnx.proto3's doc comments verbatim;
// some of their list-item indentation trips this lint. Not ours to reformat.
#![allow(clippy::doc_overindented_list_items)]

include!(concat!(env!("OUT_DIR"), "/onnx.rs"));

use crate::error::{Result, TurbonnxError};
use prost::Message;
use prost::bytes::Bytes;
use std::path::{Component, Path};
use std::sync::Mutex;

/// Loads an ONNX model from `path`.
///
/// The file is memory-mapped, and every tensor's `raw_data` is a slice of
/// that mapping, not a copy: `Session::new` decodes the tensors one at a
/// time and hands each one's pages back to the OS (`release_pages`), so the
/// weights are never held twice. The mapping assumes the file is not
/// changed while the returned `ModelProto` is alive; `Session::new` copies
/// whatever it still needs, so a `Session` never reads the file again.
///
/// Any initializer tensor stored with `data_location == EXTERNAL` has its
/// bytes read from the referenced external file and inlined into
/// `raw_data`, with `data_location` reset to `DEFAULT`. The external file's
/// `location` must be a relative path, with no `..` component and no root,
/// that stays inside the model's own directory once canonicalized. The same
/// inlining applies to a sparse initializer's `values` and `indices`
/// tensors.
pub fn load_model(path: &Path) -> Result<ModelProto> {
    let bytes = map_file(path)?;
    let mut model = ModelProto::decode(bytes)
        .map_err(|e| TurbonnxError::Model(format!("invalid ONNX model: {e}")))?;

    // A bare file name has an empty parent, which `canonicalize` rejects.
    let model_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_model_dir = model_dir.canonicalize()?;

    if let Some(graph) = model.graph.as_mut() {
        inline_external_data_in_graph(graph, model_dir, &canonical_model_dir)?;
    }

    Ok(model)
}

fn inline_external_data_in_graph(
    graph: &mut GraphProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<()> {
    for tensor in &mut graph.initializer {
        inline_external_data_in_tensor(tensor, model_dir, canonical_model_dir)?;
    }
    for sparse in &mut graph.sparse_initializer {
        if let Some(values) = sparse.values.as_mut() {
            inline_external_data_in_tensor(values, model_dir, canonical_model_dir)?;
        }
        if let Some(indices) = sparse.indices.as_mut() {
            inline_external_data_in_tensor(indices, model_dir, canonical_model_dir)?;
        }
    }
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            if let Some(subgraph) = attr.g.as_mut() {
                inline_external_data_in_graph(subgraph, model_dir, canonical_model_dir)?;
            }
            for subgraph in &mut attr.graphs {
                inline_external_data_in_graph(subgraph, model_dir, canonical_model_dir)?;
            }
        }
    }
    Ok(())
}

fn inline_external_data_in_tensor(
    tensor: &mut TensorProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<()> {
    if tensor.data_location() != tensor_proto::DataLocation::External {
        return Ok(());
    }

    let mut location: Option<&str> = None;
    let mut offset: u64 = 0;
    let mut length: Option<u64> = None;
    for kv in &tensor.external_data {
        match kv.key.as_str() {
            "location" => location = Some(kv.value.as_str()),
            "offset" => {
                offset = kv.value.parse().map_err(|_| {
                    TurbonnxError::Model(format!("invalid external_data offset: {}", kv.value))
                })?
            }
            "length" => {
                length = Some(kv.value.parse().map_err(|_| {
                    TurbonnxError::Model(format!("invalid external_data length: {}", kv.value))
                })?)
            }
            _ => {}
        }
    }

    let location = location
        .ok_or_else(|| TurbonnxError::Model("external_data is missing 'location'".to_string()))?;
    if location.is_empty() {
        return Err(TurbonnxError::Model(
            "external_data 'location' is empty".to_string(),
        ));
    }
    let canonical_target = resolve_external_data_path(location, model_dir, canonical_model_dir)?;

    let file_bytes = map_file(&canonical_target)?;
    let start = offset as usize;
    let end = match length {
        Some(len) => start.saturating_add(len as usize),
        None => file_bytes.len(),
    };
    if start > end || end > file_bytes.len() {
        return Err(TurbonnxError::Model(format!(
            "external_data range {start}..{end} out of bounds for '{location}' ({} bytes)",
            file_bytes.len()
        )));
    }

    tensor.raw_data = file_bytes.slice(start..end);
    tensor.data_location = tensor_proto::DataLocation::Default as i32;
    tensor.external_data.clear();

    Ok(())
}

/// Resolves `location` relative to `model_dir`, rejecting any path that
/// escapes the model's directory, and returns the canonicalized target path.
fn resolve_external_data_path(
    location: &str,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<std::path::PathBuf> {
    let rel_path = Path::new(location);
    for component in rel_path.components() {
        if matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' is outside the model directory"
            )));
        }
    }

    let resolved = model_dir.join(rel_path);
    let canonical_target = resolved.canonicalize()?;
    if !canonical_target.starts_with(canonical_model_dir) {
        return Err(TurbonnxError::Model(format!(
            "external_data location '{location}' is outside the model directory"
        )));
    }
    // Reading a FIFO would block forever, and a directory or device is
    // never tensor data.
    if !canonical_target.metadata()?.is_file() {
        return Err(TurbonnxError::Model(format!(
            "external_data location '{location}' is not a regular file"
        )));
    }

    Ok(canonical_target)
}

/// Start and end addresses of every file `map_file` mapped that is still
/// mapped: `release_pages` only ever advises memory listed here.
static MAPPED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// A read-only mapping, listed in `MAPPED` for as long as it lives.
struct MappedFile(memmap2::Mmap);

impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        let start = self.0.as_ptr() as usize;
        mapped().retain(|&(s, _)| s != start);
    }
}

fn mapped() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    MAPPED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Maps `path` read-only; the returned `Bytes` (and every slice of it)
/// keeps the mapping alive.
fn map_file(path: &Path) -> Result<Bytes> {
    let file = std::fs::File::open(path)?;
    // SAFETY: the mapping is read-only; it is undefined behaviour only if
    // another process truncates or rewrites the file while it is mapped,
    // the same contract as any mmap-based loader. `load_model` documents it, and `Session::new` stops reading
    // the file before it returns.
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    if mmap.is_empty() {
        return Ok(Bytes::new());
    }
    let start = mmap.as_ptr() as usize;
    mapped().push((start, start + mmap.len()));
    Ok(Bytes::from_owner(MappedFile(mmap)))
}

/// Hands the pages under `bytes` back to the OS when `bytes` lies in a file
/// `load_model` mapped, so they stop counting towards RSS; a later read
/// faults them back in from the file. A no-op for any other memory.
pub(crate) fn release_pages(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let (start, end) = (
        bytes.as_ptr() as usize,
        bytes.as_ptr() as usize + bytes.len(),
    );
    // Held while advising, so the mapping cannot be unlisted mid-call.
    let maps = mapped();
    let Some(&(map_start, map_end)) = maps.iter().find(|&&(s, e)| s <= start && end <= e) else {
        return;
    };
    let page = page_size();
    // Whole pages only. A page shared with a neighbouring tensor is safe
    // to release too: it is file-backed and simply faults back in.
    let lo = (start / page * page).max(map_start);
    let hi = end
        .div_ceil(page)
        .saturating_mul(page)
        .min(map_end.div_ceil(page) * page);
    advise_dont_need(lo, hi - lo);
}

#[cfg(unix)]
fn page_size() -> usize {
    // SAFETY: `sysconf` reads a constant; it has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size)
        .ok()
        .filter(|&s| s > 0)
        .unwrap_or(4096)
}

#[cfg(not(unix))]
fn page_size() -> usize {
    4096
}

/// Drops the resident pages of `[addr, addr + len)`, a page-aligned range
/// inside a read-only shared file mapping. Best effort: a failure only
/// leaves the pages resident.
#[cfg(unix)]
fn advise_dont_need(addr: usize, len: usize) {
    // macOS keeps a file mapping's pages resident through
    // madvise(MADV_DONTNEED); msync(MS_INVALIDATE) is what evicts them
    // there. Linux does the opposite: MS_INVALIDATE is a no-op and
    // MADV_DONTNEED evicts.
    // SAFETY: `release_pages` only passes a page-aligned range inside a
    // live read-only mapping (it holds `MAPPED`'s lock, and the caller's
    // slice keeps the mapping alive); evicting clean file-backed pages
    // never changes what they read as.
    unsafe {
        if cfg!(target_vendor = "apple") {
            libc::msync(addr as *mut libc::c_void, len, libc::MS_INVALIDATE);
        } else {
            libc::madvise(addr as *mut libc::c_void, len, libc::MADV_DONTNEED);
        }
    }
}

#[cfg(not(unix))]
fn advise_dont_need(_addr: usize, _len: usize) {}

/// Points every tensor in `graph` that still borrows a mapped file at a
/// heap copy instead (releasing the file pages it read), so the mapping
/// closes once the decoded initializers' protos are dropped and a later
/// change to the file never reaches a running session. Constants and
/// subgraphs are what is left by then, and they are small.
pub(crate) fn detach_from_file(graph: &mut GraphProto) {
    fn detach(t: &mut TensorProto) {
        if !t.raw_data.is_empty() {
            let owned = Bytes::copy_from_slice(&t.raw_data);
            release_pages(&t.raw_data);
            t.raw_data = owned;
        }
    }
    fn detach_sparse(s: &mut SparseTensorProto) {
        s.values
            .iter_mut()
            .chain(s.indices.iter_mut())
            .for_each(detach);
    }
    graph.initializer.iter_mut().for_each(detach);
    graph.sparse_initializer.iter_mut().for_each(detach_sparse);
    for node in &mut graph.node {
        for a in &mut node.attribute {
            a.t.iter_mut().chain(a.tensors.iter_mut()).for_each(detach);
            a.sparse_tensor
                .iter_mut()
                .chain(a.sparse_tensors.iter_mut())
                .for_each(detach_sparse);
            a.g.iter_mut()
                .chain(a.graphs.iter_mut())
                .for_each(detach_from_file);
        }
    }
}
