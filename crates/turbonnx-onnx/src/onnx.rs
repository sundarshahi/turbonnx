//! Generated ONNX protobuf types, plus a path-safe model loader.

// The generated code below carries over onnx.proto3's doc comments verbatim;
// some of their list-item indentation trips this lint. Not ours to reformat.
#![allow(clippy::doc_overindented_list_items)]

include!(concat!(env!("OUT_DIR"), "/onnx.rs"));

use crate::error::{Result, TurbonnxError};
use prost::Message;
use prost::bytes::Bytes;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

/// Loads an ONNX model from `path` into memory the returned `ModelProto`
/// owns: every tensor's `raw_data` is a slice of one heap copy of the file.
/// `Session::new` on it therefore peaks near 2x the weight bytes (the file
/// plus the decoded tensors); `Session::from_path` maps the file instead
/// and peaks near 1x.
///
/// Any initializer tensor stored with `data_location == EXTERNAL` has its
/// bytes read from the referenced external file and inlined into
/// `raw_data`, with `data_location` reset to `DEFAULT`. The external file's
/// `location` must be a relative path, with no `..` component and no root,
/// that stays inside the model's own directory once canonicalized, with no
/// symbolic link on it (on Unix; it is opened one component at a time), and name a
/// regular file with no other hard link (a hard link to a file elsewhere
/// would pass the path check). The file is checked on the handle the bytes
/// are then read from, so it cannot be swapped in between. The same inlining
/// applies to a sparse initializer's `values` and `indices` tensors and to
/// tensor-valued node attributes (a Constant's `value`).
pub fn load_model(path: &Path) -> Result<ModelProto> {
    load(path, false)
}

/// `load_model`, except every tensor's `raw_data` borrows a read-only
/// mapping of the file (and of any external-data file) instead of a heap
/// copy. Crate-private: only `Session::from_path` calls it, and it drops
/// the model, and with it the mapping, before returning. A file truncated
/// while it is mapped faults the process (SIGBUS), so no mapped model may
/// outlive that one call.
pub(crate) fn load_model_mapped(path: &Path) -> Result<ModelProto> {
    load(path, true)
}

/// The file's bytes: a mapping when `mapped`, else a heap copy.
fn open(path: &Path, mapped: bool) -> Result<Bytes> {
    if mapped {
        map_file(path)
    } else {
        Ok(Bytes::from(std::fs::read(path)?))
    }
}

fn load(path: &Path, mapped: bool) -> Result<ModelProto> {
    let bytes = open(path, mapped)?;
    // Mapped: one mapping per external file for the whole load, however
    // many tensors it holds. Dropped on return; the tensors keep it alive.
    let mut maps: Option<HashMap<PathBuf, Bytes>> = mapped.then(HashMap::new);
    let mut model = ModelProto::decode(bytes)
        .map_err(|e| TurbonnxError::Model(format!("invalid ONNX model: {e}")))?;

    // A bare file name has an empty parent, which `canonicalize` rejects.
    let model_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_model_dir = model_dir.canonicalize()?;

    if let Some(graph) = model.graph.as_mut() {
        inline_external_data_in_graph(graph, model_dir, &canonical_model_dir, maps.as_mut())?;
    }

    Ok(model)
}

/// The mapped external files of one `load`, by canonical path; `None` on
/// the heap path.
type Maps<'m> = Option<&'m mut HashMap<PathBuf, Bytes>>;

fn inline_external_data_in_graph(
    graph: &mut GraphProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
    mut maps: Maps<'_>,
) -> Result<()> {
    for tensor in &mut graph.initializer {
        inline_external_data_in_tensor(
            tensor,
            model_dir,
            canonical_model_dir,
            maps.as_deref_mut(),
        )?;
    }
    for sparse in &mut graph.sparse_initializer {
        if let Some(values) = sparse.values.as_mut() {
            inline_external_data_in_tensor(
                values,
                model_dir,
                canonical_model_dir,
                maps.as_deref_mut(),
            )?;
        }
        if let Some(indices) = sparse.indices.as_mut() {
            inline_external_data_in_tensor(
                indices,
                model_dir,
                canonical_model_dir,
                maps.as_deref_mut(),
            )?;
        }
    }
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            for t in attr.t.iter_mut().chain(attr.tensors.iter_mut()) {
                inline_external_data_in_tensor(
                    t,
                    model_dir,
                    canonical_model_dir,
                    maps.as_deref_mut(),
                )?;
            }
            if let Some(subgraph) = attr.g.as_mut() {
                inline_external_data_in_graph(
                    subgraph,
                    model_dir,
                    canonical_model_dir,
                    maps.as_deref_mut(),
                )?;
            }
            for subgraph in &mut attr.graphs {
                inline_external_data_in_graph(
                    subgraph,
                    model_dir,
                    canonical_model_dir,
                    maps.as_deref_mut(),
                )?;
            }
        }
    }
    Ok(())
}

fn inline_external_data_in_tensor(
    tensor: &mut TensorProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
    maps: Maps<'_>,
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
    let (canonical_target, file) = open_external_data(location, model_dir, canonical_model_dir)?;

    let range = |file_len: usize| {
        // A u64 that does not fit this target's usize (32-bit) is out of range, not truncated.
        let too_big = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
        let start = too_big(offset);
        let end = match length {
            Some(len) => start.saturating_add(too_big(len)),
            None => file_len,
        };
        if start > end || end > file_len {
            return Err(TurbonnxError::Model(format!(
                "external_data range {start}..{end} out of bounds for '{location}' ({file_len} bytes)"
            )));
        }
        Ok(start..end)
    };

    tensor.raw_data = match maps {
        Some(maps) => {
            let file_bytes = match maps.entry(canonical_target) {
                Entry::Occupied(e) => e.get().clone(),
                Entry::Vacant(e) => {
                    let mapped = map_open_file(&file)?;
                    e.insert(mapped).clone()
                }
            };
            file_bytes.slice(range(file_bytes.len())?)
        }
        // The heap path reads only the tensor's own range, so a file of many
        // tensors is never read whole once per tensor.
        None => {
            let mut file = file;
            let r = range(usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX))?;
            file.seek(SeekFrom::Start(r.start as u64))?;
            let mut buf = vec![0u8; r.len()];
            file.read_exact(&mut buf)?;
            Bytes::from(buf)
        }
    };
    tensor.data_location = tensor_proto::DataLocation::Default as i32;
    tensor.external_data.clear();

    Ok(())
}

/// Opens `location`, relative to `model_dir`, once its canonical path lies
/// inside `canonical_model_dir` and names a regular file, and then checks the
/// opened file again: a regular file, with no other hard link, whose canonical
/// path still lies inside the directory and names this same file (device and
/// inode). Returns that path and the open file, which is what is read or
/// mapped, so nothing can be swapped in between the check and the read.
/// Off Unix there is no hard-link or device-and-inode check: only the path
/// checks before and after the open.
fn open_external_data(
    location: &str,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<(PathBuf, std::fs::File)> {
    let outside = || {
        TurbonnxError::Model(format!(
            "external_data location '{location}' is outside the model directory"
        ))
    };
    let rel_path = Path::new(location);
    for component in rel_path.components() {
        if matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(outside());
        }
    }

    let resolved = model_dir.join(rel_path);
    let not_a_file = || {
        TurbonnxError::Model(format!(
            "external_data location '{location}' is not a regular file"
        ))
    };
    // Checked before the open, so nothing outside the directory and no device or FIFO is
    // opened, unless the path is swapped between this check and the open. On Unix the open
    // (`open_beneath`) follows no link on the path, so a link swapped in since fails it; a
    // FIFO swapped in opens without blocking, and the checks on the opened file below refuse
    // it. Elsewhere the checks on the opened file are what refuse a swap.
    let canonical_target = resolved.canonicalize()?;
    if !canonical_target.starts_with(canonical_model_dir) {
        return Err(outside());
    }
    if !std::fs::metadata(&canonical_target)?.is_file() {
        return Err(not_a_file());
    }
    #[cfg(unix)]
    let file = open_beneath(model_dir, rel_path).map_err(|e| match e.raw_os_error() {
        Some(libc::ELOOP | libc::ENOTDIR) => TurbonnxError::Model(format!(
            "external_data location '{location}' has a symbolic link on its path, which \
             turbonnx does not follow inside a model directory; put the file itself there"
        )),
        _ => e.into(),
    })?;
    #[cfg(not(unix))]
    let file = std::fs::File::open(&canonical_target)?;
    let meta = file.metadata()?;
    // A directory or device is never tensor data either.
    if !meta.is_file() {
        return Err(not_a_file());
    }
    let canonical_target = resolved.canonicalize()?;
    if !canonical_target.starts_with(canonical_model_dir) {
        return Err(outside());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' has another hard link, which may lie \
                 outside the model directory; copy the file into the model directory (`cp`, \
                 not `ln`) so it has a single link"
            )));
        }
        let named = std::fs::metadata(&canonical_target)?;
        if (named.dev(), named.ino()) != (meta.dev(), meta.ino()) {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' changed while it was opened"
            )));
        }
    }
    Ok((canonical_target, file))
}

/// Opens `rel` (relative, with no `..`: `open_external_data` checks) for reading, beneath the
/// directory `dir`, one component at a time from a handle on `dir`, following no symbolic
/// link: each directory with `O_NOFOLLOW | O_DIRECTORY`, the last component with
/// `O_NOFOLLOW | O_NONBLOCK`. A link anywhere on the path, even one swapped in while this
/// runs, fails the open (`ELOOP`, or `ENOTDIR` for a directory) instead of reaching its
/// target, and a FIFO does not block it.
#[cfg(unix)]
fn open_beneath(dir: &Path, rel: &Path) -> std::io::Result<std::fs::File> {
    use std::ffi::{CString, OsStr};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;

    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
    let open_at = |at: &OwnedFd, name: &OsStr, flags: libc::c_int| {
        let name = CString::new(name.as_bytes()).map_err(|_| invalid())?;
        // SAFETY: `at` is an open directory and `name` is NUL-terminated. There is no
        // O_CREAT, so no mode argument.
        let fd = unsafe {
            libc::openat(
                at.as_raw_fd(),
                name.as_ptr(),
                flags | libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `fd` was just opened here, and nothing else owns it.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    };
    let names: Vec<&OsStr> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();
    let (last, dirs) = names.split_last().ok_or_else(invalid)?;
    let mut at: OwnedFd = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(dir)?
        .into();
    for name in dirs {
        at = open_at(&at, name, libc::O_DIRECTORY)?;
    }
    Ok(open_at(&at, last, libc::O_NONBLOCK)?.into())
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

/// How many model files are mapped right now: 0 whenever no
/// `Session::from_path` call is in progress. Process-wide: a test that
/// asserts it must hold whatever lock serialises its binary's
/// `from_path` calls.
#[doc(hidden)]
pub fn live_mappings() -> usize {
    mapped().len()
}

/// Maps `path` read-only; the returned `Bytes` (and every slice of it)
/// keeps the mapping alive.
fn map_file(path: &Path) -> Result<Bytes> {
    map_open_file(&std::fs::File::open(path)?)
}

/// `map_file` for a file already open.
fn map_open_file(file: &std::fs::File) -> Result<Bytes> {
    // SAFETY: the mapping is read-only; it is undefined behaviour only if
    // another process truncates or rewrites the file while it is mapped,
    // the same contract as any mmap-based loader. The only caller chain is
    // `Session::from_path`, which closes the mapping before it returns.
    let mmap = unsafe { memmap2::Mmap::map(file)? };
    if mmap.is_empty() {
        return Ok(Bytes::new());
    }
    let start = mmap.as_ptr() as usize;
    mapped().push((start, start + mmap.len()));
    Ok(Bytes::from_owner(MappedFile(mmap)))
}

/// Hands the pages under `bytes` back to the OS when `bytes` lies in a file
/// `map_file` mapped, so they stop counting towards RSS; a later read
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
    // MADV_DONTNEED evicts. Note MS_INVALIDATE drops the pages from the
    // shared file cache too, so the next load of this model reads disk.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A FIFO at `path` (`mkfifo`: opened without `O_NONBLOCK`, it would block).
    #[cfg(unix)]
    fn fifo(path: &Path) {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a NUL-terminated path.
        assert_eq!(
            unsafe { libc::mkfifo(c.as_ptr(), 0o600) },
            0,
            "mkfifo {path:?}"
        );
    }

    /// `open_beneath` follows no symbolic link, in the last component or in a directory on
    /// the path, whether it points out of the directory or within it: the open fails before
    /// it reaches the target (here a FIFO, which the open would return a handle on). A path
    /// with no link opens, nested or not.
    #[cfg(unix)]
    #[test]
    fn open_beneath_follows_no_link_on_the_path() {
        let root = tempfile::tempdir().unwrap();
        let (model, out) = (root.path().join("model"), root.path().join("out"));
        for d in [&model, &out, &model.join("a/b")] {
            std::fs::create_dir_all(d).unwrap();
        }
        fifo(&out.join("w.bin"));
        fifo(&model.join("a/b/w.bin"));
        std::fs::write(model.join("a/b/plain.bin"), [0u8; 4]).unwrap();
        std::os::unix::fs::symlink(&out, model.join("to_out")).unwrap();
        std::os::unix::fs::symlink(model.join("a"), model.join("to_a")).unwrap();
        std::os::unix::fs::symlink("b", model.join("a/to_b")).unwrap();
        std::os::unix::fs::symlink("b/plain.bin", model.join("a/last")).unwrap();

        for rel in [
            "to_out/w.bin",
            "to_a/b/w.bin",
            "a/to_b/w.bin",
            "a/to_b/plain.bin",
            "a/last",
        ] {
            let err = open_beneath(&model, Path::new(rel)).expect_err(rel);
            assert!(
                matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)),
                "{rel}: {err}"
            );
        }
        for rel in ["a/b/plain.bin", "./a/b/plain.bin", "a/b/w.bin"] {
            open_beneath(&model, Path::new(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
        }
    }

    /// The `Rss:` of the `/proc/self/smaps` block whose range holds `addr`.
    fn smaps_rss_bytes(smaps: &str, addr: usize) -> Option<u64> {
        let mut inside = false;
        for line in smaps.lines() {
            let head = line.split_whitespace().next().unwrap_or("");
            if let Some((lo, hi)) = head.split_once('-')
                && let (Ok(lo), Ok(hi)) =
                    (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
            {
                inside = lo <= addr && addr < hi;
            } else if inside && let Some(kb) = line.strip_prefix("Rss:") {
                return kb
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|k| k * 1024);
            }
        }
        None
    }

    /// Resident bytes of the mapping `bytes` lies in (all of it).
    #[cfg(target_os = "linux")]
    fn resident_bytes(bytes: &[u8]) -> u64 {
        // mincore reports the page cache on Linux, not this process's page
        // table, so it would still say "resident" after MADV_DONTNEED.
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("smaps");
        smaps_rss_bytes(&smaps, bytes.as_ptr() as usize).expect("mapping in smaps")
    }

    /// Resident bytes of `bytes` (whole pages).
    #[cfg(target_vendor = "apple")]
    fn resident_bytes(bytes: &[u8]) -> u64 {
        let page = page_size();
        let pages = bytes.len().div_ceil(page);
        let mut vec = vec![0 as libc::c_char; pages];
        // SAFETY: `bytes` is a live, page-aligned mapping; `vec` has one
        // byte per page of it.
        let rc = unsafe { libc::mincore(bytes.as_ptr().cast(), bytes.len(), vec.as_mut_ptr()) };
        assert_eq!(rc, 0, "mincore failed");
        vec.iter()
            .filter(|&&v| v & libc::MINCORE_INCORE as libc::c_char != 0)
            .count() as u64
            * page as u64
    }

    #[test]
    fn smaps_rss_is_read_from_the_block_holding_the_address() {
        let smaps = "\
1000-2000 r--p 00000000 08:01 1 /a
Size:                  4 kB
Rss:                   4 kB
7f0000000000-7f0002000000 r--s 00000000 08:01 2 /model.onnx
Size:              32768 kB
Rss:               16384 kB
";
        assert_eq!(smaps_rss_bytes(smaps, 0x7f0000001000), Some(16384 * 1024));
        assert_eq!(smaps_rss_bytes(smaps, 0x1800), Some(4096));
        assert_eq!(smaps_rss_bytes(smaps, 0x3000), None);
    }

    /// Deterministic guard for `release_pages`: map a 32 MiB file, fault
    /// every page in, release the middle half, and the mapping's residency
    /// must fall by (nearly) that half -- while the bytes still read back.
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[test]
    fn release_pages_evicts_the_range_from_residency() {
        use std::io::Write;
        const LEN: usize = 32 << 20;
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("weights.bin");
        let mut file = std::fs::File::create(&path).expect("create");
        let data: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
        file.write_all(&data).expect("write");
        file.sync_all().expect("sync");
        drop(file);

        let bytes = map_file(&path).expect("map");
        let page = page_size();
        let touched: u64 = (0..LEN).step_by(page).map(|i| u64::from(bytes[i])).sum();
        std::hint::black_box(touched);
        let before = resident_bytes(&bytes);
        assert!(
            before >= (LEN as u64) * 9 / 10,
            "only {before} of {LEN} bytes faulted in"
        );

        let (lo, hi) = (LEN / 4, LEN / 4 * 3);
        release_pages(&bytes[lo..hi]);
        let after = resident_bytes(&bytes);
        let released = before.saturating_sub(after);
        assert!(
            released >= (hi - lo) as u64 * 9 / 10,
            "release_pages freed {released} of {} bytes (resident {before} -> {after})",
            hi - lo
        );
        assert_eq!(
            bytes[lo + 7],
            ((lo + 7) % 251) as u8,
            "released pages read back"
        );
        // Dropping the last slice unmaps the file and unlists it.
        let addr = bytes.as_ptr() as usize;
        let listed = || mapped().iter().any(|&(s, e)| s <= addr && addr < e);
        assert!(listed());
        drop(bytes);
        assert!(!listed());
    }

    /// Every tensor of one external file is a slice of one mapping of it
    /// (not one mapping per tensor), at its own offset.
    #[test]
    fn mapped_load_maps_each_external_file_once() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("w.bin"), (0..16u8).collect::<Vec<_>>()).unwrap();
        let entry = |key: &str, value: &str| StringStringEntryProto {
            key: key.to_string(),
            value: value.to_string(),
        };
        let external = |name: &str, offset: &str| TensorProto {
            name: name.to_string(),
            data_type: 2, // UINT8
            dims: vec![8],
            data_location: 1,
            external_data: vec![
                entry("location", "w.bin"),
                entry("offset", offset),
                entry("length", "8"),
            ],
            ..Default::default()
        };
        let model = ModelProto {
            ir_version: 10,
            graph: Some(GraphProto {
                initializer: vec![external("a", "0"), external("b", "8")],
                ..Default::default()
            }),
            ..Default::default()
        };
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, model.encode_to_vec()).unwrap();
        let loaded = load_model_mapped(&path).expect("load");
        let init = &loaded.graph.as_ref().unwrap().initializer;
        assert_eq!(&init[1].raw_data[..], &(8..16u8).collect::<Vec<_>>()[..]);
        assert_eq!(
            init[0].raw_data.as_ptr().wrapping_add(8),
            init[1].raw_data.as_ptr(),
            "both tensors read one mapping"
        );
    }
}
