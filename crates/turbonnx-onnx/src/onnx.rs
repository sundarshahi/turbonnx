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
/// copy. Crate-private: only `Session::from_path` and `ModelInfo::from_path`
/// call it, and each drops the model, and with it the mapping, before returning. A file truncated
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

fn decode(bytes: impl prost::bytes::Buf) -> Result<ModelProto> {
    ModelProto::decode(bytes).map_err(|e| TurbonnxError::Model(format!("invalid ONNX model: {e}")))
}

/// Decodes a model held in memory, for `Session::from_bytes`. A tensor stored as external
/// data is refused: with no file, there is no directory to read it from.
pub(crate) fn decode_model(bytes: &[u8]) -> Result<ModelProto> {
    let mut model = decode(bytes)?;
    if let Some(graph) = model.graph.as_mut() {
        for_each_tensor(graph, &mut |t| {
            if t.data_location() != tensor_proto::DataLocation::External {
                return Ok(());
            }
            Err(TurbonnxError::Model(format!(
                "tensor '{}' is stored as external data, which a model loaded from bytes has \
                 no directory to read from: load it with Session::from_path, or save the \
                 model with its data inside",
                t.name
            )))
        })?;
    }
    Ok(model)
}

fn load(path: &Path, mapped: bool) -> Result<ModelProto> {
    let mut model = decode(open(path, mapped)?)?;

    // A bare file name has an empty parent, which `canonicalize` rejects.
    let model_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut ext = ExternalData {
        dir: model_dir,
        canonical_dir: model_dir.canonicalize()?,
        #[cfg(unix)]
        dir_fd: None,
        // Mapped: one mapping per external file for the whole load, however
        // many tensors it holds. Dropped on return; the tensors keep it alive.
        maps: mapped.then(HashMap::new),
    };

    if let Some(graph) = model.graph.as_mut() {
        for_each_tensor(graph, &mut |t| inline_external_data_in_tensor(t, &mut ext))?;
    }

    Ok(model)
}

/// Where one `load` finds its external data.
struct ExternalData<'p> {
    /// The model's directory, as given.
    dir: &'p Path,
    /// Its canonical path, which every external file must lie inside.
    canonical_dir: PathBuf,
    /// A handle on `dir`, opened at the first external tensor and reused for every other
    /// one, that `open_beneath` walks from.
    #[cfg(unix)]
    dir_fd: Option<std::os::fd::OwnedFd>,
    /// The mapped external files, by canonical path; `None` on the heap path.
    maps: Option<HashMap<PathBuf, Bytes>>,
}

/// Calls `f` on every tensor of `graph` that may be stored as external data: each
/// initializer, a sparse initializer's values and indices, and each tensor-valued node
/// attribute (a Constant's `value`), in every subgraph too.
fn for_each_tensor(
    graph: &mut GraphProto,
    f: &mut impl FnMut(&mut TensorProto) -> Result<()>,
) -> Result<()> {
    for tensor in &mut graph.initializer {
        f(tensor)?;
    }
    for sparse in &mut graph.sparse_initializer {
        for t in sparse.values.iter_mut().chain(sparse.indices.iter_mut()) {
            f(t)?;
        }
    }
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            for t in attr.t.iter_mut().chain(attr.tensors.iter_mut()) {
                f(t)?;
            }
            for subgraph in attr.g.iter_mut().chain(attr.graphs.iter_mut()) {
                for_each_tensor(subgraph, f)?;
            }
        }
    }
    Ok(())
}

fn inline_external_data_in_tensor(
    tensor: &mut TensorProto,
    ext: &mut ExternalData<'_>,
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
    let (canonical_target, file) = open_external_data(location, ext)?;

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

    tensor.raw_data = match ext.maps.as_mut() {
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

/// Opens `location`, relative to the model's directory, once its canonical path lies
/// inside that directory's canonical path and names a regular file, and then checks the
/// opened file again: a regular file, with no other hard link, whose canonical
/// path still lies inside the directory and names this same file (device and
/// inode). Returns that path and the open file, which is what is read or
/// mapped, so nothing can be swapped in between the check and the read.
/// On Windows the volume serial number and 128-bit file id stand in for
/// device and inode. Elsewhere there is no hard-link or device-and-inode check: only
/// the path checks before and after the open.
fn open_external_data(
    location: &str,
    ext: &mut ExternalData<'_>,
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

    let resolved = ext.dir.join(rel_path);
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
    if !canonical_target.starts_with(&ext.canonical_dir) {
        return Err(outside());
    }
    if !std::fs::metadata(&canonical_target)?.is_file() {
        return Err(not_a_file());
    }
    #[cfg(unix)]
    let file = {
        let dir_fd = match ext.dir_fd.take() {
            Some(fd) => fd,
            None => open_dir(ext.dir)?,
        };
        open_beneath(ext.dir_fd.insert(dir_fd), rel_path).map_err(|e| match e.raw_os_error() {
            Some(n) if is_link_refusal(n) => TurbonnxError::Model(format!(
                "external_data location '{location}' is a symbolic link, which turbonnx does \
                 not follow inside a model directory; put the file itself there"
            )),
            // What a link opened as a directory gives, and what a directory swapped for a
            // file while this runs gives.
            Some(libc::ENOTDIR) => TurbonnxError::Model(format!(
                "external_data location '{location}' has a symbolic link or a changed directory \
                 on its path (turbonnx follows no link inside a model directory); put the file \
                 itself there"
            )),
            _ => e.into(),
        })?
    };
    #[cfg(not(unix))]
    let file = std::fs::File::open(&canonical_target)?;
    let meta = file.metadata()?;
    // A directory or device is never tensor data either.
    if !meta.is_file() {
        return Err(not_a_file());
    }
    let canonical_target = resolved.canonicalize()?;
    if !canonical_target.starts_with(&ext.canonical_dir) {
        return Err(outside());
    }
    // The opened file's link count and (device, inode), and the (device, inode) the name
    // holds now.
    #[cfg(unix)]
    let (links, opened, named) = {
        use std::os::unix::fs::MetadataExt;
        let named = std::fs::metadata(&canonical_target)?;
        let ids = (meta.dev(), meta.ino());
        (meta.nlink(), ids, (named.dev(), named.ino()))
    };
    #[cfg(windows)]
    let (links, opened, named) = {
        let (links, opened) = file_identity(&file)?;
        let named = file_identity(&std::fs::File::open(&canonical_target)?)?.1;
        (links, opened, named)
    };
    #[cfg(any(unix, windows))]
    {
        if links > 1 {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' has another hard link, which may lie \
                 outside the model directory; copy the file into the model directory (`cp`, \
                 not `ln`) so it has a single link"
            )));
        }
        if named != opened {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' changed while it was opened"
            )));
        }
    }
    Ok((canonical_target, file))
}

/// An open file's link count and (volume serial number, file id): Windows' device and inode.
/// The id is FileIdInfo's 128-bit one, unique on ReFS too, where the filesystem has it (NTFS
/// and ReFS), else the 64-bit file index (FAT and exFAT). turbonnx-onnx (onnx.rs) and
/// turbonnx-llm (fetch/paths.rs) each hold this same copy: neither crate depends on the other,
/// and no crate both depend on is a home for file checks.
// Compile-checked only by CI's windows cell (no Windows std on the development host).
#[cfg(windows)]
fn file_identity(file: &std::fs::File) -> std::io::Result<(u64, (u64, u128))> {
    let (links, by_index) = file_index(file)?;
    Ok((links, file_id_128(file).unwrap_or(by_index)))
}

/// The link count and (volume serial number, 64-bit file index) from
/// `GetFileInformationByHandle`, which every Windows filesystem answers.
#[cfg(windows)]
fn file_index(file: &std::fs::File) -> std::io::Result<(u64, (u64, u128))> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle stays open for the call, which writes only the plain struct `info`.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let index = (u128::from(info.nFileIndexHigh) << 32) | u128::from(info.nFileIndexLow);
    let volume = u64::from(info.dwVolumeSerialNumber);
    Ok((info.nNumberOfLinks.into(), (volume, index)))
}

/// (volume serial number, 128-bit file id) from `FileIdInfo`; `None` where the filesystem
/// does not answer it.
#[cfg(windows)]
fn file_id_128(file: &std::fs::File) -> Option<(u64, u128)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
    };
    let mut id = FILE_ID_INFO::default();
    // SAFETY: the handle stays open for the call, which writes only `id`, within the size
    // passed with it.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut id).cast(),
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    } != 0;
    ok.then(|| {
        (
            id.VolumeSerialNumber,
            u128::from_le_bytes(id.FileId.Identifier),
        )
    })
}

/// The errno an `O_NOFOLLOW` open of a symbolic link fails with: `ELOOP`, or `EMLINK` on
/// FreeBSD.
#[cfg(unix)]
fn is_link_refusal(errno: i32) -> bool {
    errno == libc::ELOOP || (cfg!(target_os = "freebsd") && errno == libc::EMLINK)
}

/// The flags that open a directory as a handle to look names up in. `O_PATH` (Linux) and
/// `O_SEARCH` (Apple, FreeBSD, NetBSD) need only search (x) permission on it, as a plain path
/// open does; elsewhere `O_RDONLY` also needs read permission.
#[cfg(any(target_os = "linux", target_os = "android"))]
const DIR_SEARCH: libc::c_int = libc::O_PATH | libc::O_DIRECTORY;
#[cfg(any(target_vendor = "apple", target_os = "freebsd", target_os = "netbsd"))]
const DIR_SEARCH: libc::c_int = libc::O_SEARCH | libc::O_DIRECTORY;
#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd"
    ))
))]
const DIR_SEARCH: libc::c_int = libc::O_RDONLY | libc::O_DIRECTORY;

/// `openat(at, name, flags | O_CLOEXEC)`.
#[cfg(unix)]
fn open_at(
    at: std::os::fd::RawFd,
    name: &std::ffi::OsStr,
    flags: libc::c_int,
) -> std::io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(name.as_bytes())
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    // SAFETY: `name` is NUL-terminated and `at` is an open directory or `AT_FDCWD`. There
    // is no O_CREAT, so no mode argument.
    let fd = unsafe { libc::openat(at, name.as_ptr(), flags | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just opened here, and nothing else owns it.
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

/// A handle on the directory `dir` for `open_beneath` to walk from (a link at `dir` itself
/// is followed: it is where the caller put the model).
#[cfg(unix)]
fn open_dir(dir: &Path) -> std::io::Result<std::os::fd::OwnedFd> {
    open_at(libc::AT_FDCWD, dir.as_os_str(), DIR_SEARCH)
}

/// Opens `rel`, a relative path, for reading beneath the directory `dir` (from `open_dir`),
/// one component at a time, following no symbolic link: each directory with
/// `DIR_SEARCH | O_NOFOLLOW`, the last component with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`.
/// A link anywhere on the path, even one swapped in while this runs, fails the open
/// (`ENOTDIR` for a directory, `is_link_refusal` for the last component) instead of
/// reaching its target, and a FIFO does not block it. A `..`, root or prefix component is
/// refused (`InvalidInput`); `.` is skipped.
#[cfg(unix)]
fn open_beneath(dir: &std::os::fd::OwnedFd, rel: &Path) -> std::io::Result<std::fs::File> {
    use std::os::fd::AsRawFd;

    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
    let mut names = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(name) => names.push(name),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(invalid());
            }
        }
    }
    let (last, dirs) = names.split_last().ok_or_else(invalid)?;
    let mut owned = None;
    for name in dirs {
        let at = owned.as_ref().unwrap_or(dir).as_raw_fd();
        owned = Some(open_at(at, name, DIR_SEARCH | libc::O_NOFOLLOW)?);
    }
    let at = owned.as_ref().unwrap_or(dir).as_raw_fd();
    let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK;
    Ok(open_at(at, last, flags)?.into())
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

    /// The fallback that FAT and exFAT get (CI's runner is NTFS, so it is called directly): a
    /// hard link reads two links and the same index as its file, another file a different one.
    #[cfg(windows)]
    #[test]
    fn file_index_tells_links_and_files_apart() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, c) = (
            dir.path().join("a"),
            dir.path().join("b"),
            dir.path().join("c"),
        );
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&c, b"c").unwrap();
        std::fs::hard_link(&a, &b).unwrap();
        let read = |p: &std::path::Path| file_index(&std::fs::File::open(p).unwrap()).unwrap();
        let (links_a, id_a) = read(&a);
        assert_eq!(links_a, 2);
        assert_eq!(read(&b).1, id_a);
        let (links_c, id_c) = read(&c);
        assert_eq!(links_c, 1);
        assert_ne!(id_c, id_a);
        let both = file_identity(&std::fs::File::open(&a).unwrap()).unwrap();
        assert_eq!(both.0, 2, "the link count comes from the index call");
    }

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
        let dir = open_dir(&model).unwrap();

        for rel in [
            "to_out/w.bin",
            "to_a/b/w.bin",
            "a/to_b/w.bin",
            "a/to_b/plain.bin",
            "a/last",
        ] {
            let err = open_beneath(&dir, Path::new(rel)).expect_err(rel);
            let n = err.raw_os_error().unwrap_or_default();
            assert!(n == libc::ENOTDIR || is_link_refusal(n), "{rel}: {err}");
        }
        for rel in ["a/b/plain.bin", "./a/b/plain.bin", "a/b/w.bin"] {
            open_beneath(&dir, Path::new(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
        }
        // Refused on its own, not left to the caller's check.
        for rel in ["../out/w.bin", "a/../a/b/plain.bin", "/etc/hosts", ""] {
            let err = open_beneath(&dir, Path::new(rel)).expect_err(rel);
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{rel}: {err}");
        }
    }

    /// A directory the user may search but not list (mode 0311) opens on the walk, as it does
    /// on a plain path open: `open_dir` and every directory component take a search handle.
    /// Skipped as root, whom the mode does not stop. Only where `DIR_SEARCH` is a search
    /// handle: elsewhere it needs read permission too.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd"
    ))]
    #[test]
    fn open_beneath_needs_only_search_permission_on_directories() {
        use std::os::unix::fs::PermissionsExt;
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("model");
        std::fs::create_dir_all(model.join("a/b")).unwrap();
        std::fs::write(model.join("a/b/plain.bin"), [7u8; 4]).unwrap();
        let search_only = std::fs::Permissions::from_mode(0o311);
        let restore = std::fs::Permissions::from_mode(0o755);
        for d in [&model.join("a"), &model] {
            std::fs::set_permissions(d, search_only.clone()).unwrap();
        }
        assert!(
            std::fs::read_dir(&model).is_err(),
            "0311 must refuse listing"
        );
        let got = open_dir(&model).and_then(|dir| open_beneath(&dir, Path::new("a/b/plain.bin")));
        for d in [&model, &model.join("a")] {
            std::fs::set_permissions(d, restore.clone()).unwrap();
        }
        let mut bytes = Vec::new();
        got.expect("search-only directories on the path")
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes, [7u8; 4]);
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
