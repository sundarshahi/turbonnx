//! Repo id and server path checks, the destination lock, the record of the
//! files fetch wrote, and the free-disk guard.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, Metadata, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Map, Value, json};
use turbonnx_core::{Result, TurbonnxError};

use super::{INDEX_FILE, NON_WEIGHT_FILES, is_root_safetensors, sha256_file};
use crate::path_error;

const LOCK_FILE: &str = ".turbonnx-fetch.lock";
pub(super) const MANIFEST_FILE: &str = ".turbonnx-fetch.json";
/// How long [`prepare_dest`] waits for a held lock before it fails.
const LOCK_WAIT: Duration = Duration::from_secs(1);

/// `owner/name`, each part `[A-Za-z0-9._-]+`, not starting with `.` or `-`,
/// and no `..` anywhere.
pub(super) fn check_repo_id(repo: &str) -> Result<()> {
    let ok_part = |part: &str| {
        !part.is_empty()
            && !part.starts_with(['.', '-'])
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    match repo.split_once('/') {
        Some((owner, name)) if ok_part(owner) && ok_part(name) && !repo.contains("..") => Ok(()),
        _ => Err(TurbonnxError::Model(format!(
            "invalid repo id {repo:?}: expected owner/name"
        ))),
    }
}

/// A server-listed path must be relative and made only of plain names, so
/// joined onto the destination it stays inside it; no `:` either, which on
/// NTFS names a stream of another file.
pub(super) fn check_remote_path(path: &str) -> Result<()> {
    let plain = !path.is_empty()
        && !path.contains(['\\', ':'])
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    if plain {
        Ok(())
    } else {
        Err(TurbonnxError::Model(format!(
            "unsafe file path from server: {path:?}"
        )))
    }
}

/// Creates `dest` and takes an OS lock on its lock file, waiting up to [`LOCK_WAIT`] for it; a
/// second fetch into it fails while the returned file is open, and so does one that starts
/// while [`add_stamps`] holds the lock for longer than that.
/// The kernel drops the lock when the process ends, however it ends, so the file stays
/// (unlinking a locked file would let a waiter lock a dead inode). A symlink at the lock file's
/// name is refused, not followed.
pub(super) fn prepare_dest(dest: &Path) -> Result<(PathBuf, File)> {
    fs::create_dir_all(dest)?;
    let dest = dest.canonicalize()?;
    let path = dest.join(LOCK_FILE);
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    let lock = no_follow(&mut options)
        .open(&path)
        .map_err(|e| path_error(&path, e))?;
    // A process spawned by any thread while a fetch holds the lock shares it until that
    // process execs, so a lock can outlive its fetch by a moment: wait that out.
    let deadline = Instant::now() + LOCK_WAIT;
    let mut tried = lock.try_lock();
    while matches!(tried, Err(TryLockError::WouldBlock)) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
        tried = lock.try_lock();
    }
    match tried {
        Ok(()) => Ok((dest, lock)),
        Err(TryLockError::WouldBlock) => Err(TurbonnxError::Io(io::Error::other(format!(
            "another turbonnx fetch is writing to {}, or a prompt-cache fingerprint is \
             recording its files' stamps there for a moment; try again once it is done",
            dest.display()
        )))),
        Err(TryLockError::Error(e)) => Err(path_error(&path, e)),
    }
}

/// A name fetch writes: a non-weight file, the index or a root safetensors file, in any case
/// (a case-insensitive disk holds `Config.json` where `config.json` would go).
fn is_managed(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    NON_WEIGHT_FILES.contains(&name.as_str()) || name == INDEX_FILE || is_root_safetensors(&name)
}

/// `options` refusing to open a symlink at the last path component (unix; elsewhere unchanged).
pub(super) fn no_follow(options: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(
        options,
        rustix::fs::OFlags::NOFOLLOW.bits() as i32,
    );
    options
}

/// `meta` (of `path`, not followed) is a regular file with no other hard link, so writing it
/// changes no other name.
pub(super) fn is_own_file(path: &Path, meta: &Metadata) -> bool {
    meta.is_file() && single_link(meta, || File::open(path))
}

/// [`is_own_file`] for the file `file` has open, read from its handle rather than a name.
pub(super) fn is_own_open_file(file: &File) -> io::Result<bool> {
    let meta = file.metadata()?;
    Ok(meta.is_file() && single_link(&meta, || file.try_clone()))
}

/// A regular file's link count is 1: from `meta` on Unix, from the handle `open` gives on
/// Windows (a file that can't be read is not taken as single), and taken as 1 elsewhere.
fn single_link(meta: &Metadata, open: impl FnOnce() -> io::Result<File>) -> bool {
    #[cfg(unix)]
    let single = {
        let _ = open;
        std::os::unix::fs::MetadataExt::nlink(meta) == 1
    };
    #[cfg(windows)]
    let single = {
        let _ = meta;
        open()
            .and_then(|f| file_identity(&f))
            .is_ok_and(|(links, _)| links == 1)
    };
    #[cfg(not(any(unix, windows)))]
    let single = {
        let _ = (meta, open);
        true
    };
    single
}

/// Creates `path` empty and new: whatever is at the name (a symlink, a hard link, an older
/// file) is removed first, and `create_new` (`O_EXCL`) never follows a link.
pub(super) fn create_new(path: &Path) -> Result<File> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(path_error(path, e)),
        _ => {}
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| path_error(path, e))
}

/// What a name held when fetch checked it: device, inode, size and modification time.
type Identity = (u64, u128, u64, Option<SystemTime>);

fn identity(path: &Path, meta: &Metadata) -> Identity {
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        let _ = path;
        (meta.dev(), u128::from(meta.ino()))
    };
    // A file whose id can't be read keeps (0, 0); its size and modification time still count.
    #[cfg(windows)]
    let (dev, ino) = if meta.is_file() {
        File::open(path)
            .and_then(|f| file_identity(&f))
            .map_or((0, 0), |(_, id)| id)
    } else {
        (0, 0)
    };
    #[cfg(not(any(unix, windows)))]
    let (dev, ino) = {
        let _ = path;
        (0, 0)
    };
    (dev, ino, meta.len(), meta.modified().ok())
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

/// A file's device, inode and status-change time (seconds, nanoseconds). User tools cannot set
/// ctime back, and replacing a file (`cp -p` over it, `mv` onto it, any write) changes it.
/// On a filesystem with coarse timestamps (1 s on HFS+ and ext3) a write within the same tick
/// as the recorded stamp keeps the ctime; the inode and size still have to match.
pub(super) type Stamp = (u64, u64, i64, i64);

/// `None` where the platform has no inode or ctime: such a file is always hashed.
pub(super) fn stamp(meta: &Metadata) -> Option<Stamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some((meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()))
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        None
    }
}

/// A recorded file: its size and sha256 when written and, once known, its [`Stamp`] then.
#[derive(Debug, Clone)]
pub(super) struct Entry {
    pub(super) size: u64,
    pub(super) sha256: String,
    pub(super) stamp: Option<Stamp>,
}

/// The files fetch wrote in a destination, each with the size and sha256 it had when written,
/// and what this fetch found at the names it may replace or remove.
pub(super) struct Record {
    dest: PathBuf,
    files: BTreeMap<String, Entry>,
    /// The recorded files `claim` verified, as they were then; any other name must be empty.
    seen: HashMap<String, Identity>,
    /// Recorded files whose sha256 is the listing's, so they need no download.
    known_good: HashSet<String>,
}

impl Record {
    pub(super) fn is_known_good(&self, name: &str) -> bool {
        self.known_good.contains(name)
    }

    /// Refuses unless `name` is empty or still holds the recorded file `claim` verified. The
    /// lookup goes through the disk's own name rules, so a name it folds onto `name` (any
    /// case, a Kelvin sign for `K`) is found, and so is a file that appeared during the fetch.
    pub(super) fn check(&self, name: &str) -> Result<()> {
        let path = self.dest.join(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(path_error(&path, e)),
            Ok(meta) if self.seen.get(name) == Some(&identity(&path, &meta)) => Ok(()),
            Ok(_) => refuse_if_any(
                &self.dest,
                vec![name.to_string()],
                "a file that turbonnx fetch did not write, or that changed during the fetch",
            ),
        }
    }

    /// Removes the verified recorded file at `name`, if any, after [`Record::check`].
    pub(super) fn remove(&mut self, name: &str) -> Result<()> {
        self.check(name)?;
        let path = self.dest.join(name);
        match fs::remove_file(&path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(path_error(&path, e)),
            _ => {}
        }
        self.seen.remove(name);
        Ok(())
    }

    /// Moves the finished `from` to `name` and records it with `sha256`. The record is saved
    /// before the rename, so a fetch killed at any point leaves every file at a managed name
    /// recorded: `name` is empty or holds the recorded file. The file's [`Stamp`] after the
    /// rename (which changes its ctime) is recorded after it.
    pub(super) fn place(&mut self, from: &Path, name: &str, sha256: String) -> Result<()> {
        self.remove(name)?;
        let size = fs::metadata(from).map_err(|e| path_error(from, e))?.len();
        let entry = Entry {
            size,
            sha256,
            stamp: None,
        };
        self.files.insert(name.to_string(), entry);
        self.save()?;
        if let Err(e) = self.check(name) {
            self.files.remove(name);
            self.save()?;
            return Err(e);
        }
        let target = self.dest.join(name);
        fs::rename(from, &target).map_err(|e| path_error(&target, e))?;
        if let (Ok(meta), Some(entry)) = (fs::symlink_metadata(&target), self.files.get_mut(name)) {
            entry.stamp = stamp(&meta);
            // a record left without the stamp only means the file is hashed once more.
            let _ = self.save();
        }
        Ok(())
    }

    fn save(&self) -> Result<()> {
        let files: Map<String, Value> = self
            .files
            .iter()
            .map(|(name, e)| {
                let mut v = json!({"size": e.size, "sha256": e.sha256});
                if let Some((dev, ino, sec, nsec)) = e.stamp {
                    v["dev"] = dev.into();
                    v["ino"] = ino.into();
                    v["ctime"] = json!([sec, nsec]);
                }
                (name.clone(), v)
            })
            .collect();
        let json = serde_json::to_vec_pretty(&json!({ "files": files }))
            .map_err(|e| TurbonnxError::Model(format!("cannot write {MANIFEST_FILE}: {e}")))?;
        let manifest = self.dest.join(MANIFEST_FILE);
        let part = self.dest.join(format!("{MANIFEST_FILE}.part"));
        create_new(&part)?
            .write_all(&json)
            .map_err(|e| path_error(&part, e))?;
        fs::rename(&part, &manifest).map_err(|e| path_error(&manifest, e))
    }
}

/// Records the stamps of files whose sha256 was just computed to be the recorded one, under the
/// fetch lock; `found` holds `(name, size, sha256, stamp)`. Best effort: a held lock, a changed
/// entry or any error leaves the record as it was, and the files are hashed again next time.
/// A `turbonnx fetch` into `dest` that starts while this holds the lock waits up to
/// [`LOCK_WAIT`] for it, and fails, saying so, only if this still holds it then.
pub(super) fn add_stamps(dest: &Path, found: &[(String, u64, String, Stamp)]) {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    let Ok(lock) = no_follow(&mut options).open(dest.join(LOCK_FILE)) else {
        return;
    };
    if lock.try_lock().is_err() {
        return;
    }
    let Ok(mut files) = read_record(dest) else {
        return;
    };
    let mut changed = false;
    for (name, size, sha, st) in found {
        if let Some(e) = files.get_mut(name)
            && e.size == *size
            && e.sha256 == *sha
        {
            e.stamp = Some(*st);
            changed = true;
        }
    }
    if changed {
        let record = Record {
            dest: dest.to_path_buf(),
            files,
            seen: HashMap::new(),
            known_good: HashSet::new(),
        };
        let _ = record.save();
    }
}

/// Reads `dest`'s record; an empty one when there is none. A stamp that is missing or
/// malformed is `None`.
pub(super) fn read_record(dest: &Path) -> Result<BTreeMap<String, Entry>> {
    let path = dest.join(MANIFEST_FILE);
    let raw = match fs::read(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(path_error(&path, e)),
    };
    let bad = |why: String| {
        TurbonnxError::Model(format!(
            "{} is not a turbonnx fetch record ({why}); remove it, or fetch into another directory",
            path.display()
        ))
    };
    let record: Value = serde_json::from_slice(&raw).map_err(|e| bad(e.to_string()))?;
    let files = record
        .get("files")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("no files object".to_string()))?;
    let mut out = BTreeMap::new();
    for (name, entry) in files {
        if check_remote_path(name).is_err() || name.contains('/') || !is_managed(name) {
            return Err(bad(format!("{name:?} is not a file name fetch writes")));
        }
        let size = entry.get("size").and_then(Value::as_u64);
        let sha = entry
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        let (Some(size), Some(sha)) = (size, sha) else {
            return Err(bad(format!("{name:?} has no size and sha256")));
        };
        let ctime = entry.get("ctime").and_then(Value::as_array);
        let stamp = match (
            entry.get("dev").and_then(Value::as_u64),
            entry.get("ino").and_then(Value::as_u64),
            ctime.and_then(|t| t.first()?.as_i64()),
            ctime.and_then(|t| t.get(1)?.as_i64()),
        ) {
            (Some(dev), Some(ino), Some(sec), Some(nsec)) if ctime.map(Vec::len) == Some(2) => {
                Some((dev, ino, sec, nsec))
            }
            _ => None,
        };
        let entry = Entry {
            size,
            sha256: sha.to_ascii_lowercase(),
            stamp,
        };
        out.insert(name.clone(), entry);
    }
    Ok(out)
}

/// Settles which files in `dest` are fetch's before anything is written.
///
/// - A file with a name fetch writes (in any ASCII case) that the record does not hold is
///   refused when this fetch would write it or `keep` does not name it. (A no-weights fetch
///   keeps the weights its listing names without writing them.)
/// - A recorded file this fetch would replace or remove must still have its recorded size and
///   sha256, or it is refused.
/// - Then recorded files `keep` does not name are removed.
///
/// `writes` pairs each name this fetch writes with the listing's sha256, if any. The returned
/// record re-checks each name right before the fetch replaces it ([`Record::check`]).
pub(super) fn claim(dest: &Path, keep: &[&str], writes: &[(&str, Option<&str>)]) -> Result<Record> {
    let previous = read_record(dest)?;
    let lower = |names: &mut dyn Iterator<Item = &str>| -> HashSet<String> {
        names.map(str::to_ascii_lowercase).collect()
    };
    let recorded = lower(&mut previous.keys().map(String::as_str));
    let written = lower(&mut writes.iter().map(|(n, _)| *n));
    let kept = lower(&mut keep.iter().copied());

    let mut foreign = Vec::new();
    for entry in fs::read_dir(dest)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else { continue };
        let key = name.to_ascii_lowercase();
        if is_managed(name)
            && !recorded.contains(&key)
            && (written.contains(&key) || !kept.contains(&key))
        {
            foreign.push(name.to_string());
        }
    }
    refuse_if_any(dest, foreign, "that turbonnx fetch did not write")?;

    let mut changed = Vec::new();
    let mut seen = HashMap::new();
    let mut known_good = HashSet::new();
    for (
        name,
        Entry {
            size, sha256: sha, ..
        },
    ) in &previous
    {
        let write = writes.iter().find(|(n, _)| n == name);
        if write.is_none() && keep.contains(&name.as_str()) {
            continue;
        }
        let path = dest.join(name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !is_own_file(&path, &meta) || meta.len() != *size || sha256_file(&path)? != *sha {
            changed.push(name.clone());
            continue;
        }
        seen.insert(name.clone(), identity(&path, &meta));
        if write.is_some_and(|(_, listed)| *listed == Some(sha.as_str())) {
            known_good.insert(name.clone());
        }
    }
    refuse_if_any(
        dest,
        changed,
        "that changed since turbonnx fetch wrote {it}, so it will not replace or remove {it}",
    )?;

    let mut record = Record {
        dest: dest.to_path_buf(),
        files: previous,
        seen,
        known_good,
    };
    let stale: Vec<String> = record
        .files
        .keys()
        .filter(|n| !keep.contains(&n.as_str()))
        .cloned()
        .collect();
    for name in &stale {
        record.remove(name)?;
    }
    record.files.retain(|n, _| keep.contains(&n.as_str()));
    record.save()?;
    Ok(record)
}

/// Refuses naming `names` in `dest`; `{it}` in `why` reads "it" or "them".
fn refuse_if_any(dest: &Path, mut names: Vec<String>, why: &str) -> Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    names.sort();
    let it = if names.len() == 1 { "it" } else { "them" };
    Err(TurbonnxError::Model(format!(
        "{} holds {} {}; move {it} out, or fetch into another directory",
        dest.display(),
        names.join(", "),
        why.replace("{it}", it)
    )))
}

/// Checks `dir`'s disk, or its nearest existing ancestor's when `dir` is not created yet.
pub(super) fn check_free_space(dir: &Path, planned: u64, min_free: u64) -> Result<()> {
    let existing = dir
        .ancestors()
        .find(|a| a.is_dir())
        .unwrap_or(Path::new("."));
    // ponytail: a platform with no free-space query (neither unix nor windows) proceeds unchecked.
    let Some(free) = free_bytes(existing)? else {
        return Ok(());
    };
    if free.saturating_sub(planned) < min_free {
        return Err(TurbonnxError::Io(io::Error::other(format!(
            "not enough disk space in {}: {free} bytes free, {planned} bytes planned, {min_free} bytes must stay free",
            dir.display()
        ))));
    }
    Ok(())
}

/// Bytes free to this user on `dir`'s disk; `None` where the platform has no way to ask.
#[cfg(unix)]
fn free_bytes(dir: &Path) -> Result<Option<u64>> {
    let stat = rustix::fs::statvfs(dir).map_err(io::Error::from)?;
    Ok(Some(stat.f_bavail.saturating_mul(stat.f_frsize)))
}

// Compile-checked only by CI's windows cell (no Windows std on the development host).
#[cfg(windows)]
fn free_bytes(dir: &Path) -> Result<Option<u64>> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    // The `\\?\` form `canonicalize` gives reaches past MAX_PATH (260 characters). Some
    // volumes (RAM disks, redirected or virtual filesystems) can't be canonicalized: their
    // plain path is asked instead.
    let dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut free = 0u64;
    // SAFETY: `wide` is NUL-terminated and outlives the call, which writes only `free` (the
    // two other outputs are optional and null).
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } != 0;
    if !ok {
        return Err(io::Error::last_os_error().into());
    }
    Ok(Some(free))
}

#[cfg(not(any(unix, windows)))]
fn free_bytes(_dir: &Path) -> Result<Option<u64>> {
    Ok(None)
}

#[cfg(all(test, windows))]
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
}
