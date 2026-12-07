//! Repo id and server path checks, the destination lock, the record of the
//! files fetch wrote, and the free-disk guard.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value, json};
use turbonnx_core::{Result, TurbonnxError};

use super::{INDEX_FILE, NON_WEIGHT_FILES, is_root_safetensors, sha256_file};
use crate::path_error;

const LOCK_FILE: &str = ".turbonnx-fetch.lock";
const MANIFEST_FILE: &str = ".turbonnx-fetch.json";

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
/// joined onto the destination it stays inside it.
pub(super) fn check_remote_path(path: &str) -> Result<()> {
    let plain = !path.is_empty()
        && !path.contains('\\')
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

/// Creates `dest` and takes an OS lock on its lock file; a second fetch into it fails while
/// the returned file is open. The kernel drops the lock when the process ends, however it ends,
/// so the file stays (unlinking a locked file would let a waiter lock a dead inode). A symlink
/// at the lock file's name is refused, not followed.
pub(super) fn prepare_dest(dest: &Path) -> Result<(PathBuf, File)> {
    fs::create_dir_all(dest)?;
    let dest = dest.canonicalize()?;
    let path = dest.join(LOCK_FILE);
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(
        &mut options,
        rustix::fs::OFlags::NOFOLLOW.bits() as i32,
    );
    let lock = options.open(&path).map_err(|e| path_error(&path, e))?;
    match lock.try_lock() {
        Ok(()) => Ok((dest, lock)),
        Err(TryLockError::WouldBlock) => Err(TurbonnxError::Io(io::Error::other(format!(
            "another turbonnx fetch is writing to {}",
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

/// The files fetch wrote in a destination, each with the size and sha256 it had when written.
pub(super) struct Record {
    dest: PathBuf,
    files: BTreeMap<String, (u64, String)>,
}

impl Record {
    /// Records `name`, just written to the destination; `sha256` is the listing's when the
    /// download checked it, else the file is hashed.
    pub(super) fn add(&mut self, name: &str, sha256: Option<&str>) -> Result<()> {
        let path = self.dest.join(name);
        let size = fs::metadata(&path).map_err(|e| path_error(&path, e))?.len();
        let sha256 = match sha256 {
            Some(sha) => sha.to_string(),
            None => sha256_file(&path)?,
        };
        self.files.insert(name.to_string(), (size, sha256));
        self.save()
    }

    fn save(&self) -> Result<()> {
        let files: Map<String, Value> = self
            .files
            .iter()
            .map(|(name, (size, sha))| (name.clone(), json!({"size": size, "sha256": sha})))
            .collect();
        let json = serde_json::to_vec_pretty(&json!({ "files": files }))
            .map_err(|e| TurbonnxError::Model(format!("cannot write {MANIFEST_FILE}: {e}")))?;
        let manifest = self.dest.join(MANIFEST_FILE);
        let part = self.dest.join(format!("{MANIFEST_FILE}.part"));
        match fs::remove_file(&part) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(path_error(&part, e)),
            _ => {}
        }
        // create_new (O_EXCL) never follows a symlink planted at the name.
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)
            .and_then(|mut f| f.write_all(&json))
            .map_err(|e| path_error(&part, e))?;
        fs::rename(&part, &manifest).map_err(|e| path_error(&manifest, e))
    }
}

/// Reads `dest`'s record; an empty one when there is none.
fn read_record(dest: &Path) -> Result<BTreeMap<String, (u64, String)>> {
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
        out.insert(name.clone(), (size, sha.to_ascii_lowercase()));
    }
    Ok(out)
}

/// Settles which files in `dest` are fetch's before anything is written: fetch only writes into
/// a directory it created or recorded, and never touches a file it did not write.
///
/// - A file with a name fetch writes that the record does not hold is refused when this fetch
///   would write it or `keep` does not name it. (A no-weights fetch keeps the weights its
///   listing names without writing them.)
/// - A recorded file this fetch would replace or remove must still have its recorded size and
///   sha256, or it is refused.
/// - Then recorded files `keep` does not name are removed.
///
/// `writes` pairs each name this fetch writes with the listing's sha256, if any. Returns the
/// record to add the written files to, and the writes already on disk as the listing gives them.
pub(super) fn claim(
    dest: &Path,
    keep: &[&str],
    writes: &[(&str, Option<&str>)],
) -> Result<(Record, HashSet<String>)> {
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
    refuse_if_any(
        dest,
        foreign,
        "that turbonnx fetch did not write; it only writes into a directory it created or \
         recorded",
    )?;

    let mut changed = Vec::new();
    let mut known_good = HashSet::new();
    for (name, (size, sha)) in &previous {
        let write = writes.iter().find(|(n, _)| n == name);
        if write.is_none() && keep.contains(&name.as_str()) {
            continue;
        }
        let path = dest.join(name);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() != *size || sha256_file(&path)? != *sha {
            changed.push(name.clone());
        } else if write.is_some_and(|(_, listed)| *listed == Some(sha.as_str())) {
            known_good.insert(name.clone());
        }
    }
    refuse_if_any(
        dest,
        changed,
        "that changed since turbonnx fetch wrote them, so it will not replace or remove them",
    )?;

    for name in previous.keys().filter(|n| !keep.contains(&n.as_str())) {
        let path = dest.join(name);
        match fs::remove_file(&path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(path_error(&path, e)),
            _ => {}
        }
    }
    let record = Record {
        dest: dest.to_path_buf(),
        files: previous
            .into_iter()
            .filter(|(n, _)| keep.contains(&n.as_str()))
            .collect(),
    };
    record.save()?;
    Ok((record, known_good))
}

fn refuse_if_any(dest: &Path, mut names: Vec<String>, why: &str) -> Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    names.sort();
    Err(TurbonnxError::Model(format!(
        "{} holds {} {why}; move them out, or fetch into another directory",
        dest.display(),
        names.join(", ")
    )))
}

/// Checks `dir`'s disk, or its nearest existing ancestor's when `dir` is not created yet.
pub(super) fn check_free_space(dir: &Path, planned: u64, min_free: u64) -> Result<()> {
    let existing = dir
        .ancestors()
        .find(|a| a.is_dir())
        .unwrap_or(Path::new("."));
    let free = free_bytes(existing)?;
    if free.saturating_sub(planned) < min_free {
        return Err(TurbonnxError::Io(io::Error::other(format!(
            "not enough disk space in {}: {free} bytes free, {planned} bytes planned, {min_free} bytes must stay free",
            dir.display()
        ))));
    }
    Ok(())
}

#[cfg(unix)]
fn free_bytes(dir: &Path) -> Result<u64> {
    let stat = rustix::fs::statvfs(dir).map_err(io::Error::from)?;
    Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}

#[cfg(not(unix))]
fn free_bytes(_dir: &Path) -> Result<u64> {
    // ponytail: no free-space query off unix; the guard never trips there.
    Ok(u64::MAX)
}
