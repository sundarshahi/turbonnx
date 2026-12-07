//! Repo id and server path checks, the destination lock, the record of the
//! files fetch wrote, and the free-disk guard.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Component, Path, PathBuf};

use turbonnx_core::{Result, TurbonnxError};

use super::{INDEX_FILE, NON_WEIGHT_FILES, is_root_safetensors};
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
/// the returned file is open. The kernel drops the lock when the process ends, however it ends.
pub(super) fn prepare_dest(dest: &Path) -> Result<(PathBuf, File)> {
    fs::create_dir_all(dest)?;
    let dest = dest.canonicalize()?;
    let path = dest.join(LOCK_FILE);
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| path_error(&path, e))?;
    match lock.try_lock() {
        Ok(()) => Ok((dest, lock)),
        Err(TryLockError::WouldBlock) => Err(TurbonnxError::Io(io::Error::other(format!(
            "another turbonnx fetch is writing to {}",
            dest.display()
        )))),
        Err(TryLockError::Error(e)) => Err(path_error(&path, e)),
    }
}

fn is_managed(name: &str) -> bool {
    NON_WEIGHT_FILES.contains(&name) || name == INDEX_FILE || is_root_safetensors(name)
}

/// Settles which files in `dest` are fetch's before anything is written, and records them.
///
/// `dest`'s manifest names the files earlier fetches wrote; those `keep` does not name are
/// removed, and nothing else ever is. Without a manifest, a file with a name fetch writes (a
/// non-weight file, the index or a root safetensors file) that `keep` does not name was put
/// there by something else, so the fetch is refused instead. The new manifest names `writes`
/// and the earlier files `keep` still names.
pub(super) fn claim(dest: &Path, keep: &[&str], writes: &[&str]) -> Result<()> {
    let manifest = dest.join(MANIFEST_FILE);
    let previous: Vec<String> = match fs::read(&manifest) {
        Ok(raw) => serde_json::from_slice::<Vec<String>>(&raw)
            .ok()
            .filter(|names| names.iter().all(|n| is_managed(n)))
            .ok_or_else(|| {
                TurbonnxError::Model(format!(
                    "{} is not a list of files turbonnx fetch writes",
                    manifest.display()
                ))
            })?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut foreign = Vec::new();
            for entry in fs::read_dir(dest)? {
                let entry = entry?;
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if is_managed(name) && !keep.contains(&name) && entry.file_type()?.is_file() {
                    foreign.push(name.to_string());
                }
            }
            if !foreign.is_empty() {
                foreign.sort();
                return Err(TurbonnxError::Model(format!(
                    "{} holds {} that turbonnx fetch did not write and this fetch would not \
                     replace; fetch into another directory, or move them out first",
                    dest.display(),
                    foreign.join(", ")
                )));
            }
            Vec::new()
        }
        Err(e) => return Err(path_error(&manifest, e)),
    };

    for name in previous.iter().filter(|n| !keep.contains(&n.as_str())) {
        let path = dest.join(name);
        match fs::remove_file(&path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(path_error(&path, e)),
            _ => {}
        }
    }
    let mut owned: Vec<&str> = writes.to_vec();
    owned.extend(
        previous
            .iter()
            .map(String::as_str)
            .filter(|n| keep.contains(n) && !writes.contains(n)),
    );
    owned.sort_unstable();
    let part = dest.join(format!("{MANIFEST_FILE}.part"));
    let json = serde_json::to_vec_pretty(&owned)
        .map_err(|e| TurbonnxError::Model(format!("cannot write {MANIFEST_FILE}: {e}")))?;
    fs::write(&part, json).map_err(|e| path_error(&part, e))?;
    fs::rename(&part, &manifest).map_err(|e| path_error(&manifest, e))?;
    Ok(())
}

pub(super) fn check_free_space(dir: &Path, planned: u64, min_free: u64) -> Result<()> {
    let free = free_bytes(dir)?;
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
