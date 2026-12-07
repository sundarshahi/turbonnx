//! Repo id and server path checks, the destination lock and clean-up, and
//! the free-disk guard.

use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};

use turbonnx_core::{Result, TurbonnxError};

use super::{INDEX_FILE, NON_WEIGHT_FILES, is_root_safetensors};

const LOCK_FILE: &str = ".turbonnx-fetch.lock";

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

/// Removes the lock file when the fetch ends, successful or not.
pub(super) struct DestLock(PathBuf);

impl Drop for DestLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Creates `dest` and takes its lock; a second fetch into it fails until the first ends.
pub(super) fn prepare_dest(dest: &Path) -> Result<(PathBuf, DestLock)> {
    fs::create_dir_all(dest)?;
    let dest = dest.canonicalize()?;
    let lock = dest.join(LOCK_FILE);
    match OpenOptions::new().write(true).create_new(true).open(&lock) {
        Ok(_) => Ok((dest, DestLock(lock))),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            Err(TurbonnxError::Io(io::Error::other(format!(
                "another turbonnx fetch is writing to {}; if none is running, remove {}",
                dest.display(),
                lock.display()
            ))))
        }
        Err(e) => Err(e.into()),
    }
}

/// Removes the files fetch manages in `dest` (the non-weight files, the
/// safetensors index and root safetensors files) that `keep` does not name.
pub(super) fn remove_stale(dest: &Path, keep: &[&str]) -> Result<()> {
    for entry in fs::read_dir(dest)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let managed =
            NON_WEIGHT_FILES.contains(&name) || name == INDEX_FILE || is_root_safetensors(name);
        if managed && !keep.contains(&name) && entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
        }
    }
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
