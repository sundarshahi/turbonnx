//! Repo id and server path checks, and the free-disk guard.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use turbonnx_core::{Result, TurbonnxError};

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

pub(super) fn prepare_dest(dest: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dest)?;
    Ok(dest.canonicalize()?)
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
