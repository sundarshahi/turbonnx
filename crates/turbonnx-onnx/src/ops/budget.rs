//! A session's memory budget (`SessionOptions::max_session_bytes`): one byte count per
//! session, charged at load for what the session keeps (the weights) and at run time for the
//! values a run holds. A charge that would go over is an `Err`. The weights and what passes
//! the one allocation check are charged before they are allocated; an op's other outputs are
//! counted once it has run.
//!
//! At run time the session counts its values itself (a run's feeds, each node's outputs until
//! their last reader, released when the value is dropped or recycled). What an op allocates
//! while it runs is charged as it passes the one allocation check (`ops::check_tensor_bytes`),
//! on the thread that runs the nodes (`meter`), and released when the op returns: a kernel
//! buffer allocated on a pool worker is bounded by the per-tensor cap alone.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{Result, TurbonnxError};

/// The environment variable that sets the default budget, in bytes; `0` means no budget.
pub const MAX_SESSION_BYTES_ENV: &str = "TURBONNX_MAX_SESSION_BYTES";

/// One session's limit and the bytes charged against it.
#[derive(Debug)]
pub(crate) struct Budget {
    limit: usize,
    used: AtomicUsize,
}

impl Budget {
    pub(crate) fn new(limit: u64) -> Arc<Budget> {
        Arc::new(Budget {
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
            used: AtomicUsize::new(0),
        })
    }

    /// Adds `bytes` when they fit under the limit, else `Err` naming `what`.
    pub(crate) fn charge(&self, what: &str, bytes: usize) -> Result<()> {
        self.charge_with(bytes, || what.to_string())
    }

    /// `charge`, with the name made only for the error.
    pub(crate) fn charge_with(&self, bytes: usize, what: impl FnOnce() -> String) -> Result<()> {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            let Some(new) = used.checked_add(bytes).filter(|&n| n <= self.limit) else {
                return Err(TurbonnxError::Budget {
                    what: what(),
                    needed: bytes as u64,
                    used: used as u64,
                    limit: self.limit as u64,
                    kind: crate::error::BudgetKind::Session,
                });
            };
            match self
                .used
                .compare_exchange_weak(used, new, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return Ok(()),
                Err(now) => used = now,
            }
        }
    }

    /// Adds `bytes` whatever the limit: memory that exists already (a run's feeds).
    pub(crate) fn add(&self, bytes: usize) {
        self.update(|u| u.saturating_add(bytes));
    }

    pub(crate) fn release(&self, bytes: usize) {
        self.update(|u| u.saturating_sub(bytes));
    }

    /// `used = f(used)`, atomically.
    fn update(&self, f: impl Fn(usize) -> usize) {
        let mut used = self.used.load(Ordering::Relaxed);
        while let Err(now) =
            self.used
                .compare_exchange_weak(used, f(used), Ordering::Relaxed, Ordering::Relaxed)
        {
            used = now;
        }
    }

    /// Sets the count to `bytes`, what the session holds as its load goes on (no run is in
    /// progress yet), and `Err` naming `what` when that is past the limit.
    pub(crate) fn resync(&self, what: &str, bytes: usize) -> Result<()> {
        self.used.store(0, Ordering::Relaxed);
        self.charge(what, bytes)
    }

    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }
}

/// The budget installed on this thread and what an op running here has charged to it so far.
struct Meter {
    budget: Arc<Budget>,
    pending: usize,
}

thread_local! {
    static METER: RefCell<Option<Meter>> = const { RefCell::new(None) };
}

/// Installs `budget` on this thread (`None`: none) until dropped, then puts back the one it
/// replaced, releasing what an op left charged first, also when unwinding.
pub(crate) struct Metered(Option<Meter>);

pub(crate) fn meter(budget: Option<&Arc<Budget>>) -> Metered {
    let mine = budget.map(|b| Meter {
        budget: Arc::clone(b),
        pending: 0,
    });
    let outer = METER
        .try_with(|m| {
            m.try_borrow_mut()
                .ok()
                .and_then(|mut m| std::mem::replace(&mut *m, mine))
        })
        .ok()
        .flatten();
    Metered(outer)
}

impl Drop for Metered {
    fn drop(&mut self) {
        settle();
        let outer = self.0.take();
        let _ = METER.try_with(|m| {
            if let Ok(mut m) = m.try_borrow_mut() {
                *m = outer;
            }
        });
    }
}

/// Runs `f` on this thread's meter, if one is installed.
fn with_meter<R>(f: impl FnOnce(&mut Meter) -> R) -> Option<R> {
    METER
        .try_with(|m| m.try_borrow_mut().ok()?.as_mut().map(f))
        .ok()
        .flatten()
}

/// Charges `bytes` an op is about to allocate to this thread's budget, if any, until `settle`.
pub(crate) fn charge_pending(what: &str, bytes: usize) -> Result<()> {
    with_meter(|m| {
        m.budget.charge(what, bytes)?;
        m.pending = m.pending.saturating_add(bytes);
        Ok(())
    })
    .unwrap_or(Ok(()))
}

/// The op is done: releases what it charged as it ran.
pub(crate) fn settle() {
    with_meter(|m| m.budget.release(std::mem::take(&mut m.pending)));
}

/// Charges `bytes` the session keeps (a folded constant) to this thread's budget, if any.
pub(crate) fn keep(what: &str, bytes: usize) -> Result<()> {
    with_meter(|m| m.budget.charge(what, bytes)).unwrap_or(Ok(()))
}

/// The default budget where the host's memory can't be read: 4 GiB, the default per-tensor cap
/// and a 32-bit address space. Too tight, a load fails with a `Budget` error naming
/// `TURBONNX_MAX_SESSION_BYTES`; no default at all would let a hostile model take every byte.
pub(crate) const UNKNOWN_HOST_SESSION_BYTES: u64 = 4 << 30;

/// The default budget: `TURBONNX_MAX_SESSION_BYTES` when it is a plain byte count (`0`: none),
/// else the host's memory limit (`host_memory_limit`); read once per process.
pub(crate) fn default_session_bytes() -> Option<u64> {
    static DEFAULT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *DEFAULT.get_or_init(|| {
        default_from(
            std::env::var(MAX_SESSION_BYTES_ENV).ok().as_deref(),
            host_memory_limit,
        )
    })
}

/// What `default_session_bytes` composes from the variable's value and the host's limit: only an
/// explicit `0` turns the budget off, never a host whose memory is unknown.
fn default_from(env: Option<&str>, host: impl FnOnce() -> Option<u64>) -> Option<u64> {
    match env.and_then(|s| s.trim().parse::<u64>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some(host().unwrap_or(UNKNOWN_HOST_SESSION_BYTES)),
    }
}

/// Physical RAM, and on Linux the smaller of that and the process's cgroup memory limit
/// (v2 `memory.max` or v1 `memory.limit_in_bytes`, the tightest along its path). `None` where
/// neither can be read (then the default budget is `UNKNOWN_HOST_SESSION_BYTES`).
pub(crate) fn host_memory_limit() -> Option<u64> {
    let ram = physical_ram();
    #[cfg(target_os = "linux")]
    let ram = {
        let read = |p: &Path| std::fs::read_to_string(p).ok();
        let cgroup = read(Path::new("/proc/self/cgroup"))
            .and_then(|s| cgroup_limit(&s, Path::new("/sys/fs/cgroup"), read));
        match (ram, cgroup) {
            (Some(r), Some(c)) => Some(r.min(c)),
            (r, c) => r.or(c),
        }
    };
    ram
}

#[cfg(target_vendor = "apple")]
fn physical_ram() -> Option<u64> {
    let mut bytes: u64 = 0;
    let mut len = size_of::<u64>();
    // SAFETY: `hw.memsize` is a u64; the call writes at most `len` bytes into `bytes`.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && bytes > 0).then_some(bytes)
}

#[cfg(all(unix, not(target_vendor = "apple")))]
fn physical_ram() -> Option<u64> {
    // SAFETY: `sysconf` only reads system configuration.
    let (pages, page) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    let (pages, page) = (u64::try_from(pages).ok()?, u64::try_from(page).ok()?);
    pages.checked_mul(page).filter(|&b| b > 0)
}

// Compile-checked only by CI's windows cell (no Windows std on the development host).
#[cfg(windows)]
fn physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `status` is a `MEMORYSTATUSEX` with `dwLength` set, which is all the call reads.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    (ok && status.ullTotalPhys > 0).then_some(status.ullTotalPhys)
}

#[cfg(not(any(unix, windows)))]
fn physical_ram() -> Option<u64> {
    None
}

/// The memory limit `/proc/self/cgroup`'s text `cgroups` gives, reading the control files
/// under `root` through `read`: cgroup v2's `memory.max` (line `0::<path>`), else v1's
/// `memory.limit_in_bytes` (the line naming the `memory` controller), the smallest number
/// found from the process's own cgroup up to the root. `max`, or no file, is no limit.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn cgroup_limit(
    cgroups: &str,
    root: &Path,
    read: impl Fn(&Path) -> Option<String>,
) -> Option<u64> {
    let tightest = |base: &Path, path: &str, file: &str| {
        let rel = Path::new(path.trim_start_matches('/'));
        rel.ancestors()
            .filter_map(|a| read(&base.join(a).join(file))?.trim().parse::<u64>().ok())
            .min()
    };
    let mut v1 = None;
    for line in cgroups.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() {
            if let Some(limit) = tightest(root, path, "memory.max") {
                return Some(limit);
            }
        } else if controllers.split(',').any(|c| c == "memory") {
            v1 = tightest(&root.join("memory"), path, "memory.limit_in_bytes");
        }
    }
    v1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn files(list: &[(&str, &str)]) -> impl Fn(&Path) -> Option<String> {
        let map: HashMap<PathBuf, String> = list
            .iter()
            .map(|(p, v)| (PathBuf::from(p), v.to_string()))
            .collect();
        move |p| map.get(p).cloned()
    }

    #[test]
    fn cgroup_v2_takes_the_tightest_limit_on_the_path() {
        let read = files(&[
            ("/sys/fs/cgroup/memory.max", "max\n"),
            ("/sys/fs/cgroup/app.slice/memory.max", "4294967296\n"),
            ("/sys/fs/cgroup/app.slice/svc.service/memory.max", "max\n"),
        ]);
        let got = cgroup_limit(
            "0::/app.slice/svc.service\n",
            Path::new("/sys/fs/cgroup"),
            read,
        );
        assert_eq!(got, Some(4 << 30));
    }

    #[test]
    fn cgroup_v2_in_a_container_reads_its_own_root() {
        let read = files(&[("/sys/fs/cgroup/memory.max", "2147483648\n")]);
        assert_eq!(
            cgroup_limit("0::/\n", Path::new("/sys/fs/cgroup"), read),
            Some(2 << 30)
        );
    }

    #[test]
    fn cgroup_v2_without_a_limit_is_none() {
        let read = files(&[("/sys/fs/cgroup/memory.max", "max\n")]);
        assert_eq!(
            cgroup_limit("0::/\n", Path::new("/sys/fs/cgroup"), read),
            None
        );
    }

    #[test]
    fn cgroup_v1_reads_the_memory_controller() {
        let read = files(&[
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "9223372036854771712\n",
            ),
            (
                "/sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
                "1073741824\n",
            ),
        ]);
        let cgroups = "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n";
        assert_eq!(
            cgroup_limit(cgroups, Path::new("/sys/fs/cgroup"), read),
            Some(1 << 30)
        );
    }

    /// Only an explicit `0` turns the default off; an unknown host gets the fixed fallback.
    #[test]
    fn an_unknown_host_still_gets_a_default_budget() {
        assert_eq!(
            default_from(None, || None),
            Some(UNKNOWN_HOST_SESSION_BYTES)
        );
        assert_eq!(default_from(Some("junk"), || None), Some(4 << 30));
        assert_eq!(default_from(None, || Some(7)), Some(7));
        assert_eq!(default_from(Some(" 0 "), || Some(7)), None);
        assert_eq!(default_from(Some("5"), || None), Some(5));
    }

    #[test]
    fn host_limit_is_known_here() {
        let limit = host_memory_limit().expect("this host's memory");
        assert!(limit >= 256 << 20, "{limit}");
    }

    /// In a container with a memory limit (cgroup v2, its own namespace), the default is no
    /// more than that limit. Elsewhere there is nothing to compare.
    #[cfg(target_os = "linux")]
    #[test]
    fn host_limit_is_at_most_this_containers_limit() {
        let own = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(own) = own {
            let limit = host_memory_limit().expect("a limit");
            assert!(limit <= own, "{limit} > cgroup {own}");
        }
    }

    #[test]
    fn a_charge_over_the_limit_is_refused_and_leaves_the_count() {
        let b = Budget::new(100);
        b.charge("a", 60).expect("fits");
        let err = b.charge("big", 41).expect_err("over");
        assert!(
            matches!(&err, TurbonnxError::Budget { what, needed: 41, used: 60, limit: 100,
                kind: crate::BudgetKind::Session }
                if what == "big"),
            "{err:?}"
        );
        assert_eq!(b.used(), 60);
        b.release(60);
        b.charge("big", 100).expect("fits now");
    }
}
