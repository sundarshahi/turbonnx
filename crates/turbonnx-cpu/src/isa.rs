//! Run-time ISA levels: the one place turbonnx detects CPU features, and the cap
//! `TURBONNX_ISA` puts on them (G-R1, G-R2).
//!
//! The aarch64 chain is `scalar < neon < dotprod < i8mm`; `dotprod` is Graviton2's (Neoverse
//! N1's) set. The effective level is the lower of the forced one and the detected one, so a
//! forced level never runs an instruction the CPU lacks. Every turbonnx kernel arm reads
//! `caps()`: the int8 GEMM picks SDOT or SMMLA from it, and the NEON leaves (Sgemm tile,
//! depthwise, pooling) run their portable versions below `neon`, which give the same bits. One
//! binary serves every level, so a forced mode is the code that ships. The third-party `gemm`
//! crate is outside the cap: products routed to it (DQL-feeding weight layers, the largest f32
//! products, and every LLM `matmul_f32` but the ones below) keep its own detection and NEON even
//! at `scalar`. On aarch64, a `matmul_f32` of 1 to 16 rows with more than 256 outputs
//! (`GEMM_SMALL_OUTPUTS`) and `k` above 2 runs turbonnx's own `dot_gemm_order` (`gemm_rows` for
//! several rows), under the cap; more rows, fewer outputs, a `k` of 2 or less, and every
//! `matmul_f32` on x86_64 go to the gemm crate.
//!
//! `Caps` holds only the features a kernel uses; `unused_detected` lists the ones present that
//! none does (`turbonnx isa` shows them), since masking those would prove nothing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use turbonnx_core::{Result, TurbonnxError};

/// An ISA level. The derived order is the aarch64 chain, then the x86_64 one; `Scalar` heads
/// both. Compare levels of one arch only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Level {
    Scalar,
    Neon,
    Dotprod,
    I8mm,
    Avx2,
    AvxVnni,
    Avx512,
    Avx512Vnni,
    Amx,
}

const ALL: [Level; 9] = [
    Level::Scalar,
    Level::Neon,
    Level::Dotprod,
    Level::I8mm,
    Level::Avx2,
    Level::AvxVnni,
    Level::Avx512,
    Level::Avx512Vnni,
    Level::Amx,
];

/// The arch this build runs on, as `Level::arch` names it.
const HOST: &str = if cfg!(target_arch = "aarch64") {
    "aarch64"
} else {
    "x86_64"
};

impl Level {
    /// The level `s` names, trimmed and in any case; `None` for anything else.
    pub fn parse(s: &str) -> Option<Level> {
        let s = s.trim().to_ascii_lowercase();
        ALL.into_iter().find(|l| l.name() == s)
    }

    pub fn name(self) -> &'static str {
        match self {
            Level::Scalar => "scalar",
            Level::Neon => "neon",
            Level::Dotprod => "dotprod",
            Level::I8mm => "i8mm",
            Level::Avx2 => "avx2",
            Level::AvxVnni => "avxvnni",
            Level::Avx512 => "avx512",
            Level::Avx512Vnni => "avx512vnni",
            Level::Amx => "amx",
        }
    }

    /// `"aarch64"` or `"x86_64"`; `Scalar`, in both chains, gives this build's.
    pub fn arch(self) -> &'static str {
        match self {
            Level::Scalar => HOST,
            Level::Neon | Level::Dotprod | Level::I8mm => "aarch64",
            _ => "x86_64",
        }
    }
}

/// This arch's chain, ascending.
fn chain() -> impl Iterator<Item = Level> {
    ALL.into_iter()
        .filter(|l| *l == Level::Scalar || l.arch() == HOST)
}

/// The features a kernel uses (X1 adds the x86_64 ones).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Caps {
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
}

impl Caps {
    /// These features less every one above `level`. A level of another arch keeps none
    /// (scalar, X-R13).
    pub fn capped(self, level: Level) -> Caps {
        // `Neon..=I8mm` is the aarch64 chain above scalar in the derived order.
        let on = |l: Level| (l..=Level::I8mm).contains(&level);
        Caps {
            neon: self.neon && on(Level::Neon),
            dotprod: self.dotprod && on(Level::Dotprod),
            i8mm: self.i8mm && on(Level::I8mm),
        }
    }

    /// The highest level whose whole chain is present.
    pub fn level(self) -> Level {
        match (self.neon, self.dotprod, self.i8mm) {
            (false, _, _) => Level::Scalar,
            (true, false, _) => Level::Neon,
            (true, true, false) => Level::Dotprod,
            (true, true, true) => Level::I8mm,
        }
    }
}

/// What this CPU has, detected once.
pub fn detected() -> Caps {
    static DETECTED: OnceLock<Caps> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            Caps {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Caps::default()
        }
    })
}

/// `TURBONNX_ISA` as this process started with it.
fn env_value() -> Option<&'static str> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| std::env::var_os("TURBONNX_ISA").map(|v| v.to_string_lossy().into_owned()))
        .as_deref()
}

/// The level `TURBONNX_ISA` forces: `None` when unset; scalar for a value that names no level
/// of this arch (`check_env` is what refuses it).
fn env_level() -> Option<Level> {
    static LEVEL: OnceLock<Option<Level>> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        env_value().map(|v| {
            Level::parse(v)
                .filter(|l| l.arch() == HOST)
                .unwrap_or(Level::Scalar)
        })
    })
}

/// `override_level`'s level as its index in `ALL` plus one; 0 for none.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// What the kernels may use: `detected()` capped at `override_level`'s level, else at
/// `TURBONNX_ISA`'s. A few loads: read it once per kernel call or block, not per micro-tile.
pub fn caps() -> Caps {
    let forced = match OVERRIDE.load(Ordering::Relaxed) {
        0 => env_level(),
        i => Some(ALL[usize::from(i) - 1]),
    };
    effective(detected(), forced)
}

/// What `caps()` composes: `detected` less every feature above `forced`, if any. Pure, so the
/// cap by detection is testable on any host.
#[doc(hidden)]
pub fn effective(detected: Caps, forced: Option<Level>) -> Caps {
    forced.map_or(detected, |l| detected.capped(l))
}

/// Forces `level` for the whole process (`None` returns to `TURBONNX_ISA`), still capped at
/// what was detected. For tests in one process; a `PackedB` made before a change keeps the
/// layout it was made with.
#[doc(hidden)]
pub fn override_level(level: Option<Level>) {
    let v = level.map_or(0, |l| ALL.iter().position(|&a| a == l).expect("in ALL") + 1);
    OVERRIDE.store(v as u8, Ordering::Relaxed);
}

/// The level `TURBONNX_ISA` forces, `None` when it is unset; `Err(Unsupported)`, naming this
/// arch's levels, for a value that is empty, unknown, or a level of the other arch.
pub fn check_env() -> Result<Option<Level>> {
    let Some(v) = env_value() else {
        return Ok(None);
    };
    let levels: Vec<&str> = chain().map(Level::name).collect();
    let levels = format!("levels on {HOST} are {}", levels.join(", "));
    match Level::parse(v) {
        Some(l) if l.arch() == HOST => Ok(Some(l)),
        Some(l) => Err(TurbonnxError::Unsupported(format!(
            "TURBONNX_ISA={v}: {} is an {} level; {levels}",
            l.name(),
            l.arch()
        ))),
        None => Err(TurbonnxError::Unsupported(format!(
            "TURBONNX_ISA={v}: {levels}"
        ))),
    }
}

/// This arch's levels up to the detected one, ascending: the ones `TURBONNX_ISA` can make
/// effective here.
pub fn levels_available() -> Vec<Level> {
    let top = detected().level();
    chain().filter(|&l| l <= top).collect()
}

/// Features this CPU has that no kernel uses, so no level masks them.
pub fn unused_detected() -> Vec<&'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        [
            ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
            ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
            ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Vec::new()
    }
}
