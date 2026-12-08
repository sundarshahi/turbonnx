//! Int8 GEMM speed per ISA (scalar reader included) at 1 and 2 threads, and the SDOT peak per core.
//!
//! `cargo run --release -p turbonnx-cpu --example qgemm_speed`
//!
//! Each figure is GMAC/s (m·k·n multiply-adds per second) of the best of several calls, B packed
//! once and A packed per call, as in a session. An ISA's B is packed under that ISA's level
//! (`isa::override_level`), so each one runs the layout a host of that level would pack.

use std::time::Instant;

use turbonnx_cpu::isa::{self, Level};
use turbonnx_cpu::{Isa, QA, pack_b, qgemm};

/// `(name, m, k, n)`. STT: `stt_int8/model.onnx` on its fixture's 48000 samples (149 frames), the
/// two feed-forward products. RF-DETR: `rfdetr_nano_int8/model.onnx` at its fixture's 384x384,
/// the three most frequent MatMulInteger shapes (48, 12 and 12 of its 90 nodes; A's rows are
/// 4 x 145), read once with `onnx.shape_inference` in tools/.venv.
const SHAPES: [(&str, usize, usize, usize); 5] = [
    ("STT ffn1", 149, 1024, 4096),
    ("STT ffn2", 149, 4096, 1024),
    ("RF-DETR attn", 580, 384, 384),
    ("RF-DETR ffn1", 580, 384, 1536),
    ("RF-DETR ffn2", 580, 1536, 384),
];

/// splitmix64, so every run times the same operands.
fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u8
        })
        .collect()
}

/// Best GMAC/s of `f` over about 0.4 s (at least 5 calls) of `macs` multiply-adds each.
fn gmacs(macs: f64, mut f: impl FnMut()) -> f64 {
    f();
    let (start, mut best, mut calls) = (Instant::now(), f64::INFINITY, 0);
    while calls < 5 || start.elapsed().as_secs_f64() < 0.4 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
        calls += 1;
    }
    macs / best / 1e9
}

/// GMAC/s of SDOT alone on this core: 24 independent accumulators and two sources, all in
/// registers, no loads. On an M2 P-core 12 to 24 accumulators all give the same figure, while 28
/// or 30 run about 20% slower, so 32 would understate the peak.
#[cfg(target_arch = "aarch64")]
fn sdot_peak() -> Option<f64> {
    if !isa::caps().dotprod {
        return None;
    }
    const ITERS: u64 = 20_000_000;
    // 24 SDOTs of 16 multiply-adds each per iteration.
    let macs = (ITERS * 24 * 16) as f64;
    // SAFETY: `caps()` says the CPU has dotprod.
    Some(gmacs(macs, || unsafe { sdot_loop(ITERS) }))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_loop(iters: u64) {
    // SAFETY: registers only; every vector register is declared clobbered.
    unsafe {
        std::arch::asm!(
            "movi v30.16b, #1",
            "movi v31.16b, #2",
            "2:",
            "sdot v0.4s, v30.16b, v31.4b[0]",
            "sdot v1.4s, v30.16b, v31.4b[1]",
            "sdot v2.4s, v30.16b, v31.4b[2]",
            "sdot v3.4s, v30.16b, v31.4b[3]",
            "sdot v4.4s, v30.16b, v31.4b[0]",
            "sdot v5.4s, v30.16b, v31.4b[1]",
            "sdot v6.4s, v30.16b, v31.4b[2]",
            "sdot v7.4s, v30.16b, v31.4b[3]",
            "sdot v8.4s, v30.16b, v31.4b[0]",
            "sdot v9.4s, v30.16b, v31.4b[1]",
            "sdot v10.4s, v30.16b, v31.4b[2]",
            "sdot v11.4s, v30.16b, v31.4b[3]",
            "sdot v12.4s, v30.16b, v31.4b[0]",
            "sdot v13.4s, v30.16b, v31.4b[1]",
            "sdot v14.4s, v30.16b, v31.4b[2]",
            "sdot v15.4s, v30.16b, v31.4b[3]",
            "sdot v16.4s, v30.16b, v31.4b[0]",
            "sdot v17.4s, v30.16b, v31.4b[1]",
            "sdot v18.4s, v30.16b, v31.4b[2]",
            "sdot v19.4s, v30.16b, v31.4b[3]",
            "sdot v20.4s, v30.16b, v31.4b[0]",
            "sdot v21.4s, v30.16b, v31.4b[1]",
            "sdot v22.4s, v30.16b, v31.4b[2]",
            "sdot v23.4s, v30.16b, v31.4b[3]",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) iters => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
            out("v30") _, out("v31") _,
            options(nomem, nostack),
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn sdot_peak() -> Option<f64> {
    None
}

fn main() {
    let pool = |t| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .expect("thread pool")
    };
    let pools = [pool(1), pool(2)];
    let peak = sdot_peak();
    match peak {
        Some(p) => println!("SDOT peak, one core: {p:.1} GMAC/s"),
        None => println!("SDOT peak: no dotprod at the effective level"),
    }
    // Scalar packs Dot4: the reader a host without SDOT/SMMLA runs.
    let isas: Vec<(Isa, Level)> = [
        (Isa::Dotprod, Level::Dotprod),
        (Isa::I8mm, Level::I8mm),
        (Isa::Scalar, Level::Scalar),
    ]
    .into_iter()
    .filter(|&(isa, _)| isa.is_supported())
    .collect();
    println!("| shape | m | k | n | ISA | GMAC/s 1T | GMAC/s 2T | 1T / SDOT peak |");
    println!("|---|---|---|---|---|---|---|---|");
    for (s, &(name, m, k, n)) in SHAPES.iter().enumerate() {
        let a = bytes(m * k, 2 * s as u64);
        let b: Vec<i8> = bytes(k * n, 2 * s as u64 + 1)
            .into_iter()
            .map(|x| x as i8)
            .collect();
        let mut out = vec![0i32; m * n];
        let macs = (m * k * n) as f64;
        for &(isa, level) in &isas {
            isa::override_level(Some(level));
            let packed = pack_b(QA::I8(&b), k, n).expect("pack B");
            isa::override_level(None);
            let mut row = Vec::new();
            for pool in &pools {
                row.push(gmacs(macs, || {
                    pool.install(|| qgemm(isa, m, QA::U8(&a), 3, &packed, &[0], &mut out))
                        .expect("qgemm")
                }));
            }
            // The SDOT peak is no bar for the scalar reader.
            let eff = match peak {
                Some(p) if isa != Isa::Scalar => format!("{:.2}", row[0] / p),
                _ => "-".to_owned(),
            };
            println!(
                "| {name} | {m} | {k} | {n} | {isa:?} | {:.1} | {:.1} | {eff} |",
                row[0], row[1]
            );
        }
    }
}
