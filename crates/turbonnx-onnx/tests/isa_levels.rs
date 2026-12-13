//! `TURBONNX_ISA` end to end, each case in a fresh child process (the variable is read once per
//! process): a bad value is refused at `Session::new`, a forced level reaches the int8 GEMM, and
//! every kernel with a NEON and a portable leaf gives the same bits at every level (G-R1, G-R3).

use std::process::Command;

use sha2::{Digest, Sha256};
use turbonnx_cpu::isa::{self, Level};
use turbonnx_cpu::{
    BinOp, Conv2dGeom, Epilogue, GemmEpilogue, Isa, MatA, MatB, PackedF32, QA, Sgemm, UnaryOp,
    avg_pool2d_f32, best_isa, binary_f32, classify_broadcast, depthwise_conv2d_f32, erf_f32,
    exp_f32, max_pool2d_f32, pack_b, pack_b_transposed, qgemm, qgemm_transposed, sigmoid_f32,
    tanh_f32, unary_f32_in_place,
};
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::Session;

/// Which child `isa_child` is: `refuse`, `qgemm` or `battery`.
const CHILD_ENV: &str = "TURBONNX_ISA_LEVELS_CHILD";
/// The prefix of the one line a child reports on.
const REPORT: &str = "ISA_CHILD ";

/// Runs `isa_child` as `kind` with `TURBONNX_ISA=isa` and returns its report line.
fn child(kind: &str, isa: &str) -> String {
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "isa_child", "--ignored", "--nocapture"])
        .env(CHILD_ENV, kind)
        .env("TURBONNX_ISA", isa)
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{kind} child, TURBONNX_ISA={isa:?}, failed:\n{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(REPORT))
        .unwrap_or_else(|| {
            panic!("{kind} child, TURBONNX_ISA={isa:?}, reported nothing:\n{stdout}")
        })
        .to_owned()
}

#[test]
#[ignore = "spawned by the tests in this file"]
fn isa_child() {
    let Ok(kind) = std::env::var(CHILD_ENV) else {
        return;
    };
    let report = match kind.as_str() {
        "refuse" => match Session::new(identity_model()) {
            Ok(_) => "ok".to_owned(),
            Err(e) => format!("err {e}"),
        },
        "qgemm" => {
            let c = isa::caps();
            format!(
                "best_isa={:?} neon={} dotprod={} i8mm={}",
                best_isa(),
                c.neon,
                c.dotprod,
                c.i8mm
            )
        }
        "battery" => battery(),
        other => panic!("unknown child {other:?}"),
    };
    println!("{REPORT}{report}");
}

fn identity_model() -> ModelProto {
    ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_string()],
                output: vec!["y".to_string()],
                op_type: "Identity".to_string(),
                ..Default::default()
            }],
            input: vec![ValueInfoProto {
                name: "x".to_string(),
                ..Default::default()
            }],
            output: vec![ValueInfoProto {
                name: "y".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// This arch, a level of the other arch, and one upper-case padded level of this arch.
fn arch_cases() -> (&'static str, &'static str, &'static str) {
    if cfg!(target_arch = "aarch64") {
        ("aarch64", "avx2", " DOTPROD ")
    } else {
        ("x86_64", "neon", " SCALAR ")
    }
}

#[test]
fn unknown_turbonnx_isa_is_refused() {
    let (arch, other, padded) = arch_cases();
    for value in ["avx3", "", other] {
        let got = child("refuse", value);
        assert!(got.starts_with("err "), "TURBONNX_ISA={value:?}: {got}");
        assert!(
            got.contains(&format!("TURBONNX_ISA={value}:")) && got.contains(arch),
            "TURBONNX_ISA={value:?}: {got}"
        );
        // The other arch's level is named as such.
        let other_arch = if arch == "aarch64" {
            "x86_64"
        } else {
            "aarch64"
        };
        if value == other {
            assert!(
                got.contains(&format!("{other} is an {other_arch} level")),
                "{got}"
            );
        }
    }
    assert_eq!(child("refuse", padded), "ok", "TURBONNX_ISA={padded:?}");
}

#[test]
fn forced_dotprod_reaches_qgemm() {
    if isa::detected().dotprod {
        assert_eq!(
            child("qgemm", "dotprod"),
            format!(
                "best_isa={:?} neon=true dotprod=true i8mm=false",
                Isa::Dotprod
            )
        );
    } else {
        println!("skipped dotprod: not detected on this host");
    }
    assert_eq!(
        child("qgemm", "scalar"),
        format!(
            "best_isa={:?} neon=false dotprod=false i8mm=false",
            Isa::Scalar
        )
    );
}

#[test]
fn kernel_battery_bits_equal_across_levels() {
    let levels = isa::levels_available();
    let hashes: Vec<(Level, String)> = levels
        .iter()
        .map(|&l| (l, child("battery", l.name())))
        .collect();
    for (l, h) in &hashes {
        println!("{:>8}: {h}", l.name());
    }
    assert!(
        hashes.iter().all(|(_, h)| *h == hashes[0].1),
        "kernel bits differ across levels: {hashes:?}"
    );
}

/// splitmix64: a fixed seed gives the same battery in every child.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in [-1, 1), with about one value in `special` drawn from `SPECIAL`.
    fn f32s(&mut self, n: usize, special: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                if special > 0 && self.below(special) == 0 {
                    SPECIAL[self.below(SPECIAL.len())]
                } else {
                    (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                }
            })
            .collect()
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

const SPECIAL: [f32; 10] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    f32::MIN_POSITIVE,
    -1e-40,
    1e-45,
    f32::MAX,
    -3.5,
];

/// Every output's bits, in order.
struct Bits(Sha256);

impl Bits {
    fn f32s(&mut self, v: &[f32]) {
        for x in v {
            self.0.update(x.to_bits().to_le_bytes());
        }
    }

    fn i32s(&mut self, v: &[i32]) {
        for x in v {
            self.0.update(x.to_le_bytes());
        }
    }
}

const EPILOGUES: [Epilogue; 7] = [
    Epilogue::None,
    Epilogue::Relu,
    Epilogue::Clip(-0.5, 0.25),
    Epilogue::HardSigmoid(0.2, 0.5),
    Epilogue::HardSwish,
    Epilogue::Sigmoid,
    Epilogue::LeakyRelu(0.1),
];

fn geom(c: usize, h: usize, w: usize, k: usize, s: usize, d: usize, p: usize) -> Conv2dGeom {
    let out = |i: usize| (i + 2 * p - (d * (k - 1) + 1)) / s + 1;
    Conv2dGeom {
        n: 2,
        c,
        h,
        w,
        kh: k,
        kw: k,
        sh: s,
        sw: s,
        dh: d,
        dw: d,
        pad_top: p as isize,
        pad_left: p as isize,
        oh: out(h),
        ow: out(w),
    }
}

/// The battery: the leaf kernels a level switches (int8 GEMM, Sgemm tile, depthwise, pools) and
/// the elementwise ones it must leave alone, hashed bit for bit. sha256 of it, as hex.
fn battery() -> String {
    let mut rng = Rng(0x15a);
    let mut h = Bits(Sha256::new());
    qgemm_sweep(&mut rng, &mut h);
    sgemm_cases(&mut rng, &mut h);
    depthwise_cases(&mut rng, &mut h);
    pool_cases(&mut rng, &mut h);
    elementwise_cases(&mut rng, &mut h);
    h.0.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn qgemm_sweep(rng: &mut Rng, h: &mut Bits) {
    for case in 0..200 {
        // Every 40th case is big enough to split over threads.
        let (m, k, n) = if case % 40 == 39 {
            (64 + rng.below(9), 250 + rng.below(9), 96 + rng.below(40))
        } else {
            (1 + rng.below(25), rng.below(70), 1 + rng.below(40))
        };
        let (a_signed, b_signed) = (rng.below(2) == 0, rng.below(2) == 0);
        let (a, b) = (rng.bytes(m * k), rng.bytes(k * n));
        let as_i8 = |v: &[u8]| v.iter().map(|&x| x as i8).collect::<Vec<i8>>();
        let (a_i, b_i) = (as_i8(&a), as_i8(&b));
        let qa = if a_signed { QA::I8(&a_i) } else { QA::U8(&a) };
        let qb = if b_signed { QA::I8(&b_i) } else { QA::U8(&b) };
        let zero = |rng: &mut Rng, signed: bool| {
            let z = rng.next() as u8;
            if signed {
                i32::from(z as i8)
            } else {
                i32::from(z)
            }
        };
        let a_zero = zero(rng, a_signed);
        let b_zero: Vec<i32> = (0..if case % 2 == 0 { 1 } else { n })
            .map(|_| zero(rng, b_signed))
            .collect();
        let packed = if case % 3 == 0 {
            pack_b_transposed(qb, k, n)
        } else {
            pack_b(qb, k, n)
        }
        .expect("pack B");
        let mut out = vec![0i32; m * n];
        qgemm(best_isa(), m, qa, a_zero, &packed, &b_zero, &mut out).expect("qgemm");
        h.i32s(&out);
        qgemm_transposed(best_isa(), m, qa, a_zero, &packed, &b_zero, &mut out).expect("qgemm_t");
        h.i32s(&out);
    }
}

fn sgemm_cases(rng: &mut Rng, h: &mut Bits) {
    let shapes = [
        (1, 1, 1),
        (3, 17, 5),
        (5, 33, 64),
        (4, 16, 129),
        (2, 40, 300),
        (7, 130, 257),
        (64, 64, 64),
        (200, 48, 72),
    ];
    for (case, &(m, n, k)) in shapes.iter().enumerate() {
        for trans_a in [false, true] {
            for trans_b in [false, true] {
                let a = rng.f32s(m * k, 0);
                let b = rng.f32s(k * n, 0);
                let c0 = rng.f32s(m * n, 0);
                let bias = rng.f32s(m, 0);
                let z = rng.f32s(m * n, 0);
                let a_ld = if trans_a { m } else { k };
                let packed = PackedF32::new(&b, k, n, trans_b).expect("pack");
                let plain = MatB::Plain {
                    data: &b,
                    ld: if trans_b { k } else { n },
                    trans: trans_b,
                };
                let ep = &EPILOGUES[case % EPILOGUES.len()];
                for (alpha, beta) in [(1.0, 0.0), (0.7, 1.0), (-1.3, 0.4)] {
                    for (bm, epilogue) in [
                        (plain, None),
                        (MatB::Packed(&packed), None),
                        (
                            plain,
                            Some(GemmEpilogue {
                                act: ep.clone(),
                                bias: Some(&bias),
                                z: Some(&z),
                                ldz: n,
                            }),
                        ),
                    ] {
                        let mut c = c0.clone();
                        Sgemm {
                            m,
                            n,
                            k,
                            alpha,
                            a: MatA {
                                data: &a,
                                ld: a_ld,
                                trans: trans_a,
                            },
                            b: bm,
                            beta,
                            epilogue,
                            parallel: true,
                        }
                        .run(&mut c, n)
                        .expect("sgemm");
                        h.f32s(&c);
                    }
                }
            }
        }
    }
}

fn depthwise_cases(rng: &mut Rng, h: &mut Bits) {
    for k in [3, 5] {
        for (s, d, p) in [(1, 1, 1), (1, 1, 0), (2, 1, 2), (1, 2, 2), (3, 1, 1)] {
            for (hh, ww) in [(7, 7), (9, 22), (16, 37)] {
                let g = geom(3, hh, ww, k, s, d, p);
                let x = rng.f32s(g.n * g.c * hh * ww, 50);
                let w = rng.f32s(g.c * k * k, 0);
                let b = rng.f32s(g.c, 0);
                let z = rng.f32s(g.n * g.c * g.oh * g.ow, 0);
                for ep in EPILOGUES {
                    for with in [false, true] {
                        let mut out = vec![0.0; g.n * g.c * g.oh * g.ow];
                        let (bias, z) = (with.then_some(&b[..]), with.then_some(&z[..]));
                        depthwise_conv2d_f32(&x, &w, bias, z, &g, &ep, &mut out)
                            .expect("depthwise");
                        h.f32s(&out);
                    }
                }
            }
        }
    }
}

fn pool_cases(rng: &mut Rng, h: &mut Bits) {
    for k in [2, 3, 5] {
        for (s, d, p) in [
            (1, 1, 0),
            (1, 1, 1),
            (2, 1, 0),
            (2, 1, 1),
            (1, 2, 2),
            (3, 1, 1),
        ] {
            for (hh, ww) in [(8, 8), (11, 29), (20, 41)] {
                let g = geom(3, hh, ww, k, s, d, p);
                if g.oh == 0 || g.ow == 0 || hh + 2 * p < d * (k - 1) + 1 {
                    continue;
                }
                let x = rng.f32s(g.n * g.c * hh * ww, 30);
                let mut out = vec![0.0; g.n * g.c * g.oh * g.ow];
                max_pool2d_f32(&x, &g, &mut out).expect("max pool");
                h.f32s(&out);
                for include_pad in [false, true] {
                    avg_pool2d_f32(&x, &g, include_pad, &mut out).expect("avg pool");
                    h.f32s(&out);
                }
            }
        }
    }
}

fn elementwise_cases(rng: &mut Rng, h: &mut Bits) {
    let unary = [
        UnaryOp::Relu,
        UnaryOp::Sigmoid,
        UnaryOp::HardSigmoid {
            alpha: 0.2,
            beta: 0.5,
        },
        UnaryOp::HardSwish,
        UnaryOp::Clip {
            min: -0.5,
            max: 0.25,
        },
        UnaryOp::Sqrt,
        UnaryOp::Exp,
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Erf,
        UnaryOp::ErfFused,
        UnaryOp::Tanh,
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: true,
            fused_erf: false,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: true,
            fused_erf: true,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: false,
            fused_erf: false,
        },
        UnaryOp::QuickGelu,
    ];
    let x = rng.f32s(4099, 20);
    for op in unary {
        let mut v = x.clone();
        unary_f32_in_place(op, &mut v);
        h.f32s(&v);
    }
    let (a, b) = (rng.f32s(2 * 3 * 41, 20), rng.f32s(2 * 3 * 41, 20));
    let row = rng.f32s(3, 0);
    let (full, one) = ([2, 3, 41], [1, 1, 1]);
    // Same, ScalarA, ScalarB and Runs.
    let cases = [
        (&a[..], full, &b[..], full),
        (&a[..1], one, &b[..], full),
        (&a[..], full, &b[..1], one),
        (&a[..], full, &row[..], [1, 3, 1]),
    ];
    for op in [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Pow,
        BinOp::Max,
        BinOp::Min,
        BinOp::PRelu,
    ] {
        for &(lhs, ls, rhs, rs) in &cases {
            let bc = classify_broadcast(&ls, &rs, &full).expect("broadcast");
            let mut out = vec![0.0; 2 * 3 * 41];
            binary_f32(op, lhs, rhs, &bc, &mut out).expect("binary");
            h.f32s(&out);
        }
    }
    // Exp, Sigmoid, Tanh and Erf on 10,000 values: the specials, subnormals both signs, and
    // random bit patterns over the whole range.
    let mut v: Vec<f32> = SPECIAL.to_vec();
    v.extend((1..=200u32).flat_map(|i| {
        let s = f32::from_bits(i * 41_000);
        [s, -s]
    }));
    while v.len() < 10_000 {
        v.push(f32::from_bits(rng.next() as u32));
    }
    for f in [exp_f32, sigmoid_f32, tanh_f32, erf_f32] {
        h.f32s(&v.iter().map(|&x| f(x)).collect::<Vec<_>>());
    }
}
