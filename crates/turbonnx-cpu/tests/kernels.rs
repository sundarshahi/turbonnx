//! Kernel parity against transformers' own code (fixture written by
//! `tools/.venv/bin/python -I tools/llm_oracle.py kernels`).
//!
//! Tolerances are f32-against-f32: a few units of f32 rounding (eps = 2^-23 ≈ 1.19e-7) scaled
//! by the size of the quantity, never a model-level bar.

use std::mem::MaybeUninit;

use safetensors::{Dtype, SafeTensors};
use turbonnx_core::TurbonnxError;
use turbonnx_cpu::{
    AttnOpts, RopeKind, RopeLayout, RopeTable, attention, erf_f32, erf_fused_in_place,
    erf_in_place, exp_cr_f32, exp_cr_in_place, gather_stride2_f32, gelu_erf, gelu_tanh, isa,
    layer_norm, layer_norm_welford, matmul_f32, rms_norm, rope_apply, silu,
    softmax_row_guarded_ref, softmax_rows_f32, softmax_rows_guarded_f32,
};

const EPS: f32 = f32::EPSILON;
const FIXTURE: &[u8] = include_bytes!("fixtures/kernels.safetensors");

fn fixture() -> SafeTensors<'static> {
    SafeTensors::deserialize(FIXTURE).expect("fixture parses")
}

fn f32s(st: &SafeTensors, name: &str) -> Vec<f32> {
    let t = st.tensor(name).unwrap_or_else(|_| panic!("missing {name}"));
    assert_eq!(t.dtype(), Dtype::F32, "{name}");
    t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn scalar_f64(st: &SafeTensors, name: &str) -> f64 {
    let t = st.tensor(name).unwrap_or_else(|_| panic!("missing {name}"));
    assert_eq!(t.dtype(), Dtype::F64, "{name}");
    let b = t.data();
    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Asserts |got - want| <= tol(i, want) everywhere and returns the worst |got - want|.
fn assert_close(what: &str, got: &[f32], want: &[f32], tol: impl Fn(usize, f32) -> f32) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        assert!(
            diff <= tol(i, w),
            "{what}[{i}]: got {g}, want {w}, diff {diff} > tol {}",
            tol(i, w)
        );
        worst = worst.max(diff);
    }
    worst
}

const POSITIONS: [usize; 4] = [0, 1, 2047, 8191];

struct RopeCase {
    name: &'static str,
    kind: RopeKind,
    head_dim: usize,
    rotary_dim: usize,
    theta: f64,
    max_pos: usize,
    layout: RopeLayout,
}

fn rope_cases() -> Vec<RopeCase> {
    let gpt_oss_yarn = |truncate| RopeKind::Yarn {
        factor: Some(32.0),
        original_max_position_embeddings: 4096,
        beta_fast: Some(32.0),
        beta_slow: Some(1.0),
        attention_factor: None,
        mscale: None,
        mscale_all_dim: None,
        truncate,
    };
    let case = |name, kind, head_dim, rotary_dim, theta, max_pos, layout| RopeCase {
        name,
        kind,
        head_dim,
        rotary_dim,
        theta,
        max_pos,
        layout,
    };
    use RopeLayout::{Interleaved, NeoX};
    vec![
        case("default", RopeKind::Default, 128, 128, 1e6, 40960, NeoX),
        case(
            "default_gemma_sliding",
            RopeKind::Default,
            256,
            256,
            1e4,
            131072,
            NeoX,
        ),
        case(
            "proportional_gemma_full",
            RopeKind::Proportional { factor: 1.0 },
            512,
            128,
            1e6,
            131072,
            NeoX,
        ),
        case(
            "linear",
            RopeKind::Linear { factor: 4.0 },
            64,
            64,
            1e4,
            40960,
            NeoX,
        ),
        case(
            "llama3",
            RopeKind::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            },
            128,
            128,
            500000.0,
            131072,
            NeoX,
        ),
        case(
            "yarn_gpt_oss",
            gpt_oss_yarn(false),
            64,
            64,
            150000.0,
            131072,
            NeoX,
        ),
        case(
            "yarn_truncate",
            gpt_oss_yarn(true),
            64,
            64,
            150000.0,
            131072,
            NeoX,
        ),
        case(
            "yarn_mscale",
            RopeKind::Yarn {
                factor: Some(4.0),
                original_max_position_embeddings: 2048,
                beta_fast: None,
                beta_slow: None,
                attention_factor: None,
                mscale: Some(1.0),
                mscale_all_dim: Some(0.707),
                truncate: true,
            },
            64,
            64,
            1e4,
            8192,
            NeoX,
        ),
        case(
            "yarn_explicit",
            RopeKind::Yarn {
                factor: None,
                original_max_position_embeddings: 4096,
                beta_fast: Some(1000.0),
                beta_slow: Some(1e-6),
                attention_factor: Some(1.25),
                mscale: None,
                mscale_all_dim: None,
                truncate: false,
            },
            64,
            64,
            1e4,
            16384,
            NeoX,
        ),
        case("partial", RopeKind::Partial, 64, 32, 1e4, 8192, NeoX),
        case(
            "interleaved",
            RopeKind::Default,
            64,
            64,
            1e4,
            131072,
            Interleaved,
        ),
        case(
            "interleaved_partial",
            RopeKind::Partial,
            64,
            32,
            1e4,
            131072,
            Interleaved,
        ),
    ]
}

/// inv_freq: transformers builds it with f32 tensor ops (`base ** (arange / dim)`, then the
/// variant's corrections); the port repeats those ops in f32 and rounds `pow` once from f64.
/// torch's vectorised f32 `pow` is off by one ulp for a few exponents, so allow 1 ulp.
///
/// Rotated values: `out = x1 * cos(p * f) - x2 * sin(p * f)`. The angle `p * f` is one f32
/// multiply in both, but a 1-ulp difference in `f` moves it by up to `p * f * eps`, and
/// `cos`/`sin` add ~1 ulp each; the pair `(x1, x2)` scales the error. So the bound is
/// `(|x1| + |x2|) * scaling * eps * (4 + 2 * p * f)` plus 4 ulp of the output, which at
/// position 8191 is ~1e-3 relative: the f32 conditioning of large angles, the same for torch.
#[test]
fn rope_variants_match_transformers() {
    let st = fixture();
    let fixture_positions: Vec<i64> = st
        .tensor("rope.positions")
        .unwrap()
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| i64::from_le_bytes(b))
        .collect();
    assert_eq!(
        fixture_positions,
        POSITIONS.map(|p| p as i64).to_vec(),
        "fixture positions"
    );
    for case in rope_cases() {
        let name = case.name;
        let table = RopeTable::new(
            case.kind,
            case.head_dim,
            case.rotary_dim,
            case.theta,
            case.max_pos,
            case.layout,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));

        let want_scaling = scalar_f64(&st, &format!("rope.{name}.attention_scaling"));
        assert_eq!(
            table.attention_scaling(),
            want_scaling,
            "{name}: attention_scaling"
        );

        let want_inv = f32s(&st, &format!("rope.{name}.inv_freq"));
        let inv_worst = assert_close(
            &format!("{name} inv_freq"),
            table.inv_freq(),
            &want_inv,
            |_, w| EPS * w.abs(),
        );

        let x = f32s(&st, &format!("rope.{name}.x"));
        let want = f32s(&st, &format!("rope.{name}.out"));
        let mut got = x.clone();
        rope_apply(&mut got, &POSITIONS, &table).unwrap_or_else(|e| panic!("{name}: {e}"));

        let head_dim = case.head_dim;
        let heads = x.len() / (POSITIONS.len() * head_dim);
        let span = 2 * want_inv.len();
        let half = span / 2;
        let scaling = want_scaling as f32;
        let worst = assert_close(&format!("{name} out"), &got, &want, |i, w| {
            let d = i % head_dim;
            let pos = POSITIONS[i / (heads * head_dim)] as f32;
            let base = i - d;
            if d >= span {
                return 0.0; // pass-through dims must be bit-exact
            }
            let (pair, partner) = match case.layout {
                RopeLayout::NeoX => (d % half, if d < half { d + half } else { d - half }),
                RopeLayout::Interleaved => (d / 2, d ^ 1),
            };
            let angle = pos * want_inv[pair];
            let mag = x[base + d].abs() + x[base + partner].abs();
            mag * scaling * EPS * (4.0 + 2.0 * angle) + 4.0 * EPS * w.abs()
        });
        println!("rope {name}: inv_freq worst {inv_worst:e}, out worst {worst:e}");
    }
}

#[test]
fn rope_rejects_bad_tables_and_inputs() {
    let shape = |r: turbonnx_core::Result<RopeTable>| matches!(r, Err(TurbonnxError::Shape(_)));
    let model = |r: turbonnx_core::Result<RopeTable>| matches!(r, Err(TurbonnxError::Model(_)));
    let new = |kind, hd, rd| RopeTable::new(kind, hd, rd, 1e4, 4096, RopeLayout::NeoX);
    let proportional = RopeKind::Proportional { factor: 1.0 };
    assert!(
        shape(new(proportional, usize::MAX - 1, 2)),
        "absurd head_dim is refused, not allocated"
    );
    assert!(
        shape(new(RopeKind::Default, 1 << 40, 1 << 40)),
        "absurd rotary_dim is refused, not allocated"
    );
    assert!(
        shape(new(RopeKind::Default, 64, 32)),
        "default needs rotary_dim == head_dim"
    );
    assert!(
        shape(new(RopeKind::Partial, 64, 64)),
        "partial needs rotary_dim < head_dim"
    );
    assert!(shape(new(RopeKind::Default, 63, 63)), "odd head_dim");
    assert!(shape(new(RopeKind::Partial, 64, 31)), "odd rotary_dim");
    assert!(shape(new(RopeKind::Partial, 64, 0)), "zero rotary_dim");
    assert!(
        model(new(RopeKind::Linear { factor: 0.0 }, 64, 64)),
        "zero factor"
    );
    assert!(
        model(RopeTable::new(
            RopeKind::Default,
            64,
            64,
            f64::NAN,
            4096,
            RopeLayout::NeoX
        )),
        "nan theta"
    );
    // Finite in f64 but 0 or infinite once rope_apply works in f32.
    assert!(
        model(new(RopeKind::Linear { factor: 1e-300 }, 64, 64)),
        "factor that is 0 in f32"
    );
    let yarn = RopeKind::Yarn {
        factor: Some(4.0),
        original_max_position_embeddings: 64,
        beta_fast: None,
        beta_slow: None,
        attention_factor: Some(1e39),
        mscale: None,
        mscale_all_dim: None,
        truncate: true,
    };
    assert!(model(new(yarn, 64, 64)), "attention scaling past f32");

    let table = new(RopeKind::Default, 8, 8).unwrap();
    let mut x = vec![1.0; 8 * 3];
    assert!(matches!(
        rope_apply(&mut x, &[0, 1], &table),
        Err(TurbonnxError::Shape(_))
    ));
    let mut x = vec![1.0; 8];
    assert!(matches!(
        rope_apply(&mut x, &[4096], &table),
        Err(TurbonnxError::Shape(_))
    ));
    assert!(rope_apply(&mut x, &[4095], &table).is_ok());
}

struct AttnCase {
    name: &'static str,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    scale: f32,
    window: Option<usize>,
    softcap: Option<f32>,
    sinks: bool,
}

/// Scores are dot products of length head_dim (<= 32) in f32, then softmax and a weighted sum
/// over <= 12 keys; torch's matmul sums in a different order. Inputs are O(1), so allow
/// 16 ulp of 1 plus 8 ulp relative (about 2e-6), far below any masking, window or sink
/// mistake, which moves outputs by 1e-2 or more.
#[test]
fn attention_gqa_window_softcap_match() {
    let st = fixture();
    let case = |name, n_heads, n_kv_heads, head_dim, pos, scale, window, softcap, sinks| AttnCase {
        name,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        scale,
        window,
        softcap,
        sinks,
    };
    let cases = [
        case("gqa_prefill", 4, 2, 16, 0, 0.25, None, None, false),
        case("window_offset", 4, 2, 16, 6, 0.25, Some(3), None, false),
        case(
            "softcap_window",
            2,
            1,
            16,
            0,
            0.25,
            Some(2),
            Some(5.0),
            false,
        ),
        case("sinks_window", 4, 2, 16, 8, 0.25, Some(4), None, true),
        case("sinks_full", 4, 1, 16, 0, 0.25, None, None, true),
        case(
            "decode_one",
            8,
            2,
            32,
            8,
            1.0 / 32f32.sqrt(),
            None,
            None,
            false,
        ),
    ];
    for c in cases {
        let name = c.name;
        let q = f32s(&st, &format!("attn.{name}.q"));
        let k = f32s(&st, &format!("attn.{name}.k"));
        let v = f32s(&st, &format!("attn.{name}.v"));
        let want = f32s(&st, &format!("attn.{name}.out"));
        let sinks = c.sinks.then(|| f32s(&st, &format!("attn.{name}.sinks")));
        let opts = AttnOpts {
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            scale: c.scale,
            window: c.window,
            softcap: c.softcap,
            sinks: sinks.as_deref(),
        };
        let got = attention(&q, &k, &v, c.pos, &opts).unwrap_or_else(|e| panic!("{name}: {e}"));
        let worst = assert_close(&format!("attention {name}"), &got, &want, |_, w| {
            16.0 * EPS + 8.0 * EPS * w.abs()
        });
        println!("attention {name}: worst {worst:e}");
    }
}

#[test]
fn attention_rejects_bad_shapes() {
    let opts = AttnOpts {
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 8,
        scale: 1.0,
        window: None,
        softcap: None,
        sinks: None,
    };
    let q = vec![0.0; 4 * 8];
    let kv = vec![0.0; 3 * 2 * 8];
    let shape = |r: turbonnx_core::Result<Vec<f32>>| matches!(r, Err(TurbonnxError::Shape(_)));
    assert!(attention(&q, &kv, &kv, 2, &opts).is_ok());
    assert!(shape(attention(&q, &kv, &kv, 3, &opts)), "cache too short");
    assert!(shape(attention(&q[1..], &kv, &kv, 0, &opts)), "ragged q");
    assert!(shape(attention(&q, &kv, &kv[8..], 0, &opts)), "k/v lengths");
    assert!(
        shape(attention(
            &q,
            &kv,
            &kv,
            0,
            &AttnOpts {
                n_kv_heads: 3,
                ..opts
            }
        )),
        "heads not a multiple of kv heads"
    );
    assert!(
        shape(attention(
            &q,
            &kv,
            &kv,
            0,
            &AttnOpts {
                window: Some(0),
                ..opts
            }
        )),
        "zero window"
    );
    assert!(
        shape(attention(
            &q,
            &kv,
            &kv,
            0,
            &AttnOpts {
                sinks: Some(&[0.0; 3]),
                ..opts
            }
        )),
        "sinks per head"
    );
    assert!(
        shape(attention(&q, &kv, &kv, usize::MAX, &opts)),
        "position overflow"
    );
}

/// Mean of squares: torch and the port sum 64 squares in different orders; then one rsqrt, two
/// multiplies. 8 ulp relative to the output.
#[test]
fn rms_norm_plus_one_match() {
    let st = fixture();
    let x = f32s(&st, "norm.x");
    for (name, plus_one) in [("rms_norm", false), ("rms_norm_plus_one", true)] {
        let w = f32s(&st, &format!("{name}.w"));
        let want = f32s(&st, &format!("{name}.out"));
        let mut got = vec![0.0; x.len()];
        rms_norm(&x, &w, 1e-6, plus_one, &mut got).unwrap();
        let worst = assert_close(name, &got, &want, |_, w| 8.0 * EPS * w.abs());
        println!("{name}: worst {worst:e}");
    }
    let mut out = vec![0.0; 10];
    assert!(matches!(
        rms_norm(&[1.0; 10], &[1.0; 4], 1e-6, false, &mut out),
        Err(TurbonnxError::Shape(_))
    ));
    assert!(matches!(
        rms_norm(&[1.0; 8], &[1.0; 4], 1e-6, false, &mut out),
        Err(TurbonnxError::Shape(_))
    ));
}

/// Mean, centred variance, rsqrt, scale and shift: 8 ulp of the output's magnitude, with an
/// absolute floor of 8 ulp of 1 because the shift can cancel the normalised value.
#[test]
fn layer_norm_match() {
    let st = fixture();
    let x = f32s(&st, "norm.x");
    let w = f32s(&st, "layer_norm.w");
    let b = f32s(&st, "layer_norm.b");
    let want = f32s(&st, "layer_norm.out");
    let mut got = vec![0.0; x.len()];
    layer_norm(&x, &w, Some(&b), 1e-5, &mut got).unwrap();
    let worst = assert_close("layer_norm", &got, &want, |_, w| {
        8.0 * EPS * (1.0 + w.abs())
    });
    println!("layer_norm: worst {worst:e}");
    let mut out = vec![0.0; 8];
    assert!(matches!(
        layer_norm(&[1.0; 8], &[1.0; 4], Some(&[0.0; 3]), 1e-5, &mut out),
        Err(TurbonnxError::Shape(_))
    ));
}

/// Each activation is a handful of f32 ops plus one exp/tanh/erf whose torch implementation
/// differs from the platform's by about an ulp: 4 ulp of the output. GELU's `1 + tanh` and
/// `1 + erf` cancel for negative x, where an ulp of 1 in that term moves the output by
/// `|x| / 2 * eps`, so add `|x| * eps`.
#[test]
fn activations_match() {
    let st = fixture();
    let x = f32s(&st, "act.x");
    type Act = fn(&mut [f32]);
    let acts: [(&str, Act); 3] = [
        ("silu", silu),
        ("gelu_tanh", gelu_tanh),
        ("gelu_erf", gelu_erf),
    ];
    for (name, act) in acts {
        let want = f32s(&st, &format!("act.{name}"));
        let mut got = x.clone();
        act(&mut got);
        let worst = assert_close(name, &got, &want, |i, w| {
            4.0 * EPS * w.abs() + EPS * x[i].abs()
        });
        println!("{name}: worst {worst:e}");
    }
}

/// Naive reference in f64; the f32 result may differ by the standard dot-product bound
/// gamma_k * sum|a_i * b_i| with gamma_k ~ k * eps (2x for safety).
#[test]
fn matmul_matches_naive() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    for (m, k, n) in [
        (1, 1, 1),
        (1, 64, 48),
        (7, 33, 5),
        (16, 128, 96),
        (3, 1000, 2),
        // On aarch64 the multi-row kernel (2 to 16 rows, n > 256, k > 2), including a 1-row
        // tile and a lone last weight row; then each of its edges, which go to gemm.
        (5, 64, 300),
        (16, 1027, 257),
        (3, 3, 301),
        (17, 64, 300),
        (2, 64, 256),
        (3, 2, 300),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| rand()).collect();
        let b_t: Vec<f32> = (0..n * k).map(|_| rand()).collect();
        let mut got = vec![f32::NAN; m * n];
        matmul_f32(&a, &b_t, m, k, n, &mut got).unwrap();
        for i in 0..m {
            for j in 0..n {
                let (mut exact, mut abs) = (0f64, 0f64);
                for kk in 0..k {
                    let p = f64::from(a[i * k + kk]) * f64::from(b_t[j * k + kk]);
                    exact += p;
                    abs += p.abs();
                }
                let diff = (f64::from(got[i * n + j]) - exact).abs();
                let tol = 2.0 * k as f64 * f64::from(EPS) * abs;
                assert!(diff <= tol, "{m}x{k}x{n} [{i},{j}]: diff {diff} > {tol}");
            }
        }
    }
    let mut out = vec![1.0; 6];
    matmul_f32(&[], &[], 2, 0, 3, &mut out).unwrap();
    assert_eq!(out, vec![0.0; 6], "k = 0 gives zeros");
    let shape = |r: turbonnx_core::Result<()>| matches!(r, Err(TurbonnxError::Shape(_)));
    assert!(shape(matmul_f32(
        &[0.0; 5],
        &[0.0; 6],
        2,
        3,
        2,
        &mut [0.0; 4]
    )));
    assert!(shape(matmul_f32(
        &[0.0; 6],
        &[0.0; 6],
        2,
        3,
        2,
        &mut [0.0; 5]
    )));
    assert!(shape(matmul_f32(&[], &[], usize::MAX, 2, 1, &mut [])));
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Threads split matmul and attention only over independent outputs, each keeping its serial
/// reduction order, so an 8-thread pool gives the bits a 1-thread pool gives. The m = 1 cases
/// span several column blocks, with ragged ends and a block count that does not divide n.
#[test]
fn threads_do_not_change_bits() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    for (m, k, n) in [
        (1, 1024, 1025),
        (1, 1024, 3072),
        (1, 1000, 4099),
        (1, 3, 5000),
        (2, 256, 2000),
        (7, 1024, 3072),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| rand()).collect();
        let b_t: Vec<f32> = (0..n * k).map(|_| rand()).collect();
        let run = |pool: &rayon::ThreadPool| {
            let mut out = vec![f32::NAN; m * n];
            pool.install(|| matmul_f32(&a, &b_t, m, k, n, &mut out))
                .unwrap();
            out
        };
        assert_eq!(bits(&run(&one)), bits(&run(&many)), "matmul {m}x{k}x{n}");
    }
    // qwen3-0.6B's attention shape: 16 query heads over 8 kv heads of 128.
    for (n_q, pos, window) in [(1, 39, None), (9, 31, None), (9, 31, Some(7))] {
        let kv_len = pos + n_q;
        let q: Vec<f32> = (0..n_q * 16 * 128).map(|_| rand()).collect();
        let k: Vec<f32> = (0..kv_len * 8 * 128).map(|_| rand()).collect();
        let v: Vec<f32> = (0..kv_len * 8 * 128).map(|_| rand()).collect();
        let opts = AttnOpts {
            n_heads: 16,
            n_kv_heads: 8,
            head_dim: 128,
            scale: 128f32.sqrt().recip(),
            window,
            softcap: Some(30.0),
            sinks: None,
        };
        let run = |pool: &rayon::ThreadPool| pool.install(|| attention(&q, &k, &v, pos, &opts));
        assert_eq!(
            bits(&run(&one).unwrap()),
            bits(&run(&many).unwrap()),
            "attention n_q {n_q} window {window:?}"
        );
    }
}

/// `a * b + c` as ORT's build of `layer_norm_impl.cc` rounds it: once (contracted to an FMA)
/// on aarch64 and with `+fma`, twice on baseline x86_64, which has no FMA instruction.
fn ort_fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// ORT's `ComputeJob` (`layer_norm_impl.cc`), one row at a time, with its multiply-adds as
/// `fma` rounds them: the order `layer_norm_welford` must keep for every row.
fn welford_row(
    x: &[f32],
    s: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
    fma: fn(f32, f32, f32) -> f32,
) -> (f32, f32) {
    let (mut mean, mut m2) = (0.0f32, 0.0f32);
    for (h, &v) in x.iter().enumerate() {
        let delta = v - mean;
        mean += delta / (h + 1) as f32;
        m2 = fma(delta, v - mean, m2);
    }
    let std_dev = (m2 / x.len() as f32 + eps).sqrt();
    for (i, o) in out.iter_mut().enumerate() {
        let q = (x[i] - mean) / std_dev;
        *o = b.map_or(q * s[i], |b| fma(q, s[i], b[i]));
    }
    (mean, 1.0 / std_dev)
}

/// On baseline x86_64 ORT's LayerNorm rounds each multiply-add twice. A fused rounding there
/// (`f32::mul_add`, a libm call per element) differs in the last bits of about 29% of
/// outputs, and with the optimiser's fused LayerNorm it moved stt_int8's x86 argmax.
#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
#[test]
fn layer_norm_welford_is_unfused_on_baseline_x86() {
    let (rows, n) = (64, 256);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 6.0 - 2.0
    };
    let x: Vec<f32> = (0..rows * n).map(|_| rand()).collect();
    let s: Vec<f32> = (0..n).map(|_| rand()).collect();
    let b: Vec<f32> = (0..n).map(|_| rand()).collect();
    let (mut unfused, mut fused) = (vec![0.0; rows * n], vec![0.0; rows * n]);
    for ((xr, u), f) in x
        .chunks_exact(n)
        .zip(unfused.chunks_exact_mut(n))
        .zip(fused.chunks_exact_mut(n))
    {
        welford_row(xr, &s, Some(&b), 1e-5, u, |a, b, c| a * b + c);
        welford_row(xr, &s, Some(&b), 1e-5, f, f32::mul_add);
    }
    assert_ne!(
        bits(&unfused),
        bits(&fused),
        "the case cannot tell the two apart"
    );
    let (mut out, mut mean, mut inv) = (vec![0.0; rows * n], vec![0.0; rows], vec![0.0; rows]);
    layer_norm_welford(&x, &s, Some(&b), 1e-5, &mut out, &mut mean, &mut inv).unwrap();
    assert_eq!(bits(&out), bits(&unfused));
}

/// Rows run four at a time and, past 32 Ki values, on rayon threads: every row still gives
/// the one-row loop's bits, whole groups and leftover rows alike, on one thread or eight.
#[test]
fn layer_norm_welford_is_ort_row_by_row() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 6.0 - 2.0
    };
    let mut cases: Vec<(usize, usize)> = [1, 2, 3, 4, 5, 7, 8, 9]
        .into_iter()
        .flat_map(|r| [1, 3, 48, 513].map(|n| (r, n)))
        .collect();
    cases.extend([(97, 512), (1030, 48), (65, 1024)]);
    for (rows, n) in cases {
        let x: Vec<f32> = (0..rows * n).map(|_| rand()).collect();
        let s: Vec<f32> = (0..n).map(|_| rand()).collect();
        let b: Vec<f32> = (0..n).map(|_| rand()).collect();
        for bias in [None, Some(b.as_slice())] {
            let mut want = vec![0.0; rows * n];
            let mut want_stats = Vec::new();
            for (xr, or) in x.chunks_exact(n).zip(want.chunks_exact_mut(n)) {
                want_stats.push(welford_row(xr, &s, bias, 1e-5, or, ort_fma));
            }
            for pool in [&one, &many] {
                let (mut out, mut mean, mut inv) = (
                    vec![f32::NAN; rows * n],
                    vec![f32::NAN; rows],
                    vec![f32::NAN; rows],
                );
                pool.install(|| {
                    layer_norm_welford(&x, &s, bias, 1e-5, &mut out, &mut mean, &mut inv)
                })
                .unwrap();
                let what = format!(
                    "{rows}x{n} bias {} threads {}",
                    bias.is_some(),
                    pool.current_num_threads()
                );
                assert_eq!(bits(&out), bits(&want), "{what}");
                assert_eq!(
                    bits(&mean),
                    bits(&want_stats.iter().map(|t| t.0).collect::<Vec<_>>()),
                    "{what}"
                );
                assert_eq!(
                    bits(&inv),
                    bits(&want_stats.iter().map(|t| t.1).collect::<Vec<_>>()),
                    "{what}"
                );
            }
        }
    }
    let shape = |r: Result<(), TurbonnxError>| matches!(r, Err(TurbonnxError::Shape(_)));
    let (mut out, mut m, mut r) = (vec![0.0; 8], vec![0.0; 2], vec![0.0; 2]);
    assert!(shape(layer_norm_welford(
        &[1.0; 8],
        &[1.0; 4],
        Some(&[0.0; 3]),
        1e-5,
        &mut out,
        &mut m,
        &mut r
    )));
    assert!(shape(layer_norm_welford(
        &[1.0; 8],
        &[1.0; 4],
        None,
        1e-5,
        &mut out,
        &mut m[..1],
        &mut r
    )));
    assert!(shape(layer_norm_welford(
        &[1.0; 8],
        &[],
        None,
        1e-5,
        &mut out,
        &mut m,
        &mut r
    )));
}

/// xorshift64 in [0, 1).
fn unit_rng(mut seed: u64) -> impl FnMut() -> f32 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// `isa::override_level` is process-wide and libtest runs these tests in parallel: every test
/// here that sets the level, or needs a given one, holds this.
static LEVEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `f` at each level in `levels` (all of them reachable on this CPU), holding `LEVEL`,
/// then returns to the environment's level.
fn at_levels(levels: &[isa::Level], f: impl Fn(isa::Level)) {
    let _held = LEVEL.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            isa::override_level(None);
        }
    }
    let _reset = Reset;
    for &level in levels {
        isa::override_level(Some(level));
        f(level);
    }
}

/// The levels with a NEON arm and the portable one below them: the two bodies every NEON
/// kernel here has.
fn both_bodies() -> Vec<isa::Level> {
    if cfg!(target_arch = "aarch64") {
        vec![isa::Level::Neon, isa::Level::Scalar]
    } else {
        vec![isa::Level::Scalar]
    }
}

/// The NEON body gives `erf_f32`'s bits for every value: small and large halves mixed within a
/// vector, the specials, the subnormals and the split boundary's neighbours, at every offset
/// and tail length. Run at `neon` (asserted on) and at `scalar`, under `LEVEL`, so a parallel
/// test cannot drop it to the portable loop.
#[test]
fn erf_neon_bits_equal_scalar() {
    let mut rand = unit_rng(0x2545_f491_4f6c_dd1d);
    let mut x: Vec<f32> = (0..100_000)
        .map(|i| {
            let u = rand();
            match i % 5 {
                0 => u * 2.0 - 1.0,
                1 => (u * 2.0 - 1.0) * 5.0,
                2 => (u * 2.0 - 1.0) * 1e4,
                3 => 0.921875 + (u - 0.5) * 1e-3,
                _ => (u * 2.0 - 1.0) * 1e-30,
            }
        })
        .collect();
    let b = 0.921875f32;
    x.extend([
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::from_bits(0x807f_ffff),
        3.925,
        -3.925,
        f32::MAX,
        f32::MIN,
    ]);
    for v in [b, -b] {
        x.extend([
            f32::from_bits(v.to_bits() - 1),
            v,
            f32::from_bits(v.to_bits() + 1),
        ]);
    }
    let want: Vec<u32> = x.iter().map(|&v| erf_f32(v).to_bits()).collect();
    at_levels(&both_bodies(), |level| {
        assert_eq!(isa::caps().neon, level == isa::Level::Neon, "{level:?}");
        let mut got = x.clone();
        erf_in_place(&mut got);
        assert_eq!(bits(&got), want, "{level:?} whole slice");
        for start in 0..8 {
            for len in [0, 1, 3, 4, 5, 7, 8, 9, 31] {
                let end = (x.len() - 32 + start + len).min(x.len());
                let from = x.len() - 32 + start;
                let mut got = x[from..end].to_vec();
                erf_in_place(&mut got);
                assert_eq!(
                    bits(&got),
                    want[from..end],
                    "{level:?} offset {start} len {len}"
                );
            }
        }
    });
}

/// `erf_in_place` keeps `erf_f32`'s bits: 100,003 seeded values, half of them in runs of 32
/// inside the split with at most one value past it (so groups with one large lane, or none,
/// are common), plus the specials and the neighbours of the split and of the range's end, at
/// every offset 0..4 and slice length 0..=40, at `neon` and at `scalar`.
#[test]
fn erf_in_place_keeps_bits_on_mixed_blocks() {
    let mut rand = unit_rng(0x9e37_79b9_7f4a_7c15);
    let mut x: Vec<f32> = (0..100_003)
        .map(|i| {
            let s = rand() * 2.0 - 1.0;
            let block = i / 64;
            match i % 64 {
                k if k < 32 => s * 5.0,
                k if block % 3 == 0 && k == 32 + block % 32 => 2.5 * s.signum(),
                _ => s * 0.9,
            }
        })
        .collect();
    x.extend([
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ]);
    for v in [3.925f32, -3.925, 0.921875, -0.921875] {
        x.extend([
            f32::from_bits(v.to_bits() - 1),
            v,
            f32::from_bits(v.to_bits() + 1),
        ]);
    }
    let want: Vec<u32> = x.iter().map(|&v| erf_f32(v).to_bits()).collect();
    let n = x.len();
    at_levels(&both_bodies(), |level| {
        assert_eq!(isa::caps().neon, level == isa::Level::Neon, "{level:?}");
        for off in 0..4 {
            let mut got = x[off..].to_vec();
            erf_in_place(&mut got);
            assert_eq!(bits(&got), want[off..], "{level:?} whole slice from {off}");
            for base in [0, 64 * 7 + 20, n / 2, n - 44] {
                for len in 0..=40 {
                    let from = base + off;
                    let mut got = x[from..from + len].to_vec();
                    erf_in_place(&mut got);
                    assert_eq!(
                        bits(&got),
                        want[from..from + len],
                        "{level:?} at {from} len {len}"
                    );
                }
            }
        }
    });
}

/// One ORT run of the oracle's tail runs: `len` values from `start`, and ORT's outputs.
struct ErfTailRun {
    start: usize,
    ort: Vec<f32>,
}

/// The oracle of `tools/erf_oracle.py`: the inputs (the seeded ones regenerated with the
/// script's generator, then the specials the file holds), ORT 1.32's Erf of each, and the
/// tail runs (lengths 4k + 1..3, whose last values take MLAS's scalar tail).
fn erf_oracle() -> (Vec<f32>, Vec<f32>, Vec<ErfTailRun>) {
    let data: &[u8] = include_bytes!("data/erf_ort132_aarch64.bin");
    assert_eq!(&data[..8], b"TNXERF02");
    let seed = u64::from_le_bytes(data[8..16].try_into().unwrap());
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let (seeded, special) = (word(16), word(20));
    let f32s = |from: usize, n: usize| -> Vec<f32> {
        data[from..from + 4 * n]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let mut rand = unit_rng(seed);
    let mut x: Vec<f32> = (0..seeded)
        .map(|i| {
            let u = rand();
            let s = u * 2.0 - 1.0;
            match i % 4 {
                0 => s * 5.0,
                1 => s,
                2 => {
                    let near = 0.921875 + (u - 0.5) * 1e-3;
                    if i % 8 == 2 { near } else { -near }
                }
                _ => s * 1e4,
            }
        })
        .collect();
    x.extend(f32s(24, special));
    let ort = f32s(24 + 4 * special, seeded + special);
    let at = 24 + 4 * (seeded + 2 * special);
    let count = word(at);
    let mut out = at + 4 + 8 * count;
    let runs: Vec<ErfTailRun> = (0..count)
        .map(|r| {
            let (start, len) = (word(at + 4 + 8 * r), word(at + 8 + 8 * r));
            let ort = f32s(out, len);
            out += 4 * len;
            ErfTailRun { start, ort }
        })
        .collect();
    assert_eq!(data.len(), out, "file length");
    (x, ort, runs)
}

/// `got` is ORT's `want`: by `to_bits` on aarch64, where the port fuses as MLAS does; elsewhere
/// (no fused multiply-add) within 1 ulp, a NaN as a NaN.
fn erf_ort_matches(got: f32, want: f32) -> bool {
    if cfg!(target_arch = "aarch64") || got.to_bits() == want.to_bits() {
        return got.to_bits() == want.to_bits();
    }
    if want.is_nan() {
        return got.is_nan();
    }
    got.is_sign_negative() == want.is_sign_negative() && got.to_bits().abs_diff(want.to_bits()) <= 1
}

/// MLAS's fused Erf, ported, gives ORT 1.32's bits on aarch64 for every value of the oracle
/// file (200,000 seeded and the specials), at every ISA level this CPU has, so the NEON and
/// portable bodies agree; a value's bits do not depend on its place in the slice (offsets
/// 0..4, lengths 0..=40, tails included). The tail runs hold ORT's own outputs for slices of
/// length 4k + 1..3, whose last values go through MLAS's scalar tail, and those match too, as
/// do the values inside the split run side by side (vectors with no lane past it).
#[test]
fn erf_fused_matches_ort_1_32_bits() {
    let (x, ort, runs) = erf_oracle();
    assert_eq!(x.len(), 200_028);
    assert_eq!(runs.len(), 6_084);
    assert!(runs.iter().all(|r| r.ort.len() % 4 != 0));
    let n = x.len();
    let check = |label: &str, from: usize, got: &[f32]| {
        let want = &ort[from..from + got.len()];
        if let Some(k) = got
            .iter()
            .zip(want)
            .position(|(&g, &w)| !erf_ort_matches(g, w))
        {
            panic!(
                "{label}: first difference at {} (x {:e}): got {:e} ({:#x}), ORT {:e} ({:#x})",
                from + k,
                x[from + k],
                got[k],
                got[k].to_bits(),
                want[k],
                want[k].to_bits()
            );
        }
    };
    at_levels(&isa::levels_available(), |level| {
        let mut got = x.clone();
        erf_fused_in_place(&mut got);
        check(&format!("{level:?} whole"), 0, &got);
        for off in 0..4 {
            for base in [0, n / 2, n - 44] {
                for len in 0..=40 {
                    let from = base + off;
                    let mut got = x[from..from + len].to_vec();
                    erf_fused_in_place(&mut got);
                    check(&format!("{level:?} at {from} len {len}"), from, &got);
                }
            }
        }
        // The values inside the split side by side: whole vectors with no lane past it.
        let inside: Vec<usize> = (0..n).filter(|&i| x[i].abs() <= 0.921875).collect();
        let mut got: Vec<f32> = inside.iter().map(|&i| x[i]).collect();
        erf_fused_in_place(&mut got);
        for (&g, &i) in got.iter().zip(&inside) {
            assert!(
                erf_ort_matches(g, ort[i]),
                "{level:?} inside the split, value {i} (x {:e}): got {:#x}, ORT {:#x}",
                x[i],
                g.to_bits(),
                ort[i].to_bits()
            );
        }
        for (i, run) in runs.iter().enumerate() {
            let mut got = x[run.start..run.start + run.ort.len()].to_vec();
            erf_fused_in_place(&mut got);
            if let Some(k) = got
                .iter()
                .zip(&run.ort)
                .position(|(&g, &w)| !erf_ort_matches(g, w))
            {
                panic!(
                    "{level:?} tail run {i} (start {}, len {}): position {k} (x {:e}): got {:#x}, ORT {:#x}",
                    run.start,
                    got.len(),
                    x[run.start + k],
                    got[k].to_bits(),
                    run.ort[k].to_bits()
                );
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[path = "common/softmax_oracle.rs"]
mod softmax_oracle;

/// LogSoftmax's last step subtracts `ln(sum)`, the platform's `logf`; the oracle's is macOS's.
/// On macOS every output is ORT's by `to_bits`. Elsewhere (glibc, musl) `logf` may differ from
/// macOS's by an ulp, which moves `ln(sum)` by at most 8.32 eps (the largest sum is 4096 and
/// ln 4096 < 8.32) and the rounded `x - max - ln` by one more ulp of the output: there the
/// bound is that, and a non-finite output still matches by `to_bits`. Where the output rounds
/// into the binade above `want`, that rounding can add half an ulp more than `ulp(want)`; it
/// needs `ln(sum)` ≥ 8 (8 eps of difference) and an output just below 16 (`|out| ≥ ln(sum)`,
/// so 8 cannot be crossed). Only the oracle's 4096-long rows of values within 1e-3 of their max
/// reach `ln(sum)` ≥ 8, and all their outputs lie in -8.32..-8.31, so no case reaches the gap.
#[cfg(target_arch = "aarch64")]
fn log_softmax_matches(got: f32, want: f32) -> bool {
    if cfg!(target_os = "macos") || !want.is_finite() {
        return got.to_bits() == want.to_bits();
    }
    let ulp = f32::from_bits(want.abs().to_bits() + 1) - want.abs();
    (got - want).abs() <= 8.32 * f32::EPSILON + ulp
}

/// MLAS's softmax, ported, gives ORT 1.32's bits on aarch64 for every row of the oracle file
/// (NaN rows included) at every ISA level this CPU has, so NEON and the portable body agree.
/// Softmax uses no libm, so it is `to_bits` on every aarch64 host; LogSoftmax is
/// `log_softmax_matches`.
#[cfg(target_arch = "aarch64")]
#[test]
fn softmax_matches_ort_1_32_bits() {
    let cases = softmax_oracle::softmax_cases();
    assert_eq!(cases.len(), 14);
    at_levels(&isa::levels_available(), |level| {
        for case in &cases {
            assert_eq!(case.x.len(), case.rows * case.row_len);
            for log in [false, true] {
                let want = if log {
                    &case.log_softmax
                } else {
                    &case.softmax
                };
                let mut got = case.x.clone();
                softmax_rows_f32(&mut got, case.row_len, log).unwrap();
                let same = |g: f32, w: f32| {
                    if log {
                        log_softmax_matches(g, w)
                    } else {
                        g.to_bits() == w.to_bits()
                    }
                };
                let bad = got.iter().zip(want).position(|(&g, &w)| !same(g, w));
                if let Some(k) = bad {
                    panic!(
                        "{level:?} row_len {} log {log}: first difference at {k}: got {:e}, ORT {:e}",
                        case.row_len, got[k], want[k]
                    );
                }
            }
        }
    });
}

/// A row holding a NaN (quiet or signalling, either sign, any payload) or a `+inf` comes out
/// as `f32::NAN` in every slot, at every level: the NaN does not depend on which operand order
/// the compiler picked. An input NaN's payload and sign are not kept (ORT keeps them; see
/// `nan_row`).
#[test]
fn softmax_nan_rows_are_one_nan() {
    let odd = [
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_0042),
        f32::from_bits(0x7f80_0777), // signalling
        f32::from_bits(0xff80_0001), // signalling, negative
        f32::INFINITY,
    ];
    let mut rows = Vec::new();
    for len in [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 21] {
        for (a, b) in [(0, 1), (0, 2), (2, 3), (1, 3), (4, 4), (4, 0)] {
            for (pa, pb) in [(0, len - 1), (len / 2, 0), (len - 1, len / 3)] {
                let mut row: Vec<f32> = (0..len).map(|k| k as f32 * 0.37 - 2.0).collect();
                row[pa] = odd[a];
                row[pb] = odd[b];
                rows.push(row);
            }
        }
        // A lone `+inf` among finite values: `inf - inf` makes the sum NaN.
        for p in [0, len / 2, len - 1] {
            let mut row: Vec<f32> = (0..len).map(|k| k as f32 * 0.37 - 2.0).collect();
            row[p] = f32::INFINITY;
            rows.push(row);
        }
    }
    at_levels(&isa::levels_available(), |level| {
        for log in [false, true] {
            for row in &rows {
                let mut y = row.clone();
                softmax_rows_f32(&mut y, row.len(), log).unwrap();
                assert!(
                    bits(&y).iter().all(|&b| b == f32::NAN.to_bits()),
                    "{level:?} log {log} {row:?} gave {:x?}",
                    bits(&y)
                );
            }
        }
    });
}

/// Rows split across threads only whole, so 8 threads give 1 thread's bits; a bad shape is
/// `Err`, never a panic.
#[test]
fn softmax_threads_do_not_change_bits() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let mut rand = unit_rng(0x9e37_79b9_7f4a_7c15);
    for (rows, row_len) in [(64, 1000), (300, 300), (2, 40_000), (5000, 7), (1, 17)] {
        let x: Vec<f32> = (0..rows * row_len).map(|_| rand() * 40.0 - 20.0).collect();
        for log in [false, true] {
            let run = |pool: &rayon::ThreadPool| {
                let mut y = x.clone();
                pool.install(|| softmax_rows_f32(&mut y, row_len, log))
                    .unwrap();
                y
            };
            assert_eq!(
                bits(&run(&one)),
                bits(&run(&many)),
                "{rows}x{row_len} log {log}"
            );
        }
    }
    let shape = |r: Result<(), TurbonnxError>| matches!(r, Err(TurbonnxError::Shape(_)));
    assert!(shape(softmax_rows_f32(&mut [1.0; 6], 4, false)));
    assert!(shape(softmax_rows_f32(&mut [1.0; 6], 0, true)));
    assert!(softmax_rows_f32(&mut [], 0, false).is_ok());
    assert!(softmax_rows_f32(&mut [], 5, false).is_ok());
}

/// The guarded Softmax runs four rows in four lanes, each row's maximum, exponentials,
/// left-to-right sum and divides its own, so every row has the bits `softmax_row_guarded_ref`
/// gives it alone: every row count 1..=9 (whole fours and leftovers), every tail length, the
/// special rows in every lane (among them rows whose maximum is a signed zero, -0 before +0
/// and +0 before -0, and a lone -0 or +0), at 1, 4 and 8 threads and every level this CPU has.
#[test]
fn guarded_softmax_rows_in_lanes_keep_bits() {
    let pools = [1, 4, 8].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    let mut rand = unit_rng(0x5851_f42d_4c95_7f2d);
    let mut cases = Vec::new();
    for len in [1, 2, 3, 4, 5, 7, 8, 31, 300, 580, 1500, 4097] {
        for rows in 1..=9 {
            let mut x = Vec::new();
            for r in 0..rows {
                let mut row: Vec<f32> = (0..len).map(|_| rand() * 40.0 - 20.0).collect();
                let p = (r * 7 + rows) % len;
                match (r + rows) % 7 {
                    0 => row.fill(f32::NEG_INFINITY),
                    1 => row[p] = f32::NAN,
                    2 => row[p] = f32::INFINITY,
                    3 => row.iter_mut().for_each(|v| *v = -1e30 * (1.0 + v.abs())),
                    // All values <= 0 with both zeros, so the maximum is a signed zero:
                    // -0 first (4) or +0 first (5); a row of one holds the one zero.
                    k @ (4 | 5) => {
                        row.iter_mut().for_each(|v| *v = -v.abs());
                        let (lo, hi) = if k == 4 { (-0.0, 0.0) } else { (0.0, -0.0) };
                        if len == 1 {
                            row[0] = lo;
                        } else {
                            let a = p.min(len - 2);
                            row[a] = lo;
                            row[a + 1] = hi;
                        }
                    }
                    _ => {}
                }
                x.extend(row);
            }
            let mut want = x.clone();
            want.chunks_mut(len).for_each(softmax_row_guarded_ref);
            cases.push((len, rows, x, bits(&want)));
        }
    }
    at_levels(&isa::levels_available(), |level| {
        for pool in &pools {
            for (len, rows, x, want) in &cases {
                let mut got = x.clone();
                pool.install(|| softmax_rows_guarded_f32(&mut got, *len))
                    .unwrap();
                assert_eq!(
                    &bits(&got),
                    want,
                    "{level:?} {} threads, {rows} rows of {len}",
                    pool.current_num_threads()
                );
            }
        }
    });
    let shape = |r: Result<(), TurbonnxError>| matches!(r, Err(TurbonnxError::Shape(_)));
    assert!(shape(softmax_rows_guarded_f32(&mut [1.0; 6], 4)));
    assert!(shape(softmax_rows_guarded_f32(&mut [1.0; 6], 0)));
    assert!(softmax_rows_guarded_f32(&mut [], 0).is_ok());
}

/// `exp_cr_in_place` gives `exp_cr_f32`'s bits on every value, at both bodies: 10⁶ seeded values
/// over the whole range (and a Softmax's [−20, 0]), at every slice length 0..=9 and offset 0..4
/// (so every tail), and the specials: −inf gives +0, NaN a NaN, x < −103.97 +0 or the subnormal
/// the correctly rounded result is, ±0 give 1, and past the overflow edge +inf.
#[test]
fn exp_cr_lanes_equal_scalar() {
    let mut rand = unit_rng(0x9e37_79b9_7f4a_7c15);
    let mut x: Vec<f32> = (0..1_000_000)
        .map(|i| match i % 4 {
            0 => rand() * 200.0 - 110.0,
            1 => -20.0 * rand(),
            2 => (rand() - 0.5) * 1e-3,
            _ => -103.97 - rand() * 0.04,
        })
        .collect();
    let specials = [
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        -f32::NAN,
        -0.0,
        0.0,
        -103.97,
        -103.972_08,
        -103.972_09,
        -104.0,
        -150.0,
        -87.336_55,
        88.722_83,
        88.722_84,
        f32::MIN_POSITIVE,
        -f32::from_bits(1),
        f32::MAX,
        f32::MIN,
    ];
    x.extend(specials);
    let scalar: Vec<f32> = x.iter().map(|&v| exp_cr_f32(v)).collect();
    for (&v, &e) in x.iter().zip(&scalar).rev().take(specials.len()) {
        if v.is_nan() {
            assert!(e.is_nan(), "exp({v}) = {e}");
        } else if v == 0.0 {
            assert_eq!(e.to_bits(), 1.0f32.to_bits(), "exp({v})");
        } else if v <= -104.0 {
            assert_eq!(e.to_bits(), 0, "exp({v})");
        } else if v < -103.97 {
            assert!(e.to_bits() <= 1, "exp({v}) = {e:e}");
        } else if v > 88.722_84 {
            assert_eq!(e, f32::INFINITY, "exp({v})");
        } else {
            assert_eq!(e.to_bits(), ((v as f64).exp() as f32).to_bits(), "exp({v})");
        }
    }
    let want = bits(&scalar);
    at_levels(&both_bodies(), |level| {
        let mut got = x.clone();
        exp_cr_in_place(&mut got);
        assert_eq!(bits(&got), want, "{level:?} whole slice");
        for off in 0..4 {
            for len in 0..=9 {
                let mut got = x[off..off + len].to_vec();
                exp_cr_in_place(&mut got);
                assert_eq!(
                    bits(&got),
                    want[off..off + len],
                    "{level:?} offset {off} len {len}"
                );
            }
        }
        for (i, s) in specials.iter().enumerate() {
            let mut got = [*s];
            exp_cr_in_place(&mut got);
            assert_eq!(
                got[0].to_bits(),
                want[x.len() - specials.len() + i],
                "{level:?} {s}"
            );
        }
    });
}

/// Each row of a 2 to 16-row product has the bits a single-row product of that row gives: the
/// multi-row kernel sums every output in the single-row order, so a verify step agrees exactly
/// with plain decoding. At 1 and 8 threads and at `neon` and `scalar`, for `k` odd, a whole
/// number of eights and below eight, and `n` odd and past the single-row kernel's switch (256).
/// aarch64 only: on x86_64 every row count goes to gemm, whose multi-row order is not its
/// single-row one.
#[cfg(target_arch = "aarch64")]
#[test]
fn multi_row_products_keep_each_rows_single_row_bits() {
    let mut rand = unit_rng(0x5851_f42d_4c95_7f2d);
    let pools = [1, 8].map(|t| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap()
    });
    for (k, n) in [(1027, 513), (64, 300), (5, 257)] {
        let a: Vec<f32> = (0..16 * k).map(|_| rand() * 2.0 - 1.0).collect();
        let b_t: Vec<f32> = (0..n * k).map(|_| rand() * 2.0 - 1.0).collect();
        at_levels(&both_bodies(), |level| {
            let want: Vec<Vec<u32>> = a
                .chunks(k)
                .map(|row| {
                    let mut o = vec![f32::NAN; n];
                    matmul_f32(row, &b_t, 1, k, n, &mut o).unwrap();
                    bits(&o)
                })
                .collect();
            for m in [2, 3, 8, 16] {
                for pool in &pools {
                    let mut out = vec![f32::NAN; m * n];
                    pool.install(|| matmul_f32(&a[..m * k], &b_t, m, k, n, &mut out))
                        .unwrap();
                    for (r, row) in out.chunks(n).enumerate() {
                        let first_diff = bits(row).iter().zip(&want[r]).position(|(x, y)| x != y);
                        assert_eq!(
                            first_diff,
                            None,
                            "m {m}, k {k}, n {n}, row {r}, {level:?}, {} threads: first column \
                             whose bits differ",
                            pool.current_num_threads()
                        );
                    }
                }
            }
        });
    }
}

/// `dot_gemm_order`'s documented sum, written out: eight running sums over the whole eights
/// (multiply, round, add), folded `((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7))`, then the rest in
/// order.
#[cfg(target_arch = "aarch64")]
fn gemm_order_dot(a: &[f32], b: &[f32]) -> f32 {
    let whole = a.len() / 8 * 8;
    let mut s = [0f32; 8];
    for i in 0..whole {
        s[i % 8] += a[i] * b[i];
    }
    let mut acc = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for i in whole..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Which products the multi-row kernel takes, seen through its bits: there every output is
/// `gemm_order_dot`; gemm's multi-row path sums in another order (fused, in blocks of k), so
/// some output differs. 2 and 16 rows with 257 outputs, and `k` of 3, take the kernel; 17 rows
/// or 256 outputs do not. A `k` of 2 also goes to gemm, but two products leave gemm's sum the
/// same bits as this order, so that edge is not visible here (`matmul_matches_naive` checks
/// its values).
#[cfg(target_arch = "aarch64")]
#[test]
fn multi_row_kernel_takes_2_to_16_rows_past_256_outputs() {
    let mut rand = unit_rng(0x9e37_79b9_7f4a_7c15);
    for (m, k, n, on_kernel) in [
        (2, 1027, 257, true),
        (16, 1027, 257, true),
        (2, 3, 300, true),
        (17, 1027, 257, false),
        (2, 1027, 256, false),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| rand() * 2.0 - 1.0).collect();
        let b_t: Vec<f32> = (0..n * k).map(|_| rand() * 2.0 - 1.0).collect();
        let mut out = vec![f32::NAN; m * n];
        matmul_f32(&a, &b_t, m, k, n, &mut out).unwrap();
        let in_order = out.iter().enumerate().all(|(i, o)| {
            let (r, j) = (i / n, i % n);
            o.to_bits() == gemm_order_dot(&a[r * k..][..k], &b_t[j * k..][..k]).to_bits()
        });
        assert_eq!(
            in_order, on_kernel,
            "m {m}, k {k}, n {n}: on the multi-row kernel"
        );
    }
}

/// `gather_stride2_f32` moves `src[2 i]` into `dst[i]`, bit for bit (NaN payloads, signed zeros),
/// writing every element, at every level this CPU has: lengths 0 to 33 and 4097, with `src` at its
/// shortest (`2 n - 1`) and one longer, so the vector body's last chunk and the tail both run.
#[test]
fn gather_stride2_matches_scalar() {
    at_levels(&isa::levels_available(), |level| {
        for n in (0..=33usize).chain([4097]) {
            for extra in [0, 1] {
                let len = (2 * n).saturating_sub(1) + extra;
                let src: Vec<f32> = (0..len)
                    .map(|i| match i % 7 {
                        0 => f32::from_bits(0x7fc0_1234 + i as u32),
                        3 => -0.0,
                        _ => (i * 2_654_435_761 % 1000) as f32 * 0.004 - 2.0,
                    })
                    .collect();
                let mut dst = vec![MaybeUninit::new(f32::from_bits(0xdead_beef)); n];
                gather_stride2_f32(&src, &mut dst);
                for (i, d) in dst.iter().enumerate() {
                    // SAFETY: initialised with the sentinel above.
                    let got = unsafe { d.assume_init() };
                    assert_eq!(
                        got.to_bits(),
                        src[2 * i].to_bits(),
                        "{level:?}: n {n}, src {len}, index {i}"
                    );
                }
            }
        }
    });
}
