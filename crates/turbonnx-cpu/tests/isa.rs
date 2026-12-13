//! `turbonnx_cpu::isa`: level names, the cap, and the source rule that only `isa.rs` detects
//! features and every `#[target_feature]` names a feature of the level chain (G-R1, G-R2).

use std::path::{Path, PathBuf};

use turbonnx_cpu::isa::{self, Caps, Level};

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

#[test]
fn level_parse_round_trips_and_rejects_unknown() {
    for level in ALL {
        assert_eq!(Level::parse(level.name()), Some(level), "{level:?}");
        assert!(["aarch64", "x86_64"].contains(&level.arch()), "{level:?}");
    }
    assert_eq!(Level::parse(" DOTPROD "), Some(Level::Dotprod));
    for bad in ["neon-dotprod", "avx3", "", "  ", "n1"] {
        assert_eq!(Level::parse(bad), None, "{bad:?}");
    }
}

/// `Caps` is `#[non_exhaustive]`, so a test outside the crate sets its fields one by one.
fn caps(neon: bool, dotprod: bool, i8mm: bool) -> Caps {
    let mut c = Caps::default();
    (c.neon, c.dotprod, c.i8mm) = (neon, dotprod, i8mm);
    c
}

#[test]
fn cap_masks_features_above_level() {
    let all = caps(true, true, true);
    assert_eq!(all.level(), Level::I8mm);
    assert_eq!(all.capped(Level::I8mm), all);
    let d = all.capped(Level::Dotprod);
    assert!(d.neon && d.dotprod && !d.i8mm, "{d:?}");
    assert_eq!(d.level(), Level::Dotprod);
    let n = all.capped(Level::Neon);
    assert!(n.neon && !n.dotprod && !n.i8mm, "{n:?}");
    assert_eq!(n.level(), Level::Neon);
    assert_eq!(all.capped(Level::Scalar), Caps::default());
    assert_eq!(Caps::default().level(), Level::Scalar);
    // A level of the other arch masks every aarch64 feature: scalar (X-R13).
    assert_eq!(all.capped(Level::Avx2), Caps::default());
    // The cap never adds a feature.
    let none = Caps::default();
    assert_eq!(none.capped(Level::I8mm), none);
}

#[test]
fn cap_never_exceeds_detected() {
    isa::override_level(Some(Level::I8mm));
    let (got, detected) = (isa::caps(), isa::detected());
    isa::override_level(None);
    assert_eq!(got, detected);
    // On a host below the forced level (Graviton2: no i8mm), the cap is the detected level.
    let n1 = caps(true, true, false);
    assert_eq!(isa::effective(n1, Some(Level::I8mm)), n1);
    assert_eq!(
        isa::effective(n1, Some(Level::I8mm)).level(),
        Level::Dotprod
    );
    assert_eq!(isa::effective(n1, Some(Level::Neon)).level(), Level::Neon);
    assert_eq!(isa::effective(n1, None), n1);
    let neon_only = caps(true, false, false);
    assert_eq!(
        isa::effective(neon_only, Some(Level::I8mm)).level(),
        Level::Neon
    );
    // The levels on offer stop at the detected one, in order.
    let levels = isa::levels_available();
    assert_eq!(levels.first(), Some(&Level::Scalar));
    assert_eq!(levels.last(), Some(&detected.level()));
    assert!(levels.windows(2).all(|w| w[0] < w[1]), "{levels:?}");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn detected_agrees_with_std_macro() {
    let d = isa::detected();
    assert_eq!(d.neon, std::arch::is_aarch64_feature_detected!("neon"));
    assert_eq!(
        d.dotprod,
        std::arch::is_aarch64_feature_detected!("dotprod")
    );
    assert_eq!(d.i8mm, std::arch::is_aarch64_feature_detected!("i8mm"));
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir:?}: {e}")) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn only_isa_detects_and_every_arm_is_in_the_chain() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let isa_rs = crates.join("turbonnx-cpu/src/isa.rs");
    let mut files = Vec::new();
    // turbonnx-llm's TLS check (`fetch/hub.rs`) is not a kernel and lies outside these.
    for dir in ["turbonnx-cpu/src", "turbonnx-onnx/src"] {
        rust_files(&crates.join(dir), &mut files);
    }
    let (mut features, mut detectors, mut bad) = (Vec::new(), 0, Vec::new());
    for file in &files {
        let src = std::fs::read_to_string(file).expect("read source");
        for macro_name in ["is_aarch64_feature_detected!", "is_x86_feature_detected!"] {
            let n = src.matches(macro_name).count();
            if file.ends_with("turbonnx-cpu/src/isa.rs") {
                detectors += n;
            } else if n > 0 {
                bad.push(format!("{file:?} calls {macro_name}"));
            }
        }
        for (at, _) in src.match_indices("target_feature(enable") {
            let rest = &src[at..];
            let value = rest
                .split('"')
                .nth(1)
                .unwrap_or_else(|| panic!("{file:?}: unquoted target_feature"));
            for f in value.split(',') {
                let f = f.trim();
                if !["neon", "dotprod", "i8mm"].contains(&f) {
                    bad.push(format!(
                        "{file:?}: target_feature {f:?} is not in the chain"
                    ));
                }
                features.push(f.to_owned());
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // The scan sees what is there: the SDOT and SMMLA kernels, and isa.rs's own detection.
    assert!(isa_rs.is_file(), "{isa_rs:?}");
    assert!(detectors >= 3, "isa.rs detects {detectors} features");
    for f in ["dotprod", "i8mm"] {
        assert!(
            features.iter().any(|x| x == f),
            "no {f} kernel seen in {features:?}"
        );
    }
}

/// A block or statement compiled for aarch64 alone (`#[cfg(target_arch = "aarch64")]` before
/// `{ .. }`, `unsafe { .. }` or a statement, in any spacing, past any further attributes) runs
/// whatever `TURBONNX_ISA` says, so it must not reach NEON: a NEON arm is an `if neon` /
/// `caps()` branch (such a statement is its own gate) or an `Isa` match arm (G-R2). Items (a
/// `fn`, `mod`, `use`, ..) are gated where they are called. `isa.rs`, the detector, is exempt.
#[test]
fn no_aarch64_only_block_runs_neon() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for dir in ["turbonnx-cpu/src", "turbonnx-onnx/src"] {
        rust_files(&crates.join(dir), &mut files);
    }
    let (mut blocks, mut bad) = (0, Vec::new());
    for file in files
        .iter()
        .filter(|f| !f.ends_with("turbonnx-cpu/src/isa.rs"))
    {
        let src = std::fs::read_to_string(file).expect("read source");
        let (n, lines) = aarch64_only_ungated(&src);
        blocks += n;
        bad.extend(
            lines
                .iter()
                .map(|l| format!("{file:?}:{l}: an aarch64-only block reaches NEON ungated")),
        );
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // The scan sees what is there: conv2d's scalar `mul_add` block.
    assert!(blocks >= 1, "no aarch64-only block seen");
}

/// The scan sees a statement behind a second attribute, and still passes an item behind one.
#[test]
fn aarch64_scan_looks_past_further_attributes() {
    let src = "fn f() {\n    #[cfg(target_arch = \"aarch64\")]\n    #[allow(unused_unsafe)]\n    \
               unsafe { vld1q_f32(p) };\n}\n#[cfg(target_arch = \"aarch64\")]\n\
               #[inline]\nunsafe fn g() { vld1q_f32(p); }\n";
    assert_eq!(aarch64_only_ungated(src), (1, vec![2]));
}

/// A comparison in the gate (`>=`, `<=`, `==`, `!=`) is part of the condition, not a binding.
#[test]
fn aarch64_scan_reads_comparisons_in_a_gate() {
    let src = "fn f() {\n    #[cfg(target_arch = \"aarch64\")]\n    if n >= 4 && k != 0 && \
               caps().neon {\n        unsafe { vld1q_f32(p) };\n    }\n}\n";
    assert_eq!(aarch64_only_ungated(src), (1, vec![]));
}

/// A gate compared to `false` with `==`, or to `true` with `!=`, is negated too.
#[test]
fn aarch64_scan_rejects_a_gate_compared_to_false() {
    let got = scan_gates(&[
        "caps().neon == false",
        "caps().neon != true",
        "false == caps().neon",
        "true != caps().neon",
    ]);
    assert_eq!(got, vec![(1, vec![2]); 4]);
}

/// A macro's `!` (`cfg!`, `matches!`) negates nothing: such a gate still gates.
#[test]
fn aarch64_scan_accepts_a_macro_in_a_gate() {
    let got = scan_gates(&[
        "cfg!(target_feature = \"neon\") && caps().neon",
        "matches!(k, 1 | 2) && caps().neon",
    ]);
    assert_eq!(got, vec![(1, vec![]); 2]);
}

/// `true` and `false` count only as whole words: a name that contains one is no negation.
#[test]
fn aarch64_scan_accepts_names_containing_true_or_false() {
    let got = scan_gates(&[
        "n == false_positive_count && caps().neon",
        "is_true != x && caps().neon",
        "x != true_count && caps().neon",
    ]);
    assert_eq!(got, vec![(1, vec![]); 3]);
}

/// `aarch64_only_ungated` of an aarch64-only `if <gate> { unsafe { .. } }`, per gate.
fn scan_gates(gates: &[&str]) -> Vec<(usize, Vec<usize>)> {
    gates
        .iter()
        .map(|gate| {
            aarch64_only_ungated(&format!(
                "fn f() {{\n    #[cfg(target_arch = \"aarch64\")]\n    if {gate} {{\n        \
                 unsafe {{ vld1q_f32(p) }};\n    }}\n}}\n"
            ))
        })
        .collect()
}

/// A negated gate runs its body where NEON is off, so it gates nothing.
#[test]
fn aarch64_scan_rejects_a_negated_gate() {
    let src = "fn f() {\n    #[cfg(target_arch = \"aarch64\")]\n    if !caps().neon {\n        \
               unsafe { vld1q_f32(p) };\n    }\n}\n";
    assert_eq!(aarch64_only_ungated(src), (1, vec![2]));
}

/// In `src`: how many aarch64-only blocks or statements there are, and the lines of those that
/// reach NEON ungated.
fn aarch64_only_ungated(src: &str) -> (usize, Vec<usize>) {
    let squash = |s: &str| -> String { s.chars().filter(|c| !c.is_whitespace()).collect() };
    let items = [
        "fn ",
        "pub",
        "mod ",
        "use ",
        "impl",
        "const ",
        "static ",
        "struct ",
        "enum ",
        "type ",
        "trait ",
        "unsafe fn",
        "unsafe impl",
        "extern ",
        "macro_rules!",
    ];
    let (mut blocks, mut bad) = (0, Vec::new());
    for (at, _) in src.match_indices("#[cfg(") {
        let Some(close) = src[at..].find(")]") else {
            continue;
        };
        if squash(&src[at..at + close + 2]) != "#[cfg(target_arch=\"aarch64\")]" {
            continue;
        }
        let mut rest = src[at + close + 2..].trim_start();
        // Past every further attribute: what follows them decides item or statement.
        while rest.starts_with("#[") {
            let mut depth = 0i32;
            let close = rest[1..]
                .char_indices()
                .find_map(|(i, c)| {
                    depth += match c {
                        '[' => 1,
                        ']' => -1,
                        _ => 0,
                    };
                    (depth == 0).then_some(i)
                })
                .unwrap_or(rest.len() - 2);
            rest = rest[close + 2..].trim_start();
        }
        if items.iter().any(|k| rest.starts_with(k)) {
            continue;
        }
        // A block runs to its closing brace, a statement to its `;`; either ends early
        // where its enclosing block does.
        let block = rest.starts_with('{') || rest.starts_with("unsafe");
        let mut depth = 0i32;
        let end = rest
            .char_indices()
            .find_map(|(i, c)| {
                depth += match c {
                    '{' | '(' | '[' => 1,
                    '}' | ')' | ']' => -1,
                    _ => 0,
                };
                let done = depth < 0 || (depth == 0 && c == if block { '}' } else { ';' });
                done.then_some(i)
            })
            .unwrap_or(rest.len());
        blocks += 1;
        let body = &rest[..end];
        // `if neon { .. }` (or `let v = if neon ..`) or an `Isa::..` match arm: the
        // statement is the gate itself. Only a leading `let .. =` binding is cut off, so a
        // comparison stays in the condition; a `!` (not `!=` or a macro's), or a comparison
        // with `false` by `==` or with `true` by `!=`, negates the gate.
        let head = &body[..body.find('{').unwrap_or(body.len())];
        let cond = match head.strip_prefix("let ") {
            Some(binding) => binding.split_once(" = ").map_or(binding, |(_, c)| c),
            None => head,
        }
        .trim_start();
        // `true`/`false` only as a whole word: no name character on its open side. The `if`
        // is cut off first, or squashing would glue it to a leading `false`.
        let squashed = squash(cond.strip_prefix("if ").unwrap_or(cond));
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let negated = ["==false", "!=true"].iter().any(|t| {
            squashed
                .match_indices(t)
                .any(|(i, _)| !word(squashed[i + t.len()..].chars().next()))
        }) || ["false==", "true!="].iter().any(|t| {
            squashed
                .match_indices(t)
                .any(|(i, _)| !word(squashed[..i].chars().next_back()))
        }) || cond.char_indices().any(|(i, c)| {
            let after_name = cond[..i]
                .chars()
                .next_back()
                .is_some_and(|p| p.is_alphanumeric() || p == '_');
            c == '!' && !cond[i + 1..].starts_with('=') && !after_name
        });
        let gated = (cond.starts_with("if ")
            && !negated
            && (cond.contains("neon") || cond.contains("caps")))
            || head.starts_with("Isa::");
        if !gated
            && ["arch::aarch64", "neon", "unsafe"]
                .iter()
                .any(|t| body.contains(t))
        {
            bad.push(src[..at].matches('\n').count() + 1);
        }
    }
    (blocks, bad)
}
