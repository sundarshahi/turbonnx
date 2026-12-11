//! The generated protobuf types and the kernels stay out of the public API: `lib.rs` declares
//! `onnx` and `ops` crate-private, and only the doc-hidden `__private` re-exports them.

use std::path::Path;

/// The top-level modules `lib_rs` declares `pub` (a `pub(crate)` one is not).
fn pub_modules(lib_rs: &str) -> Vec<String> {
    lib_rs
        .lines()
        .filter(|line| !line.starts_with(char::is_whitespace))
        .filter_map(|line| {
            // Attributes on the same line come first: `#[doc(hidden)] pub mod x;`.
            let mut rest = line;
            while let Some(after) = rest.strip_prefix("#[") {
                rest = after.split_once(']')?.1.trim_start();
            }
            let name = rest.strip_prefix("pub mod ")?;
            let end = name
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(name.len());
            Some(name[..end].to_string())
        })
        .collect()
}

#[test]
fn protos_and_kernels_are_not_public_modules() {
    let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs");
    let src = std::fs::read_to_string(&lib).expect("read lib.rs");
    let public = pub_modules(&src);
    for private in ["onnx", "ops"] {
        assert!(
            !public.iter().any(|m| m == private),
            "lib.rs makes `{private}` public again ({public:?}): its items would become public \
             API; reach them through `__private` instead"
        );
    }
    assert!(public.iter().any(|m| m == "__private"), "{public:?}");
}

#[test]
fn the_scan_sees_each_way_of_writing_a_public_module() {
    let src = "pub mod ops;\n#[doc(hidden)] pub mod onnx;\npub(crate) mod tensor;\n\
               pub mod __private {\n    pub mod inner {}\n}\n";
    assert_eq!(pub_modules(src), ["ops", "onnx", "__private"]);
}
