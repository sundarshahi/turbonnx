//! The generated protobuf types and the kernels stay out of the public API: `lib.rs` declares
//! `onnx` and `ops` crate-private, re-exports from them only `REEXPORTED`, and only the
//! doc-hidden `__private` re-exports them whole.

use std::path::Path;

/// The items of `ops` the crate root may re-export.
const REEXPORTED: [&str; 3] = [
    "MAX_SESSION_BYTES_ENV",
    "MAX_TENSOR_BYTES_ENV",
    "check_tensor_bytes",
];

fn lib_rs() -> String {
    let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs");
    std::fs::read_to_string(&lib).expect("read lib.rs")
}

/// A top-level line with its leading attributes (`#[doc(hidden)] pub mod x;`) skipped; `None`
/// for an indented line.
fn top_level(line: &str) -> Option<&str> {
    if line.starts_with(char::is_whitespace) {
        return None;
    }
    let mut rest = line;
    while let Some(after) = rest.strip_prefix("#[") {
        rest = after.split_once(']')?.1.trim_start();
    }
    Some(rest)
}

/// The top-level modules `lib_rs` declares `pub` (a `pub(crate)` one is not).
fn pub_modules(lib_rs: &str) -> Vec<String> {
    lib_rs
        .lines()
        .filter_map(top_level)
        .filter_map(|line| {
            let name = line.strip_prefix("pub mod ")?;
            let end = name
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(name.len());
            Some(name[..end].to_string())
        })
        .collect()
}

/// The top-level `pub use` statements of `lib_rs` (one per entry, however many lines it
/// spans) that re-export `onnx` or `ops` themselves, a glob of them, or any item of theirs
/// not in `REEXPORTED`.
fn leaking_reexports(lib_rs: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut open: Option<String> = None;
    for line in lib_rs.lines() {
        match open.as_mut() {
            Some(s) => s.push_str(line.trim()),
            None => {
                open = top_level(line)
                    .and_then(|l| l.strip_prefix("pub use "))
                    .map(str::to_string)
            }
        }
        if open.as_ref().is_some_and(|s| s.contains(';')) {
            statements.extend(open.take());
        }
    }
    statements
        .into_iter()
        .filter(|s| {
            let path = s.split(';').next().unwrap_or_default().trim();
            let path = path.trim_start_matches("::");
            let path = path
                .strip_prefix("crate::")
                .or_else(|| path.strip_prefix("self::"))
                .unwrap_or(path);
            let Some(rest) = ["onnx", "ops"].iter().find_map(|m| path.strip_prefix(m)) else {
                return false;
            };
            if rest.is_empty() || rest.starts_with(' ') {
                return true; // the module itself, maybe renamed
            }
            let Some(items) = rest.strip_prefix("::") else {
                return false; // another module, such as `opset`
            };
            let items = items.trim_start_matches('{').trim_end_matches('}');
            items
                .split(',')
                .map(str::trim)
                .any(|item| !item.is_empty() && !REEXPORTED.contains(&item))
        })
        .collect()
}

#[test]
fn protos_and_kernels_are_not_public_modules() {
    let src = lib_rs();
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
fn the_root_reexports_no_proto_or_kernel() {
    let leaks = leaking_reexports(&lib_rs());
    assert!(
        leaks.is_empty(),
        "lib.rs re-exports private items at the root: {leaks:?}; reach them through \
         `__private`, or add a deliberate public one to REEXPORTED"
    );
}

#[test]
fn the_scan_sees_each_way_of_writing_a_public_module() {
    let src = "pub mod ops;\n#[doc(hidden)] pub mod onnx;\npub(crate) mod tensor;\n\
               pub mod __private {\n    pub mod inner {}\n}\n";
    assert_eq!(pub_modules(src), ["ops", "onnx", "__private"]);
}

#[test]
fn the_scan_sees_each_way_of_reexporting_a_private_item() {
    let leaks = [
        "pub use onnx::ModelProto;",
        "pub use crate::ops::*;",
        "pub use self::onnx;",
        "pub use crate::ops as kernels;",
        "#[doc(hidden)] pub use ops::{check_tensor_bytes, run_op};",
        "pub use ops::budget::Budget;",
        "pub use ops::{\n    MAX_TENSOR_BYTES_ENV,\n    check_node,\n};",
    ];
    for src in leaks {
        assert_eq!(leaking_reexports(src).len(), 1, "{src}");
    }
    let fine = "pub use ops::{MAX_SESSION_BYTES_ENV, MAX_TENSOR_BYTES_ENV, check_tensor_bytes};\n\
                pub use crate::ops::check_tensor_bytes;\npub use tensor::{DType, Tensor};\n\
                pub use opset::Thing;\n    pub use crate::onnx::*;\n";
    assert_eq!(leaking_reexports(fine), Vec::<String>::new());
}
