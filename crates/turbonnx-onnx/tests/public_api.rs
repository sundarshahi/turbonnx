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

/// The paths a use tree names, braces expanded: `a::{b, c::{d as e}}` gives `a::b` and
/// `a::c::d as e`.
fn use_paths(prefix: &str, tree: &str, out: &mut Vec<String>) {
    let tree = tree.trim();
    let (Some(open), Some(close)) = (tree.find('{'), tree.rfind('}')) else {
        if !tree.is_empty() {
            out.push(format!("{prefix}{tree}"));
        }
        return;
    };
    let head = format!("{prefix}{}", &tree[..open]);
    let (mut depth, mut start) = (0, open + 1);
    for (k, c) in tree.char_indices().take(close).skip(open + 1) {
        match c {
            '{' => depth += 1,
            '}' => depth -= 1,
            ',' if depth == 0 => {
                use_paths(&head, &tree[start..k], out);
                start = k + 1;
            }
            _ => {}
        }
    }
    use_paths(&head, &tree[start..close], out);
}

/// Whether `path` (from `use_paths`) reaches into `onnx` or `ops` for anything but an item in
/// `REEXPORTED`: the module itself (maybe renamed), a glob, a submodule or another item.
fn leaks(path: &str) -> bool {
    let path = path.trim_start_matches("::");
    let path = (path.strip_prefix("crate::"))
        .or_else(|| path.strip_prefix("self::"))
        .unwrap_or(path);
    let mut segments = path.split("::");
    let module = segments.next().unwrap_or_default();
    let module = module.split_whitespace().next().unwrap_or_default();
    if module != "onnx" && module != "ops" {
        return false;
    }
    let rest: Vec<&str> = segments.collect();
    !matches!(rest.as_slice(), [item] if REEXPORTED.contains(item))
}

/// The top-level `pub use` statements of `lib_rs` (one per entry, however many lines it
/// spans) that re-export `onnx` or `ops` themselves, a glob of them, or any item of theirs
/// not in `REEXPORTED`, at any depth of braces.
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
            let mut paths = Vec::new();
            use_paths("", s.split(';').next().unwrap_or_default(), &mut paths);
            paths.iter().any(|p| leaks(p))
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
        "pub use crate::{ops::run_op, tensor::Tensor};",
        "pub use crate::{\n    tensor::Tensor,\n    onnx::{ModelProto, TensorProto},\n};",
        "pub use self::{ops, tensor};",
        "pub use {tensor::DType, ops::{check_tensor_bytes, budget::Budget}};",
        "pub use crate::{onnx as protos};",
    ];
    for src in leaks {
        assert_eq!(leaking_reexports(src).len(), 1, "{src}");
    }
    let fine = "pub use ops::{MAX_SESSION_BYTES_ENV, MAX_TENSOR_BYTES_ENV, check_tensor_bytes};\n\
                pub use crate::ops::check_tensor_bytes;\npub use tensor::{DType, Tensor};\n\
                pub use opset::Thing;\n    pub use crate::onnx::*;\n\
                pub use crate::{ops::{MAX_TENSOR_BYTES_ENV, check_tensor_bytes}, tensor::Tensor};\n";
    assert_eq!(leaking_reexports(fine), Vec::<String>::new());
}
