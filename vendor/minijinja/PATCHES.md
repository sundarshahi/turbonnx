# Patches to MiniJinja 3.1.0

This directory is MiniJinja 3.1.0 as published on crates.io (Apache-2.0, see `LICENSE`),
used through `[patch.crates-io]` so `minijinja-contrib` builds against it too. Commit
`a9e3e43` holds the unchanged copy; `git diff a9e3e43 -- vendor/minijinja` shows every
change below. Each changed line carries a `turbonnx patch` comment.

Chat templates come from untrusted model files. Each patch either stops a template from
crashing the process or makes MiniJinja fail where Python's Jinja2 fails, so a template
renders byte-for-byte as Hugging Face does or returns an error.

## `src/patch.rs` (new file)

- `MAX_NESTING` (256), `check_nesting` and `check_nesting_into`: measure how deeply a value
  nests (maps, lists and sized iterables, memoised by object address so shared values are
  walked once). A namespace that would hold itself, or a value nested deeper than 256
  levels, is an error starting `unsupported:`. Without this, printing, comparing,
  serialising or dropping such a value overflows the stack and aborts the process.
- `check_generator_items`: `check_nesting` for the items of a generator turbonnx builds,
  which also refuses items that hold another lazy iterable. The walk cannot look inside a
  lazy iterable without using it up, so generators nested in generators could hide values
  nested without limit.
- `check_orderable`: Python orders numbers and bools with each other, strings with
  strings, and lists or tuples by their first unequal items. Every other pair raises
  `TypeError`; this returns an error for them. turbonnx also uses it for the `lt`, `le`, `gt`
  and `ge` tests it registers.

## `src/lib.rs`

- `pub mod patch;` exposes the module above, so callers can check values they build
  outside the engine (filters that return new lists) against the same limit.

## `src/value/object.rs`

- `DynObject::addr`: the object's address, used by `patch.rs` to recognise an object it
  has already walked. The pointer field is private to this file.

## `src/value/mod.rs`

- `Value::try_iter`: `none` is no longer iterable. Python raises on `for x in none`;
  MiniJinja treated it as empty. Undefined stays empty, as in Jinja2. Tests such as
  `tools is none`, `tools == none` and `if tools` don't iterate and are unchanged.

## `src/value/namespace_object.rs`

- `Namespace::is_true`: always true. MiniJinja treated an empty namespace as false; a Python
  namespace object is always true.

## `src/vm/mod.rs`

- `charge_value!`: every value the VM builds (lists, maps, slices, `+`, `*`, `~`, filter,
  function and method results) is checked with `check_nesting`. Loops can otherwise build
  a value thousands of levels deep in one template.
- `ord_binop!`, used by `Gt`, `Gte`, `Lt` and `Lte`: checks `check_orderable` before
  comparing. Equality is unchanged.
- `SetAttr`: checks `check_nesting_into` before storing into a namespace, so
  `{% set ns.v = ns %}` and `{% set ns.v = [ns] %}` are errors instead of cycles.

## `src/compiler/ast.rs`

- `eval_binop`, `eval_compare`: the constant folder no longer folds an ordering that
  `check_orderable` refuses. The comparison runs at render time, where `ord_binop!`
  raises.

## `src/compiler/parser.rs`

- `nest`, and its use in the `binop!` macro, `parse_ifexpr`, `parse_postfix`,
  `parse_filter_expr` and `parse_filter_chain`: these loops wrap each new node around the
  last one, so `a + a + ...`, `x|f|f|...`, `x.a.a...` or `x if c else ...` built trees
  thousands of levels deep without touching the parser's `MAX_RECURSION` (150) guard.
  Compiling or dropping such a tree overflowed the stack. Each wrap now counts toward
  `MAX_RECURSION` until its loop ends.
- `unaryop!` and `parse_unary_only`: `not not ...` and `- - ...` recurse; they now go
  through `with_recursion_guard!` like the rest of the parser.
