# Patches to MiniJinja 3.1.0

This directory is MiniJinja 3.1.0 as published on crates.io (Apache-2.0, see `LICENSE`),
used through the workspace's `[patch.crates-io]` so `minijinja-contrib` builds against it
too. Commit `a9e3e43` holds the unchanged copy; `git diff a9e3e43 -- vendor/minijinja`
shows every change below. Each changed spot carries a `turbonnx patch` comment.

`turbonnx-llm` calls `minijinja::patch`, which upstream MiniJinja does not have, so it only
compiles inside this workspace. A crate that depends on `turbonnx-llm` from outside the
workspace must add the same `[patch.crates-io]` entry; packaging for release is a later
milestone.

Chat templates come from untrusted model files. Each patch either stops a template from
crashing the process or makes MiniJinja behave like Python's Jinja2, so a template renders
byte-for-byte as Hugging Face does or returns an error. No patch panics or unwinds, so hosts
built with `panic = "abort"` are covered too.

## `src/patch.rs` (new file)

- `nested`, `MAX_VALUE_DEPTH` (10,000) and `take_too_deep`: a thread-local depth counter for the
  operations that recurse into nested values. Past the limit an operation returns a neutral
  result (empty output, not equal, `Ordering::Equal`, no hash input, a serialisation error)
  and sets a thread-local flag. `take_too_deep` reads and clears the flag; turbonnx discards
  the output and reports `unsupported` when it is set. Python 3.13 stops at about 9,995
  levels, so no template that renders under transformers reaches the limit.
- `check_size`, `MAX_SIZE` (2^28 fuel units: 256 MiB of text or 8M list slots) and
  `take_too_large`: fuel alone allows hundreds of gigabytes, and a value that doubles on every
  loop step (`ns.v = ns.v ~ ns.v`) gets there within a second. Sizes past the limit fail with
  `unsupported: chat template value is too large` and set a thread-local flag that
  `take_too_large` reads and clears.
- `check_len`: `check_size` for a list of that many items (32 units a slot).
- `printed` and `PRINT_COST` (16): MiniJinja turns a list or map into a string with `Display`
  (`~`, `format`, `trim`, `lower` and every other filter or test that takes a string). The size
  was checked only once the string existed, and a value that shares its items
  (`ns.v = [ns.v, ns.v]`, 40 times) prints as terabytes. `printed` wraps what the outermost
  object writes, the objects inside it included, in a counting writer. It charges 16 units a
  byte, because walking a value is far slower than copying text, so the limit is 16 MiB. Past
  it the rest is dropped, the flag is set, and objects print as nothing until
  `take_too_large`. `Display` cannot fail here (`to_string` and `format!` panic when it does),
  so the render goes on with a cut-off string and turbonnx reports `unsupported` from the flag.
  The outermost object keeps `{:#}` but not a width or precision. `PRINT_COST` is public:
  turbonnx's own printers (`string`, `tojson`, `join`, output) charge the same rate, so a
  list or map has one printed-size limit however it is printed.
- `release` and `DROP_DEPTH` (64): dropping an object releases its children inside its own
  drop. Past 64 nested releases they go to a thread-local queue that the outermost release
  empties in a loop, so dropping a value of any depth (at the end of a render or mid-render,
  as in `{% set ns.v = [] %}`) uses bounded stack.
- `check_no_cycle`, `CycleMemo` and `LOOK_COST`: storing a value in a namespace fails with
  `unsupported: a namespace that holds itself` when the value holds that namespace, through
  lists, maps, tuples, `a + b` operands, other namespaces and other re-iterable objects of
  known length. The walk uses an explicit stack. A render-local memo (a `State` extension)
  remembers values that hold no namespace (true for the rest of the render) and values that
  cannot reach the namespace being stored into (true until a store into another namespace),
  so `ns.h = ns.h + [m]` and `ns.v = namespace(p=ns.v)` in a loop only walk what is new. The
  memo keeps what it remembers alive, up to about a million items before it starts over. The
  walk returns how much it looked at, and the VM charges that as fuel.
- `check_orderable`: Python orders numbers and bools with each other, strings with strings,
  and lists or tuples by their first unequal items. Every other pair raises `TypeError`; this
  returns an error for them. It loops instead of recursing. turbonnx also uses it for the
  `lt`, `le`, `gt` and `ge` tests it registers.

## `src/lib.rs`

- `pub mod patch;` exposes `check_orderable`, `take_too_deep`, `MAX_VALUE_DEPTH`,
  `check_size`, `take_too_large`, `MAX_SIZE` and `PRINT_COST`.

## `src/value/type_erase.rs`

- `Drop` for the type-erased object (`DynObject`) goes through `patch::release`.

## `src/value/mod.rs`

- `Hash`, `PartialEq`, `Ord`, `Debug`, `Display` and `Serialize` for `Value`: each runs its
  original body (now `*_unbounded`) through `patch::nested`. `PartialOrd` calls `Ord`.
- `Debug` for an object value prints through `Display for DynObject`, so it is capped by
  `patch::printed` too.
- `mapped_enumerator`: the iterator behind every iterable built from a closure
  (`make_object_iterable`, `make_iterable`, the lazy filters). One can read from another to any
  depth, and each level added a stack frame to every step. Making the iterator and each step
  now run through `patch::nested`; past the limit the iterator is empty and the render
  reports `unsupported`.
- `CheckedIter::try_collect_vec`, behind `list` and every filter that collects: checks
  `patch::check_len` as it grows, so an endless iterable stops at the size limit instead of
  using up the fuel first.
- `Value::try_iter`: `none` is no longer iterable. Python raises on `for x in none`;
  MiniJinja treated it as empty. Undefined stays empty, as in Jinja2. Tests such as
  `tools is none`, `tools == none` and `if tools` don't iterate and are unchanged.

## `src/value/merge_object.rs`

- `MergeSeq::operands`: the two sides of a lazy `a + b`, for `check_no_cycle`.
- `MergeSeq::enumerate`: an iterator that owns its operands, not `mapped_enumerator`, so the
  depth counting there is not paid on every step of an `a + b`. A lazy `a + b` is already at
  most `MAX_DEPTH` (32) operands deep, and `ns.h = ns.h + [m]` in a loop steps through them
  once per message.

## `src/value/object.rs`

- `DynObject::addr`: the object's address, used by `check_no_cycle` to recognise an object
  it has already walked. The pointer field is private to this file.
- `Display for DynObject` renders through `patch::printed`.

## `src/value/namespace_object.rs`

- `Namespace::is_true`: always true. MiniJinja treated an empty namespace as false; a Python
  namespace object is always true.

## `src/value/ops.rs`

- `slice`: slicing a sequence or iterable collects its items and returns a list (a tuple for
  tuples) instead of a lazy view of the original. Views nested in views recursed once per
  level whenever they were read, printed or dropped. Slicing `none` gives undefined and
  slicing undefined fails, as in Jinja2.
- `add`: a lazy `a + b` counts its items toward `patch::MAX_SIZE` (32 units a slot) as if it
  were built, so no filter that collects one can exhaust memory.
- `repeat_iterable` (`[x] * n`): builds a list of at most `patch::MAX_SIZE`, as Python does,
  instead of a lazy view of its operand. Views of views (`x * 1 * 1 ...`) recursed once per
  level on every step and overflowed the stack. `binop_alloc_estimate` charges fuel for the
  list as it did for tuples.
- The `chain` and `zip` filters still return lazy views of that kind. They are not patched:
  Jinja2 has neither, so turbonnx removes both from its environment, with the engine's other
  names Jinja2 lacks (`split`, `lines`, `bool`, the `startingwith`, `endingwith`, `int` and
  `safe` tests, `debug`), and a template that uses one fails as it does under transformers.

## `src/utils.rs`

- `Unescaper`: Python's string escapes. `\a`, `\v` and `\UXXXXXXXX` decode, `\/` stays as
  written like other unknown escapes, and a short or invalid `\U` is a syntax error.

## `src/vm/mod.rs`

- `ord_binop!`, used by `Gt`, `Gte`, `Lt` and `Lte`: checks `check_orderable` before
  comparing. Equality is unchanged.
- `SetAttr`: checks `check_no_cycle` before storing into a namespace, so
  `{% set ns.v = ns %}` and `{% set ns.v = [ns] %}` are errors instead of cycles, and charges
  the walk as fuel.
- Output is charged through `FuelTracker::consume_output`, which also caps it, at both places
  it was charged.

## `src/vm/macro_object.rs`

- A macro is not enumerable (it listed `name`, `arguments`, `caller` as keys; a Jinja2 macro
  is not iterable), and reading `arguments`, `catch_kwargs`, `catch_varargs` or
  `explicit_caller` fails: Jinja2 has them as a tuple and three booleans.

## `src/vm/fuel.rs`

- `FuelTracker::ensure`, the check before every allocation of known size, and the new
  `check_size` fail past `MAX_SIZE` and exhaust the fuel.
- `FuelTracker::consume_output` and the `output` field: output bytes, captured output
  included, are counted over the whole render and capped at `MAX_SIZE` as well as charged.

## `src/vm/state.rs`

- `charge_value`: a value whose size cost is past `MAX_SIZE` fails.

## `src/environment.rs`

- `set_recursion_limit`: no longer capped at 500 without the `stacker` feature (which needs a
  C toolchain). turbonnx renders on a thread whose stack it sizes for the limit it sets.

## `src/compiler/codegen.rs` and `src/template.rs`

- `CodeGenerator::soft`, `checked` and `take_checked`, `CompiledTemplate::checked` and
  `Template::check_names`: Jinja2 looks every filter and test up when it compiles a template,
  except those directly inside an `if` statement or expression (a loop body, macro, `with`
  body, `set` or `filter` block inside the `if` ends that). The code generator records the
  names so placed, and `check_names` fails with `UnknownFilter` or `UnknownTest` if the
  environment lacks one. turbonnx calls it when it loads a template, so a template
  transformers cannot compile does not render. `vm::normalize_filter_test_name` is
  `pub(crate)` for it.

## `src/filters.rs`

- `groupby_fueled` is public, so turbonnx can wrap it to take an index as the attribute.

## `src/compiler/ast.rs`

- `eval_binop`, `eval_compare`: the constant folder no longer folds an ordering that
  `check_orderable` refuses. The comparison runs at render time, where `ord_binop!` raises.

## `src/compiler/parser.rs`

- `nest`, `MAX_CHAIN` (1000), and their use in the `binop!` macro, `parse_ifexpr`,
  `parse_postfix`, `parse_filter_expr` and `parse_filter_chain`: these loops wrap each new
  node around the last one, so `a + a + ...`, `x|f|f|...`, `x.a.a...` or `x if c else ...`
  built trees thousands of levels deep without touching the parser's `MAX_RECURSION` (150)
  guard. Compiling or dropping such a tree overflowed the stack. Each wrap now counts toward
  `MAX_CHAIN` until its loop ends. Python renders `1 + 1 + ...` with 400 terms and fails by
  1,000.
- `unaryop!` and `parse_unary_only`: `not not ...` and `- - ...` recurse; they now go
  through `with_recursion_guard!` like the rest of the parser.
- Tags and names transformers does not render are syntax errors: the `do`, `autoescape`,
  `extends`, `include`, `import` and `from` tags (transformers has no `do` tag and no loader,
  and turbonnx prints without autoescaping), `self`, `varargs` and `kwargs` inside a macro or
  call block, and a macro argument named `caller`. Jinja2 defines `self` everywhere and the
  other names inside macros; the engine defines none of them, so they printed as undefined.
