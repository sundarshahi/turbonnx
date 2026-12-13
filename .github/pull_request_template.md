## What and why

<!-- What this changes and why. Link the issue if there is one. -->

## How it was tested

<!-- Which tests you ran. Name any tier 2 (TURBONNX_FIXTURES) or tier 3 (LLM parity) runs. -->

## Checklist

- [ ] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` pass
- [ ] A test covers the change and fails without it
- [ ] Ops, kernels, session or optimiser changed: the real-model gate was run, or the reason it was not is stated
- [ ] LLM path changed: `tiny_parity` (and `llm_models` where relevant) was run
- [ ] Performance claim: measured as in CONTRIBUTING.md (interleaved, unprofiled, conditions stated, losses shown)
- [ ] Outputs: byte-identical to before, or the change in bits is explained
- [ ] No new C or C++ dependency, and `cargo deny check` passes
- [ ] Ported code has its attribution header and a NOTICE entry
- [ ] Docs and CHANGELOG updated where users would notice the change
