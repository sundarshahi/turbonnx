# turbonnx documentation

Start with the [project README](../README.md) for what turbonnx is, its status and a quick start.

## Using turbonnx

| Page | What it covers |
|---|---|
| [configuration.md](configuration.md) | The `turbonnx` CLI, exit codes, and every environment variable |
| [operators.md](operators.md) | The 63 supported ONNX operators, their limits and node-test coverage |
| [llm.md](llm.md) | LLM support: fetch, generate, chat, tokenizers, chat templates, parity |
| [llm-model-coverage.md](llm-model-coverage.md) | LLM families, which models were verified, and how closely |

## How it works

| Page | What it covers |
|---|---|
| [architecture.md](architecture.md) | Crates, the load and run path, the optimiser, kernels, threading, errors |
| [security.md](security.md) | Threat model: trust boundaries, what is defended, known limits |

## Measurements

| Page | What it covers |
|---|---|
| [benchmarks.md](benchmarks.md) | How speed, memory and correctness are measured against ONNX Runtime, and how to reproduce |
| [bench/g1.md](bench/g1.md) | The 0.4.0 results: three speed columns, per-op gaps, memory, fit table, bit changes, what is UNVERIFIED |
| [bench/g1-generated.md](bench/g1-generated.md) | Every table behind g1.md, verbatim |
| [bench/o2.md](bench/o2.md) | The 0.3.0 results: speed, per-op gaps, memory, bit-change audit, x86 |
| [bench/o2-repeat.md](bench/o2-repeat.md) | The second 0.3.0 pass |
| [bench/g1-baseline.md](bench/g1-baseline.md) | The G1 starting point: N1 features at 2 threads |
| [bench/o2-baseline.md](bench/o2-baseline.md) | The O2 starting point |
| [bench/m1.md](bench/m1.md) | The 0.1.0 results (superseded) |
| [bench/l1.md](bench/l1.md) | LLM decode time at Qwen3-0.6B's shapes |

## Design history: `superpowers/`

[`superpowers/`](superpowers/) holds the documents turbonnx was built from. They are kept as a
record of decisions, not as user documentation, and they describe the state of the project on
the day each was written.

- [`superpowers/specs/`](superpowers/specs/): design specs. Each states a milestone's goals, bars,
  non-goals and the rulings made along the way.
- [`superpowers/plans/`](superpowers/plans/): implementation plans, broken into reviewed tasks.
  [The program plan](superpowers/plans/2026-12-04-turbonnx-program-plan.md) lists every milestone
  from the first CPU runtime to GPU serving and release.

| Milestone | Spec | Plan |
|---|---|---|
| Program | [turbonnx design](superpowers/specs/2026-12-04-turbonnx-design.md) | [program plan](superpowers/plans/2026-12-04-turbonnx-program-plan.md) |
| M1: CPU ONNX runtime | (in the design) | [M1 plan](superpowers/plans/2026-12-04-turbonnx-m1-cpu-onnx.md) |
| L1: LLM core | (in the program plan) | [L1 plan](superpowers/plans/2026-12-04-turbonnx-l1-llm-core.md) |
| O2: ONNX CPU speed | [O2 design](superpowers/specs/2026-12-07-o2-cpu-speed-design.md), [O2 recon](superpowers/specs/2026-12-07-o2-recon.md) | [O2 plan](superpowers/plans/2026-12-07-turbonnx-o2-cpu-speed.md) |
| G1: ARM speed and memory | [G1 design](superpowers/specs/2026-12-08-g1-arm-speed-design.md) | [G1 plan](superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md) |

Where a spec and the code disagree, the code and this documentation win. The
[CHANGELOG](../CHANGELOG.md) records what each release actually shipped.

## Project files

[CONTRIBUTING.md](../CONTRIBUTING.md) · [SECURITY.md](../SECURITY.md) ·
[CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) · [CHANGELOG.md](../CHANGELOG.md) ·
[NOTICE](../NOTICE)
