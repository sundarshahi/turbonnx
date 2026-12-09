# Security policy

turbonnx reads model files, tokenizers and chat templates that often come from strangers on the
internet. We treat them as untrusted input, and we take reports about them seriously.

## Supported versions

turbonnx is pre-1.0. Only the latest release and the `main` branch get security fixes.

| Version | Supported |
|---|---|
| 0.3.x (latest) | Yes |
| `main` | Yes |
| < 0.3 | No |

## Reporting a vulnerability

**Please do not open a public issue, pull request or discussion for a security problem.**

Report it privately through GitHub:

1. Go to the repository's [Security tab](https://github.com/sundarshahi/turbonnx/security).
2. Choose **Report a vulnerability**
   ([direct link](https://github.com/sundarshahi/turbonnx/security/advisories/new)).
3. Describe the problem and attach a reproducer: ideally the smallest model, tokenizer or
   template file that triggers it, the exact command or code, the turbonnx commit, and your OS
   and CPU.

Generate your reproducer synthetically if you can. Do not send a model or data you are not
allowed to share.

## What to expect

turbonnx is a small project, so these are aims, not guarantees:

- an acknowledgement within 7 days;
- a first assessment (is it in scope, how severe) within 30 days;
- a fix or a documented mitigation as soon as we can, depending on severity and complexity.

We will keep you updated in the advisory, agree on a disclosure date with you, and credit you in
the advisory and the CHANGELOG unless you ask us not to.

## Scope

In scope: anything that lets a model file, tokenizer, chat template, input tensor or a hub
server response make turbonnx do one of these:

- **Crash the process**: a panic, abort, segfault or stack overflow on hostile input.
- **Exhaust memory or disk without bound**, for example through hostile tensor shapes, element
  counts, external-data sizes, a chat template that grows a value, or a fetch that ignores the
  free-disk guard.
- **Read or write outside the intended paths**: external-data paths, safetensors shard paths,
  `turbonnx run` output names, `turbonnx fetch` destinations, symlink or hard-link tricks.
- **Execute code** from a model or template.
- **Hit undefined behaviour** in `unsafe` code, including the SIMD kernels.
- **Leak `HF_TOKEN`** to a host other than the hub's own origin.

Out of scope:

- Wrong numbers on a valid model. That is a bug; please open a normal issue.
- Slow but bounded processing of a large, legal model.
- Attacks that need control of the command line, environment or process.
- The Python tools in `tools/`, which run only on trusted models to make test references.
- Vulnerabilities in dependencies with no turbonnx-specific impact. Report those upstream.

## Known gaps

Some protections are not built yet: there is no per-session memory budget (only a 4 GiB cap per
tensor), constant folding at load is bounded by output size but not by work, there is no panic
boundary, and there is no fuzzing. Until these land, run untrusted models under an OS memory limit
and a timeout. Reports that show a concrete way to exploit these gaps are still welcome.

[docs/security.md](docs/security.md) describes the threat model, what is defended today, the
known gaps and the planned hardening.
