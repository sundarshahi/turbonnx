---
name: Bug report
about: A model, command or API that fails, crashes or gives wrong results
title: ""
labels: bug
assignees: ""
---

<!--
Security problem (a crash, hang, unbounded memory or file access caused by a model, tokenizer or
template file)? Do not file it here. Report it privately: see SECURITY.md.
-->

## What happened

<!-- What you ran, what you expected, and what you got. Paste the full error message. -->

## How to reproduce

```sh
# the exact command, or a minimal Rust snippet
```

**Model:** <!-- a public link, or how to build it. For an ONNX model, paste `turbonnx info model.onnx`. -->

## Environment

- turbonnx commit or version: <!-- `git rev-parse --short HEAD` or `turbonnx --version` -->
- OS and version:
- CPU: <!-- e.g. Apple M2, Graviton2, x86_64 model -->
- `turbonnx isa` output:
- Rust version (`rustc --version`):
- Relevant environment variables (`RAYON_NUM_THREADS`, `TURBONNX_*`):

## Wrong numbers only

<!--
If outputs differ from ONNX Runtime or transformers: which reference version, the largest
difference you saw, and whether it changes with RAYON_NUM_THREADS=1 or TURBONNX_DISABLE_OPT=all.
-->
