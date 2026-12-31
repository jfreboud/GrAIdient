# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What GrAIdient is

Swift + Metal deep-learning framework (training *and* inference) for Apple Silicon, by Jean-François Reboud. This clone is JF's fork (`jfreboud/GrAIdient`, branch `main`), version 0.4.0+. It is the framework layer under **GrAIl** (interpretability toolkit at `../GrAIl`), which depends on it via `.package(path: "../GrAIdient")`.

## Layout

| Path | Contents |
|---|---|
| `Sources/GrAIdient/Core` | Layer/model core, optimizer, math functions (activation, normalization) |
| `Sources/GrAIdient/Layer1D` / `Layer2D` / `LayerSeq` | Layers by shape family; `LayerSeq` holds the LLM stack |
| `Sources/GrAIdient/Metal` | `MetalKernel` + `.metal` kernels (Float/Half pairs), registered in `MetalConfig.swift` |
| `Sources/GrAITestsUtils` | Trainer, gradient/flow-checking helpers |
| `Tests/GrAITests` | Pure-Swift unit tests, incl. `NLPTests.swift` |
| `Tests/GrAITorchTests` | Reference comparisons against PyTorch via PythonKit — needs a Python env (`Base/python_lib`) |
| `Tests/GrAIBenchmarks` | Benchmarks of the dense matrix products (layers vs MPS and `matmul2d`), of a sparse autoencoder step and of a Vision Transformer step, no Python |
| `Tests/GrAIExamples` | End-to-end examples: CIFAR/VGG, Transformer, `LLMExample.swift` (Mistral 7B, Llama 2/3, Gemma2-2B; weight paths hardcoded to local disk, loaded via PythonKit) |

## Building and testing

- swift-tools 5.7, macOS 13+, Swift 5 language mode. Tests use **XCTest** — follow that convention here (Swift Testing is the convention in GrAIl only).
- Command-line builds need the full Xcode toolchain: `xcode-select -p` must point at `/Applications/Xcode.app/Contents/Developer` (CommandLineTools lacks some libraries). If it does not, prefix commands with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.
- Fast check: `swift build`. Unit tests: `swift test --filter GrAITests`.
- Dense layers benchmark: `swift test -c release --filter GrAIBenchmarks.DenseBenchmark` (skipped in debug; under a minute, about 2.5 GB, on mains power). It saves `matmul-<gpu>.md`, ignored by git. Run it before and after changing a dense kernel, with nothing else using the GPU.
- SAE benchmark: `swift test -c release --filter GrAIBenchmarks.SAEBenchmark` times one training step of a sparse autoencoder, with and without `matmul2d`, and saves `sae-<gpu>.md`.
- Model benchmark: `swift test -c release --filter GrAIBenchmarks.TransformerBenchmark` times one training and one inference step in float32 and float16, under the same conditions, and saves `transformer-<gpu>.md`. It is the end-to-end check of a kernel change.
- `GrAITorchTests` and `GrAIExamples` require a configured Python env (`graiexamples`, with `python_lib` installed in editable mode from `Tests/GrAIExamples/Base`) and local model weights. The LLM examples read the `GRAI_WEIGHTS_DIR` environment variable, one folder per model (`mistral-7B-Instruct-v0.3`, `Meta-Llama-3-8B-Instruct`, `llama-2-7b-chat`, `gemma-2-2b-it`), and skip when it or the model is missing. A run holds 38–42 GB in memory: do not run them casually. Example: `GRAI_WEIGHTS_DIR=/path/to/weights swift test -c release --filter GrAIExamples.LLMExampleTests/testPredict1`.
- New layers require gradient tests (reference-value comparison, < 1% relative tolerance); follow existing patterns in `Tests/GrAITests`.

## Conventions

- Swift, 4-space indent, Allman braces (opening brace on its own line).
- Metal kernels come in Float/Half pairs and must be registered in `Metal/MetalConfig.swift`.
- Kernels using `matmul2d` are registered in `CONFIG_KERNELS_MATMUL2D`: they are compiled for Metal 4, only on macOS 26. A layer using one keeps its generic kernel as a fallback, and both paths are tested (`GrAI.Opti.matmul2d = false`). A build failure only prints a message, so a test must check that the kernel exists.
- Metal kernel parameters are ordered: input buffers, then constants (new ones last), then output buffers. Keep the `setBuffer`/`setBytes` indices in that order.
- Float16 compute via `GrAI.Precision.float16`; GPU via `GrAI.Opti.GPU = true` after touching `MetalKernel.get`. In tests, set `GrAI.Opti.GPU = true` before `GrAI.Precision.float = true`: float precision with CPU optimization is a fatal error.
- A new layer hyperparameter is a **required** `init` argument (no default), as `theta` in `RoPESeq` and `eps` in `RMSNormSeq`: every call site must state it. It is serialized, passed on by `copy` and `removeActivation`, and decoded with `decodeIfPresent`, falling back to the former value.
- Hyperparameters in the LLM examples come from the model's own config (`params.json`, `config.json`), both in Swift and in the Python reference.
- Where code goes: a generic differentiable primitive belongs in this repo, with its gradient tests; interpretability logic belongs in GrAIl.
- Work stays on this fork: nothing goes back to `owkin/GrAIdient`, so divergence from it is not a constraint.
- `CHANGELOG.md` is maintained: under `[unreleased]`, one line per PR, newest first, made of the PR title verbatim followed by a link to the PR (`<title> [#N](https://github.com/jfreboud/GrAIdient/pull/N)\`; every line ends with `\` except the last).
