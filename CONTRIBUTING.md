# Contributing to Lake

This guide summarizes how the team works in this repository. The full rationale is in the
[Development Plan](docs/DevelopmentPlan/DevelopmentPlan.tex) (Workflow Plan and Project
Management sections). By contributing, you agree to follow the
[Code of Conduct](CodeOfConduct.md).

## Prerequisites

| Tool | Instructions |
| --- | --- |
| just (build runner) | https://github.com/casey/just/blob/master/README.md#installation |
| uv (Python toolchain) | https://docs.astral.sh/uv/getting-started/installation/ |
| Rustup (Rust toolchain) | https://rustup.rs |
| protoc (Protobuf Compiler) | https://protobuf.dev/installation/ |
| CMake (builds ggml) | https://cmake.org/download/ |
| Clang/libclang (generates the ggml bindings) | macOS: `xcode-select --install`. Linux: your distro's `clang` and `libclang-dev` packages |

Lake requires Python >= 3.15, and rustc >= 1.90, but uv and Rustup should handle this for you.

After installing all of the above, set up Rust:
```sh
rustup update
rustup component add clippy
rustup component add rustfmt
```

## Building, Running, Testing, Linting, and Formatting
The `just` command makes building, testing, linting, and formatting very simple.

ggml is vendored as a git submodule (`runtime/crates/ggml_rs/vendor/ggml`). The runtime `just`
targets fetch it automatically; if you run `cargo` directly, run
`git submodule update --init runtime/crates/ggml_rs/vendor/ggml` once first.

### Building
```sh
just build              # builds all
just build-runtime      # builds runtime/engine only
just build-coordinator  # builds coordinator only
```
Output artifacts are:
- Coordinator: `coordinator/.venv`. `.venv` is a Python virtual environment containing the
  coordinator and all its dependencies. You can run it by calling the entrypoint at `.venv/bin/lake`
  (unix) or `.venv\Scripts\lake.exe` (Windows).
- Engine/runtime: `runtime/target/release/lake_engine` (unix)
  `runtime\target\release\lake_engine.exe` (Windows). This is a binary you can execute directly.

### Running
There is also support for building & immediately running Lake on your development system in one
command:
```sh
just run              # builds & runs all
just run-runtime      # builds & runs runtime/engine only
just run-coordinator  # builds & runs coordinator only
```
This is equivalent to calling `just build`, then calling the coordinator entrypoint and the runtime
binary.

Before running `lake leader`, start `lake_engine` on each device and save the tokenizer as
`models/SmolLM2-1.7B-Instruct-tokenizer.json` at the repo root. [Download the pinned tokenizer][smollm2-tokenizer].
Start a follower, then the leader with its first prompt:

```sh
lake node --listen NODE_HOST:50051 --runtime 127.0.0.1:50061
lake leader --listen LEADER_HOST:50051 --runtime 127.0.0.1:50061 \
  --nodes NODE_HOST:50051 --model models/SmolLM2-1.7B-Instruct-Q8_0.gguf "Hello"
```

The leader prints each response as it streams, then prompts for another turn. Enter `/quit` or
send EOF (Ctrl-D) to end the session and release the model partitions.

[smollm2-tokenizer]: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/31b70e2e869a7173562077fd711b654946d38674/tokenizer.json

### Testing
```sh
just test              # tests all
just test-runtime      # tests runtime/engine only
just test-coordinator  # tests coordinator only
```

Some runtime tests need real model files, so they're skipped by default. To run them, put these
files in `models/` at the repo root (it's gitignored), then run the ignored tests:

| File | Download | SHA-256 |
| --- | --- | --- |
| `SmolLM2-135M-Instruct-Q8_0.gguf` (145 MB) | https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| `SmolLM2-1.7B-Instruct-Q8_0.gguf` (1.8 GB) | https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF | `0c6e8955788b1253f418c354a4bdc4cf507b8cfe49c48bb10c7c58ae713cfa2a` |

```sh
cd runtime && cargo test -p ggml_rs --release -- --ignored --test-threads=1
```

### Linting & Formatting
```sh
just lint              # formats & lints all
just lint-runtime      # formats & lints runtime/engine only
just lint-coordinator  # formats & lints coordinator only
```

### Other
```sh
just clean  # Removes build files
```

## Issues

All formal action items are tracked as GitHub issues, and issues are how work is assigned.
Open one from a template under **New issue**:

| Template | Use it for |
| --- | --- |
| **Docs Update** | Adding a section or document to the project documentation |
| **Peer Review** | Feedback from another team on one of our artifacts |
| **Team Meeting** / **Supervisor Meeting** | Meeting agendas and attendance |
| **Lecture** / **TA Meeting** | Lecture and TA meeting attendance (kept in separate projects) |

A good issue:

- includes a description with everything needed to address it;
- says what **done** looks like: for code, usually a passing test or a recorded measurement;
  for a document section, meeting level 4 of the rubric and passing the deliverable's checklist;
- is estimated, and is split if it looks like more than about eight hours of work;
- has at least one assignee and, where relevant, labels and a milestone.

Design decisions that need deliberation can also be opened as issues and discussed in the
comments.

## Project Board

Project work lives on the [Lake GitHub Project](https://github.com/orgs/capstoneCEGJM/projects/1).
Cards move through **Backlog → Ready → In Progress → In Review → Done**. An issue only moves
to Ready once it has a description, an estimate and an assignee. Each deliverable has a
milestone whose due date is the internal deadline (two days before the course deadline).

## Making Changes

All changes to `main` go through a pull request. Either workflow is fine:

- **Branching:** create a branch in this repository named per
  [Conventional Branch](https://conventionalbranch.org/), e.g. `feature/node-agent-heartbeat`
  or `chore/update-ci`.
- **Forking:** work on any branch in your own fork (one fork per contributor).

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
and should be descriptive but terse, e.g. `docs(SRS): add functional requirements` or
`fix(coordinator): handle node timeout`.

`fixup!` and `squash!` commits are fine while iterating, but CI blocks the merge until they
are squashed. Before merging, run:

```sh
git rebase -i --autosquash origin/main
git push --force-with-lease
```

## Pull Requests

1. Open a pull request against `main`. The description is pre-filled from the
   [PR template](.github/pull_request_template.md): fill in each section, link the issue it
   addresses (`Closes #N` closes it on merge), and work through the checklist.
2. Address the review comments.
3. Merge once the PR has **two approvals** and CI passes.
4. Delete the working branch after merging (branching workflow).

## Documentation

Documents live under `docs/` as LaTeX (or Markdown). CI builds the PDFs for every PR that
touches `docs/`, and on merge commits them to `pdfs/` and publishes them to the
[project site](https://capstonecegjm.github.io/Lake/). Do not commit generated PDFs by hand.
To build locally, run `make` (requires `pdflatex`, and `pandoc` for Markdown documents).
