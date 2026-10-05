# Agent Directives & Operational Protocol for Noyer

This document defines core operational constraints and rules that all AI coding agents, subagents, and automated workflows MUST follow when interacting with the Noyer repository.

---

## 1. Always Use `uv` for Python

- **Universal Rule**: Always execute Python commands and scripts using `uv run`.
  ```bash
  uv run noyer solve <path/to/problem.json>
  uv run noyer compile <path/to/problem.json>
  uv run python <script.py>
  ```
- **Virtual Environment Management**: Do NOT invoke system python, activate local environments directly, or install dependencies globally. All dependencies are managed strictly via `uv` and `pyproject.toml`.

---

## 2. Self-Sufficient & Isolated Repository

- **Noyer is 100% Self-Sufficient**: All source code, build scripts, environments, and tests reside entirely within `/home/gauss/code/noyer`.
- **Dependencies**: `vendor/raylib` provides static Raylib 5.5 for the retro Atari-2600 UI.
- **Reference Directories are Read-Only**: External repositories or sibling directories outside `/home/gauss/code/noyer` are available **strictly for read-only reference**.
- **No External Linking or Cross-Directory Execution**:
  - NEVER execute commands inside external directories.
  - NEVER import, link to, or create code dependencies on files located outside the `noyer` workspace directory.
  - Do not introduce submodules or path dependencies pointing outside `/home/gauss/code/noyer`.

---

## 3. Clean Source Tree & Generated Artifact Isolation

- **Source Code vs. Generated Artifacts**:
  - The repository source tree contains **only framework files** and **canonical mathematical problem definitions in JSON** (`problems/*.json`).
  - All generated artifacts—including compiled binaries (`build/bin/`), shared libraries (`build/lib/`), intermediate C files (`*.c`), binary problem descriptors (`*.bin`, `*.gui.bin`), and proof certificate reports (`*_certificate.json`)—belong strictly in the `build/` directory (e.g., `build/problems/`).
- **Never Commit Generated Artifacts**:
  - Binary descriptors (`.bin`), compiled executables, generated problem C structs (`.c` in `problems/`), and certificate reports must **NEVER** be committed or added to git source control.
  - Verify `git status` before committing to ensure no compiled binaries or generated problem code are staged.

---

## 4. Single-Command Problem Solving Pipeline

To compile, search, and certify mathematical problems:
```bash
# One-shot solve arbitrary JSON problem specification:
uv run noyer solve problems/<problem_name>.json

# Standalone compilation to build/problems/:
uv run noyer compile problems/<problem_name>.json

# High-throughput Tensor Core Cayley expansion benchmark:
uv run noyer bench
```

All test binaries and fixtures must be built dynamically via:
```bash
make test
```
