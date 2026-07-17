# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Post-quantum encryption and signature scheme implementation in Rust. The `.gitignore` is Cargo-generated, indicating a Rust project structure (`cargo init` or similar).

## Build & Test Commands

```bash
# Build the project
cargo build

# Build in release mode
cargo build --release

# Run all tests
cargo test

# Run a single test (replace test_name with the actual test function name)
cargo test test_name

# Run tests with output
cargo test -- --nocapture

# Run clippy for linting
cargo clippy

# Check formatting
cargo fmt --check

# Format code
cargo fmt

# Run benchmarks (when available)
cargo bench
```

## Project Structure (anticipated)

```
src/
  lib.rs       — Library root, public API exports
  main.rs      — CLI binary entry point (if applicable)
  params.rs    — Parameter sets / security levels
  kem/         — Key Encapsulation Mechanism modules
  signature/   — Signature scheme modules
tests/
  integration/ — Integration tests
benches/       — Benchmarks (criterion)
```

## Code Conventions

- Follow standard Rust 2021 edition idioms and clippy recommendations
- Use `cargo fmt` for consistent formatting
- Tests: prefer doc-tests (`/// # Examples`) for public API functions and `#[cfg(test)] mod tests` for unit tests
- Benchmark any performance-sensitive crypto operations with criterion
- Document public API surface with rustdoc, including panic conditions and security assumptions
- No unsafe code unless strictly necessary for performance; document safety invariants when used