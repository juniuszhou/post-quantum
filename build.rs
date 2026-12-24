use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/cuPQC/poly_add.cu");
    println!("cargo:rerun-if-env-changed=CUPQC_SDK_DIR");
    println!("cargo:rerun-if-env-changed=NVCC");

    // Only build the CUDA shim when the optional `cupqc` feature is enabled.
    if env::var_os("CARGO_FEATURE_CUPQC").is_none() {
        return;
    }

    let sdk_dir = env::var_os("CUPQC_SDK_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cupqc-sdk"));
    if !sdk_dir.join("include/cupqc").is_dir() || !sdk_dir.join("lib").is_dir() {
        panic!(
            "cuPQC SDK not found at {}. Set CUPQC_SDK_DIR to a cuPQC 0.6.1+ installation.",
            sdk_dir.display()
        );
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let cuda_nvcc = PathBuf::from("/usr/local/cuda/bin/nvcc");
            if cuda_nvcc.exists() {
                cuda_nvcc
            } else {
                PathBuf::from("nvcc")
            }
        });

    let out_lib = out_dir.join("libcupqc_poly_add.so");
    let status = Command::new(&nvcc)
        .args([
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-dlto",
            "-arch=native",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-O3",
        ])
        .arg(format!("-I{}", sdk_dir.join("include").display()))
        .arg(format!("-I{}", sdk_dir.join("include/cupqc").display()))
        .arg(format!("-L{}", sdk_dir.join("lib").display()))
        .arg("-lcupqc-ntt")
        .arg("src/cuPQC/poly_add.cu")
        .arg("-o")
        .arg(&out_lib)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", nvcc.display()));

    if !status.success() {
        panic!("nvcc failed to build the cuPQC polynomial-add shim ({status})");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=cupqc_poly_add");
    println!("cargo:rustc-link-arg-bins={}", out_lib.display());
    println!(
        "cargo:rustc-link-arg-bins=-Wl,-rpath,{}",
        out_dir.display()
    );
}
