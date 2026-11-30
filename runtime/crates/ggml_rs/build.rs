//! Script run at compile time. Builds the vendored ggml C library with CMake, links it statically,
//! and generates Rust bindings for its headers with bindgen.

use std::env;
use std::path::PathBuf;

fn main() {
    let ggml_src = PathBuf::from("vendor/ggml");
    assert!(
        ggml_src.join("CMakeLists.txt").exists(),
        "vendor/ggml is empty: run `just build` from the repo root (it fetches the submodule), or \
         `git submodule update --init runtime/crates/ggml_rs/vendor/ggml`"
    );

    // Build ggml as static libraries with only the CPU backend. Metal and BLAS stay off until the
    // CPU path is correct. OpenMP is off so we don't have to find and link an OpenMP runtime; ggml
    // falls back to its own thread pool.
    let dst = cmake::Config::new(&ggml_src)
        // Install the libraries to `lib/` on every platform (Fedora/RHEL default to `lib64/`).
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_BUILD_TESTS", "OFF")
        .define("GGML_BUILD_EXAMPLES", "OFF")
        .define("GGML_METAL", "OFF")
        .define("GGML_BLAS", "OFF")
        .define("GGML_OPENMP", "OFF")
        // A release build of ggml. The cmake crate replaces CMake's per-configuration flags on
        // Windows (MSVC), which drops NDEBUG and leaves ggml's debug checks and logging on. Setting
        // it explicitly makes every platform match; on macOS and Linux it's already set.
        .cflag("-DNDEBUG")
        .cxxflag("-DNDEBUG")
        .profile("Release")
        .build();

    let lib_dir = dst.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Order matters for static linking: a library must come before the libraries it depends on.
    for lib in ["ggml", "ggml-cpu", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    // Parts of ggml-cpu are C++, so the C++ standard library has to be linked too.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=c++");
            // ggml-cpu calls Apple's Accelerate (vDSP) for some vector math.
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        "windows" => {
            // ggml-cpu reads the CPU's name from the registry (RegOpenKeyEx and friends), which
            // lives in advapi32. MSVC links it by default for C++ projects; Rust's linker doesn't.
            println!("cargo:rustc-link-lib=advapi32");
        }
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }

    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=vendor/ggml/include");
    println!("cargo:rerun-if-changed=vendor/ggml/src");

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", ggml_src.join("include").display()))
        // Only generate what we use from ggml and gguf, not every libc symbol the headers pull in.
        .allowlist_function("(ggml|gguf)_.*")
        .allowlist_type("(ggml|gguf)_.*")
        .allowlist_var("(GGML|GGUF)_.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .generate()
        .expect("bindgen failed to generate ggml bindings");

    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("could not write bindings.rs");
}
