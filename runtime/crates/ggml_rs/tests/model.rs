//! Tests that load real model files. They're `#[ignore]`d because CI doesn't have the models; run
//! them locally with `cargo test -p ggml_rs --release -- --ignored --test-threads=1`. (Each model
//! already uses every CPU core, so running the tests in parallel makes them much slower.)
//!
//! The model files are looked up in `models/` at the repo root (see CONTRIBUTING.md), or at the
//! paths in `LAKE_MODEL_135M` / `LAKE_MODEL_1_7B`.

use std::path::PathBuf;

use ggml_rs::Model;

fn model_path(env: &str, file: &str) -> PathBuf {
    std::env::var_os(env).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models")
            .join(file)
    })
}

fn model_135m() -> PathBuf {
    model_path("LAKE_MODEL_135M", "SmolLM2-135M-Instruct-Q8_0.gguf")
}

fn model_1_7b() -> PathBuf {
    model_path("LAKE_MODEL_1_7B", "SmolLM2-1.7B-Instruct-Q8_0.gguf")
}

#[test]
#[ignore = "needs models/SmolLM2-135M-Instruct-Q8_0.gguf"]
fn loads_only_its_layers_from_file() {
    // 30 transformer layers + the embedding + the output head = 32 partition units.
    let whole = Model::load(model_135m(), 1, 32).unwrap();
    assert_eq!(whole.hparams().n_units(), 32);
    assert!(whole.is_first() && whole.is_last());

    // Units 1-16: the embedding and layers 1-15 (blk.0..=blk.14).
    let a = Model::load(model_135m(), 1, 16).unwrap();
    assert!(a.is_first() && !a.is_last());
    let names = a.loaded_tensors();
    assert!(names.iter().any(|n| n == "token_embd.weight"));
    assert!(names.iter().any(|n| n.starts_with("blk.14.")));
    assert!(!names.iter().any(|n| n.starts_with("blk.15.")));
    assert!(!names.iter().any(|n| n == "output_norm.weight"));

    // Units 17-32: layers 16-30 (blk.15..=blk.29) and the output head.
    let b = Model::load(model_135m(), 17, 32).unwrap();
    assert!(!b.is_first() && b.is_last());
    let names = b.loaded_tensors();
    assert!(!names.iter().any(|n| n.starts_with("blk.14.")));
    assert!(names.iter().any(|n| n.starts_with("blk.15.")));
    assert!(names.iter().any(|n| n == "output_norm.weight"));

    // Half the layers should take well under the whole file's weight memory.
    assert!(a.weights_bytes() < whole.weights_bytes());
    assert!(b.weights_bytes() < whole.weights_bytes());
}

#[test]
#[ignore = "needs models/SmolLM2-135M-Instruct-Q8_0.gguf"]
fn rejects_bad_ranges() {
    assert!(Model::load(model_135m(), 0, 5).is_err());
    assert!(Model::load(model_135m(), 10, 5).is_err());
    assert!(Model::load(model_135m(), 1, 33).is_err()); // only 32 units
}

#[test]
#[ignore = "needs models/SmolLM2-1.7B-Instruct-Q8_0.gguf"]
fn loads_demo_split_1_7b() {
    // The demo model: 24 layers = 26 partition units, split 1-13 / 14-26.
    let a = Model::load(model_1_7b(), 1, 13).unwrap();
    let b = Model::load(model_1_7b(), 14, 26).unwrap();
    assert_eq!(a.hparams().n_units(), 26);
    assert!(a.loaded_tensors().iter().any(|n| n.starts_with("blk.11.")));
    assert!(!a.loaded_tensors().iter().any(|n| n.starts_with("blk.12.")));
    assert!(b.loaded_tensors().iter().any(|n| n.starts_with("blk.12.")));
    assert!(b.loaded_tensors().iter().any(|n| n.starts_with("blk.23.")));
}
