//! Tests that run real model files. They're `#[ignore]`d because CI doesn't have the models; run
//! them locally with `cargo test -p ggml_rs --release -- --ignored --test-threads=1`. (Each model
//! already uses every CPU core, so running the tests in parallel makes them much slower.)
//!
//! The model files are looked up in `models/` at the repo root (see CONTRIBUTING.md), or at the paths
//! in `LAKE_MODEL_135M` / `LAKE_MODEL_1_7B`.
//!
//! # Where the expected tokens come from
//!
//! The token IDs below are reference data, not logic. We use llama.cpp as the known-good
//! implementation: it tokenizes each prompt, then generates greedily (always the top token) on
//! the CPU, and we check that our layers produce exactly the same tokens. The numbers are pasted
//! in so CI doesn't need llama.cpp. To check or regenerate them:
//!
//! ```text
//! tests/record_reference.sh <model.gguf> "What is the capital of France?" 16
//! tests/record_reference.sh <model.gguf> "Explain in two sentences why lakes freeze from the top down." 32
//! ```
//!
//! Recorded with llama.cpp 1.1.0 and these files (bartowski's GGUF builds on Hugging Face):
//!
//! | File | SHA-256 |
//! |---|---|
//! | `SmolLM2-135M-Instruct-Q8_0.gguf` | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
//! | `SmolLM2-1.7B-Instruct-Q8_0.gguf` | `0c6e8955788b1253f418c354a4bdc4cf507b8cfe49c48bb10c7c58ae713cfa2a` |

use std::path::PathBuf;

use ggml_rs::{Model, Tensor};

// The four arrays below are recorded from llama.cpp (greedy, CPU) with tests/record_reference.sh.
// It prints the prompt's token IDs ("prompt:") and llama.cpp's output ("expected:"). See the top
// of this file for why we compare against llama.cpp and which model files were used.

/// "What is the capital of France?" in SmolLM2's chat format, as token IDs. The "prompt:" line of
/// `tests/record_reference.sh <135M.gguf> "What is the capital of France?" 16`.
const PROMPT: [i32; 16] = [
    1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1, 520, 9531, 198,
];

/// The first 16 tokens llama.cpp generates after `PROMPT` with SmolLM2-135M-Instruct Q8_0: the
/// "expected:" line of the same command. Text: "The capital of France is Paris. Paris is a city
/// located in the northern part".
const EXPECTED_135M: [i32; 16] = [
    504, 3575, 282, 4649, 314, 7042, 30, 7042, 314, 253, 2240, 3807, 281, 260, 5761, 599,
];

/// "Explain in two sentences why lakes freeze from the top down." in the same format. The
/// "prompt:" line of `tests/record_reference.sh <1.7B.gguf> "Explain in two sentences why lakes
/// freeze from the top down." 32`. Used for the 1.7B model, which answers `PROMPT` in only 7 tokens
/// before end-of-sequence.
const PROMPT_LAKES: [i32; 21] = [
    1, 4093, 198, 36971, 281, 827, 8545, 1701, 10799, 17701, 429, 260, 1466, 1187, 30, 2, 198, 1,
    520, 9531, 198,
];

/// The first 32 tokens llama.cpp generates after `PROMPT_LAKES` with SmolLM2-1.7B-Instruct Q8_0:
/// the "expected:" line of the same command. Text: "Lakes freeze from the top down due to the
/// formation of a transparent layer of ice on the surface, which acts as an insulator, trapping
/// the cold air".
const EXPECTED_1_7B: [i32; 32] = [
    60, 1154, 17701, 429, 260, 1466, 1187, 1568, 288, 260, 5184, 282, 253, 12375, 4070, 282, 3908,
    335, 260, 2376, 28, 527, 6104, 347, 354, 973, 15057, 28, 26236, 260, 4011, 1512,
];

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

/// Greedily generate `n` tokens after `prompt`, passing activations through each stage in turn
/// (one stage = one node's partition units). The prompt goes through as one batch, then each new
/// token goes through on its own, reusing the KV caches.
fn generate(stages: &[Model], prompt: &[i32], n: usize) -> Vec<i32> {
    let mut caches: Vec<_> = stages.iter().map(|m| m.new_cache(256).unwrap()).collect();
    let mut input = Tensor::from_i32(prompt);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut x = input;
        for (stage, cache) in stages.iter().zip(&mut caches) {
            x = stage.forward(cache, &x).unwrap();
        }
        let token = x.argmax().unwrap();
        out.push(token);
        input = Tensor::from_i32(&[token]);
    }
    out
}

#[test]
#[ignore = "needs models/SmolLM2-135M-Instruct-Q8_0.gguf"]
fn parity_full_range() {
    // 30 transformer layers + the embedding + the output head = 32 partition units.
    let model = Model::load(model_135m(), 1, 32).unwrap();
    assert_eq!(generate(&[model], &PROMPT, 16), EXPECTED_135M);
}

#[test]
#[ignore = "needs models/SmolLM2-135M-Instruct-Q8_0.gguf"]
fn split_equals_whole() {
    // Units 1-16 = embedding + layers 1-15; units 17-32 = layers 16-30 + output head.
    let a = Model::load(model_135m(), 1, 16).unwrap();
    let b = Model::load(model_135m(), 17, 32).unwrap();
    assert!(a.is_first() && !a.is_last());
    assert!(!b.is_first() && b.is_last());
    assert_eq!(generate(&[a, b], &PROMPT, 16), EXPECTED_135M);

    // Uneven three-way split, including a middle node with neither end.
    let stages = [
        Model::load(model_135m(), 1, 4).unwrap(),
        Model::load(model_135m(), 5, 21).unwrap(),
        Model::load(model_135m(), 22, 32).unwrap(),
    ];
    assert_eq!(generate(&stages, &PROMPT, 16), EXPECTED_135M);

    // The embedding alone and the output head alone are valid nodes too (no transformer layers).
    let stages = [
        Model::load(model_135m(), 1, 1).unwrap(),
        Model::load(model_135m(), 2, 31).unwrap(),
        Model::load(model_135m(), 32, 32).unwrap(),
    ];
    assert_eq!(generate(&stages, &PROMPT, 16), EXPECTED_135M);
}

#[test]
#[ignore = "needs models/SmolLM2-1.7B-Instruct-Q8_0.gguf"]
fn parity_1_7b_split_13_13() {
    // The demo model: 24 layers = 26 partition units, split down the middle. Units 1-13 =
    // embedding + layers 1-12; units 14-26 = layers 13-24 + output head.
    let a = Model::load(model_1_7b(), 1, 13).unwrap();
    let b = Model::load(model_1_7b(), 14, 26).unwrap();
    assert_eq!(generate(&[a, b], &PROMPT_LAKES, 32), EXPECTED_1_7B);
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
#[ignore = "needs models/SmolLM2-135M-Instruct-Q8_0.gguf"]
fn rejects_bad_inputs() {
    let b = Model::load(model_135m(), 17, 32).unwrap();
    let mut cache = b.new_cache(8).unwrap();
    // The second node wants a hidden state, not token IDs.
    assert!(b.forward(&mut cache, &Tensor::from_i32(&[1, 2])).is_err());
    // Too many tokens for the cache.
    let n_embd = i64::from(b.hparams().n_embd);
    let big = Tensor::from_f32(&vec![0.0; (n_embd * 9) as usize], [n_embd, 9, 1, 1]);
    assert!(b.forward(&mut cache, &big).is_err());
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
