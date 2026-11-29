//! Generates Rust bindings for the local Runtime protocol.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto = "../../../proto/runtime.proto";
    println!("cargo:rerun-if-changed={proto}");
    tonic_prost_build::configure()
        .generate_default_stubs(true)
        .compile_protos(&[proto], &["../../../proto"])?;
    Ok(())
}
