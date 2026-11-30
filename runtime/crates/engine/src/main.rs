//! This is the entrypoint for Lake's inference engine. This file should contain as little logic as
//! possible. This should serve only as a small wrapper creating an entrypoint around `lib.rs`.

use std::env;
use std::net::SocketAddr;

use anyhow::{Context, Result, bail, ensure};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let mut runtime_addr = None;
    let mut tensor_io_addr = None;
    while let Some(flag) = args.next() {
        let address = match flag.as_str() {
            "--runtime" => &mut runtime_addr,
            "--tensor-io" => &mut tensor_io_addr,
            _ => bail!("Usage: lake_engine [--runtime <IP:PORT>] [--tensor-io <IP:PORT>]"),
        };
        ensure!(address.is_none(), "{flag} may only be specified once");
        let invalid_address = || format!("{flag} requires an IP:port address");
        let value = args.next().with_context(invalid_address)?;
        *address = Some(value.parse::<SocketAddr>().with_context(invalid_address)?);
    }
    let runtime_addr = runtime_addr.unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 50061)));
    let tensor_io_addr =
        tensor_io_addr.unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 50071)));

    let mut signal_result = Ok(());
    engine::serve(runtime_addr, tensor_io_addr, async {
        signal_result = tokio::signal::ctrl_c().await;
    })
    .await?;
    signal_result.context("failed to listen for Ctrl-C")
}
