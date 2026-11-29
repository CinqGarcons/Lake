//! This is the entrypoint for Lake's inference engine. This file should contain as little logic as
//! possible. This should serve only as a small wrapper creating an entrypoint around `lib.rs`.

use std::env;

use anyhow::{Context, Result, bail};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let addr = match args.as_slice() {
        [] => "127.0.0.1:50061",
        [flag, addr] if flag == "--runtime" => addr,
        _ => bail!("Usage: lake_engine [--runtime <IP:PORT>]"),
    };
    let addr = addr
        .parse()
        .context("--runtime requires an IP:port address")?;

    let mut signal_result = Ok(());
    engine::serve(addr, async {
        signal_result = tokio::signal::ctrl_c().await;
    })
    .await?;
    signal_result.context("failed to listen for Ctrl-C")
}
