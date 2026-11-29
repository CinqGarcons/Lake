//! The engine crate contains the logic for Lake's inference engine.

use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, anyhow, ensure};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;
use tonic::{Request, Response, Status};

mod proto {
    tonic::include_proto!("lake.runtime.v1");
}

use proto::runtime_server::{Runtime, RuntimeServer};
use proto::{Empty, MetricsResponse};

enum Command {
    Metrics(oneshot::Sender<MetricsResponse>),
    Shutdown,
}

struct RuntimeService {
    commands: mpsc::Sender<Command>,
}

#[tonic::async_trait]
impl Runtime for RuntimeService {
    async fn metrics(&self, _request: Request<Empty>) -> Result<Response<MetricsResponse>, Status> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(Command::Metrics(reply))
            .await
            .map_err(|_| Status::unavailable("runtime worker stopped"))?;

        response
            .await
            .map(Response::new)
            .map_err(|_| Status::unavailable("runtime worker dropped the metrics reply"))
    }
}

/// Serves the local Runtime API until `shutdown` resolves, then joins the engine worker.
pub async fn serve(addr: SocketAddr, shutdown: impl Future<Output = ()>) -> Result<()> {
    ensure!(
        addr.ip().is_loopback(),
        "--runtime requires a loopback address"
    );
    let listener = TcpListener::bind(addr).await?;
    eprintln!("Lake Runtime listening on {}", listener.local_addr()?);
    serve_listener(listener, shutdown).await
}

async fn serve_listener(listener: TcpListener, shutdown: impl Future<Output = ()>) -> Result<()> {
    let (commands, worker) = start_worker()?;
    let service = RuntimeService {
        commands: commands.clone(),
    };

    let server_result = Server::builder()
        .add_service(RuntimeServer::new(service))
        .serve_with_incoming_shutdown(TcpIncoming::from(listener), shutdown)
        .await;
    let worker_result = stop_worker(commands, worker).await;

    server_result?;
    worker_result
}

fn start_worker() -> io::Result<(mpsc::Sender<Command>, JoinHandle<()>)> {
    let (commands, mut pending) = mpsc::channel(1);
    let worker = thread::Builder::new()
        .name("lake-engine-worker".into())
        .spawn(move || {
            while let Some(command) = pending.blocking_recv() {
                match command {
                    Command::Metrics(reply) => {
                        let _ = reply.send(MetricsResponse {
                            // Memory is unmeasured in this slice. The proto has no unknown value.
                            free_memory_bytes: 0,
                            token_rate: 0.0,
                        });
                    }
                    Command::Shutdown => break,
                }
            }
        })?;
    Ok((commands, worker))
}

async fn stop_worker(commands: mpsc::Sender<Command>, worker: JoinHandle<()>) -> Result<()> {
    // RPC tasks can still hold sender clones. A closed receiver means the worker already exited.
    let _ = commands.send(Command::Shutdown).await;
    tokio::task::spawn_blocking(move || {
        worker
            .join()
            .map_err(|_| anyhow!("runtime worker panicked"))
    })
    .await
    .context("failed to join runtime worker")?
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::time::timeout;
    use tonic::Code;

    use super::proto::runtime_client::RuntimeClient;
    use super::*;

    #[tokio::test]
    async fn worker_stops_while_a_command_sender_is_alive() -> Result<()> {
        let (commands, worker) = start_worker()?;
        let retained_sender = commands.clone();

        let stopped = timeout(Duration::from_secs(5), stop_worker(commands, worker)).await;
        let receiver_closed = retained_sender.is_closed();
        drop(retained_sender);

        stopped??;
        assert!(receiver_closed);
        Ok(())
    }

    #[tokio::test]
    async fn metrics_round_trips_through_worker() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = format!("http://{}", listener.local_addr()?);
        let (shutdown, stopped) = oneshot::channel();
        let server = tokio::spawn(serve_listener(listener, async {
            let _ = stopped.await;
        }));

        let rpc_result = timeout(Duration::from_secs(5), async {
            let mut client = RuntimeClient::connect(endpoint).await?;
            let metrics = client.metrics(Empty {}).await?.into_inner();
            let start = client.start(Empty {}).await;
            Ok::<_, anyhow::Error>((metrics, start))
        })
        .await;

        let _ = shutdown.send(());
        let server_result = timeout(Duration::from_secs(5), server).await?;
        server_result??;

        let (metrics, start) = rpc_result??;
        assert_eq!(metrics.free_memory_bytes, 0);
        assert_eq!(metrics.token_rate, 0.0);
        assert_eq!(start.unwrap_err().code(), Code::Unimplemented);
        Ok(())
    }
}
