//! The engine crate contains the logic for Lake's inference engine.

use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, anyhow, ensure};
use ggml_rs::{InvalidPartitionRange, Model};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;
use tonic::{Request, Response, Status};

mod proto {
    tonic::include_proto!("lake.runtime.v1");
}

use proto::runtime_server::{Runtime, RuntimeServer};
use proto::{Empty, LoadRequest, MetricsResponse, SetNeighboursRequest};

type Reply<T> = oneshot::Sender<Result<T, Status>>;

enum Command {
    Load(LoadRequest, Reply<Empty>),
    SetNeighbours(SetNeighboursRequest, Reply<Empty>),
    Start(Reply<Empty>),
    Stop(Reply<Empty>),
    Unload(Reply<Empty>),
    Metrics(Reply<MetricsResponse>),
    Shutdown,
}

struct RuntimeService {
    commands: mpsc::Sender<Command>,
}

impl RuntimeService {
    async fn call<T>(
        &self,
        command: impl FnOnce(Reply<T>) -> Command,
    ) -> Result<Response<T>, Status> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(command(reply))
            .await
            .map_err(|_| Status::unavailable("runtime worker stopped"))?;

        response
            .await
            .map_err(|_| Status::unavailable("runtime worker dropped the reply"))?
            .map(Response::new)
    }
}

#[tonic::async_trait]
impl Runtime for RuntimeService {
    async fn load(&self, request: Request<LoadRequest>) -> Result<Response<Empty>, Status> {
        self.call(|reply| Command::Load(request.into_inner(), reply))
            .await
    }

    async fn set_neighbours(
        &self,
        request: Request<SetNeighboursRequest>,
    ) -> Result<Response<Empty>, Status> {
        self.call(|reply| Command::SetNeighbours(request.into_inner(), reply))
            .await
    }

    async fn start(&self, _request: Request<Empty>) -> Result<Response<Empty>, Status> {
        self.call(Command::Start).await
    }

    async fn stop(&self, _request: Request<Empty>) -> Result<Response<Empty>, Status> {
        self.call(Command::Stop).await
    }

    async fn unload(&self, _request: Request<Empty>) -> Result<Response<Empty>, Status> {
        self.call(Command::Unload).await
    }

    async fn metrics(&self, _request: Request<Empty>) -> Result<Response<MetricsResponse>, Status> {
        self.call(Command::Metrics).await
    }
}

#[derive(Default)]
struct WorkerState {
    model: Option<Model>,
    neighbours: Option<(SocketAddr, SocketAddr)>,
    started: bool,
}

impl WorkerState {
    fn require_idle(&self) -> Result<(), Status> {
        if self.started {
            return Err(Status::failed_precondition("runtime already started"));
        }
        Ok(())
    }

    fn load(&mut self, request: LoadRequest) -> Result<Empty, Status> {
        self.require_idle()?;
        if request.first_unit < 1 || request.last_unit < request.first_unit {
            return Err(Status::invalid_argument(
                "partition units must satisfy 1 <= first <= last",
            ));
        }
        if request.file.is_empty() {
            return Err(Status::invalid_argument("model file is required"));
        }

        let model = Model::load(
            request.file,
            request.first_unit as u32,
            request.last_unit as u32,
        )
        .map_err(|error| {
            if error.is::<InvalidPartitionRange>() {
                Status::invalid_argument(error.to_string())
            } else {
                Status::internal(format!("could not load model: {error}"))
            }
        })?;
        self.model = Some(model);
        Ok(Empty {})
    }

    fn set_neighbours(&mut self, request: SetNeighboursRequest) -> Result<Empty, Status> {
        self.require_idle()?;
        let previous = parse_neighbour(&request.previous_addr, "previous_addr")?;
        let next = parse_neighbour(&request.next_addr, "next_addr")?;
        self.neighbours = Some((previous, next));
        Ok(Empty {})
    }

    fn start(&mut self) -> Result<Empty, Status> {
        self.require_idle()?;
        if self.model.is_none() {
            return Err(Status::failed_precondition("no model loaded"));
        }
        if self.neighbours.is_none() {
            return Err(Status::failed_precondition("neighbours not configured"));
        }
        // Starting the Tensor I/O pipeline belongs to the next slice.
        self.started = true;
        Ok(Empty {})
    }

    fn stop(&mut self) -> Empty {
        self.started = false;
        Empty {}
    }

    fn unload(&mut self) -> Result<Empty, Status> {
        self.require_idle()?;
        if self.model.is_none() {
            return Err(Status::failed_precondition("no model loaded"));
        }
        self.model = None;
        self.neighbours = None;
        Ok(Empty {})
    }
}

fn parse_neighbour(value: &str, field: &str) -> Result<SocketAddr, Status> {
    let addr: SocketAddr = value
        .parse()
        .map_err(|_| Status::invalid_argument(format!("{field} must be an IP:port address")))?;
    if addr.port() == 0 || addr.ip().is_unspecified() {
        return Err(Status::invalid_argument(format!(
            "{field} needs a specified IP and nonzero port"
        )));
    }
    Ok(addr)
}

/// Serves the local Runtime API until `shutdown` resolves, then joins the engine worker.
/// `tensor_io_addr` specifies this node's future peer-facing listener.
pub async fn serve(
    addr: SocketAddr,
    tensor_io_addr: Option<SocketAddr>,
    shutdown: impl Future<Output = ()>,
) -> Result<()> {
    ensure!(
        addr.ip().is_loopback(),
        "--runtime requires a loopback address"
    );
    let listener = TcpListener::bind(addr).await?;
    eprintln!("Lake Runtime listening on {}", listener.local_addr()?);
    if let Some(tensor_io_addr) = tensor_io_addr {
        eprintln!("Lake Tensor I/O bind address is {tensor_io_addr} (listener deferred)");
    }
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
            let mut state = WorkerState::default();
            while let Some(command) = pending.blocking_recv() {
                match command {
                    Command::Load(request, reply) => {
                        let _ = reply.send(state.load(request));
                    }
                    Command::SetNeighbours(request, reply) => {
                        let _ = reply.send(state.set_neighbours(request));
                    }
                    Command::Start(reply) => {
                        let _ = reply.send(state.start());
                    }
                    Command::Stop(reply) => {
                        let _ = reply.send(Ok(state.stop()));
                    }
                    Command::Unload(reply) => {
                        let _ = reply.send(state.unload());
                    }
                    Command::Metrics(reply) => {
                        let _ = reply.send(Ok(MetricsResponse {
                            // Memory is unmeasured in this slice. The proto has no unknown value.
                            free_memory_bytes: 0,
                            token_rate: 0.0,
                        }));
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
    use std::env;
    use std::path::Path;
    use std::time::Duration;

    use tokio::time::timeout;
    use tonic::Code;
    use tonic::transport::Channel;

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

    async fn with_runtime(
        test: impl AsyncFnOnce(RuntimeClient<Channel>) -> Result<()>,
    ) -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = format!("http://{}", listener.local_addr()?);
        let (shutdown, stopped) = oneshot::channel();
        let server = tokio::spawn(serve_listener(listener, async {
            let _ = stopped.await;
        }));

        let rpc_result = timeout(Duration::from_secs(15), async {
            let client = RuntimeClient::connect(endpoint).await?;
            test(client).await
        })
        .await;

        let _ = shutdown.send(());
        let server_result = timeout(Duration::from_secs(5), server).await?;
        server_result??;

        rpc_result?
    }

    #[tokio::test]
    async fn control_calls_validate_inputs_and_report_idle_metrics() -> Result<()> {
        with_runtime(async |mut client| {
            for (first_unit, last_unit) in [(-1, 2), (0, 2), (2, 1)] {
                let error = client
                    .load(LoadRequest {
                        file: "unused.gguf".into(),
                        first_unit,
                        last_unit,
                    })
                    .await
                    .unwrap_err();
                assert_eq!(error.code(), Code::InvalidArgument);
            }

            for (previous_addr, next_addr) in [
                ("localhost:50071", "127.0.0.1:50072"),
                ("127.0.0.1:50071", "127.0.0.1:0"),
                ("127.0.0.1:50071", "0.0.0.0:50072"),
            ] {
                let error = client
                    .set_neighbours(SetNeighboursRequest {
                        previous_addr: previous_addr.into(),
                        next_addr: next_addr.into(),
                    })
                    .await
                    .unwrap_err();
                assert_eq!(error.code(), Code::InvalidArgument);
            }
            client
                .set_neighbours(SetNeighboursRequest {
                    previous_addr: "[::1]:50071".into(),
                    next_addr: "127.0.0.1:50072".into(),
                })
                .await?;

            let start = client.start(Empty {}).await.unwrap_err();
            assert_eq!(start.code(), Code::FailedPrecondition);
            assert_eq!(start.message(), "no model loaded");
            let metrics = client.metrics(Empty {}).await?.into_inner();
            assert_eq!(metrics.free_memory_bytes, 0);
            assert_eq!(metrics.token_rate, 0.0);
            client.stop(Empty {}).await?;
            client.stop(Empty {}).await?;
            let unload = client.unload(Empty {}).await.unwrap_err();
            assert_eq!(unload.code(), Code::FailedPrecondition);
            assert_eq!(unload.message(), "no model loaded");
            Ok(())
        })
        .await
    }

    #[tokio::test]
    #[ignore = "needs the pinned SmolLM2-135M-Instruct-Q8_0.gguf model"]
    async fn loads_partition_and_starts_without_connecting() -> Result<()> {
        let file = env::var("LAKE_MODEL_135M").unwrap_or_else(|_| {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../models/SmolLM2-135M-Instruct-Q8_0.gguf"
            )
            .into()
        });
        ensure!(Path::new(&file).is_file(), "missing model at {file}");

        with_runtime(async move |mut client| {
            let partition = LoadRequest {
                file,
                first_unit: 2,
                last_unit: 2,
            };
            client.load(partition.clone()).await?;

            let start = client.start(Empty {}).await.unwrap_err();
            assert_eq!(start.code(), Code::FailedPrecondition);
            assert_eq!(start.message(), "neighbours not configured");

            let invalid_range = LoadRequest {
                last_unit: 33,
                ..partition.clone()
            };
            assert_eq!(
                client.load(invalid_range).await.unwrap_err().code(),
                Code::InvalidArgument
            );
            let failed_load = LoadRequest {
                file: format!("{}.missing", partition.file),
                ..partition.clone()
            };
            assert_eq!(
                client.load(failed_load).await.unwrap_err().code(),
                Code::Internal
            );

            client
                .set_neighbours(SetNeighboursRequest {
                    previous_addr: "127.0.0.1:50071".into(),
                    next_addr: "127.0.0.1:50072".into(),
                })
                .await?;
            let invalid_neighbours = SetNeighboursRequest {
                previous_addr: "127.0.0.1:50073".into(),
                next_addr: String::new(),
            };
            assert_eq!(
                client
                    .set_neighbours(invalid_neighbours)
                    .await
                    .unwrap_err()
                    .code(),
                Code::InvalidArgument
            );

            client.start(Empty {}).await?;
            assert_eq!(
                client.start(Empty {}).await.unwrap_err().code(),
                Code::FailedPrecondition
            );
            assert_eq!(
                client.load(partition.clone()).await.unwrap_err().code(),
                Code::FailedPrecondition
            );
            assert_eq!(
                client
                    .set_neighbours(SetNeighboursRequest::default())
                    .await
                    .unwrap_err()
                    .code(),
                Code::FailedPrecondition
            );
            assert_eq!(client.metrics(Empty {}).await?.into_inner().token_rate, 0.0);

            let unload = client.unload(Empty {}).await.unwrap_err();
            assert_eq!(unload.code(), Code::FailedPrecondition);
            assert_eq!(unload.message(), "runtime already started");
            client.stop(Empty {}).await?;
            client.start(Empty {}).await?;

            // Core stops a previously started partition before unloading it.
            client.stop(Empty {}).await?;
            client.unload(Empty {}).await?;
            let start = client.start(Empty {}).await.unwrap_err();
            assert_eq!(start.message(), "no model loaded");

            client.load(partition).await?;
            let start = client.start(Empty {}).await.unwrap_err();
            assert_eq!(start.message(), "neighbours not configured");
            // Core also unloads a partially configured partition after a failed Start.
            client.unload(Empty {}).await?;
            Ok(())
        })
        .await
    }
}
