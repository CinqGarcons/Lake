//! The engine crate contains the logic for Lake's inference engine.

use std::future::Future;
use std::mem::size_of;
use std::net::SocketAddr;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use futures_util::stream;
use ggml_rs::{InvalidPartitionRange, KvCache, Model, Tensor};
use tensor_io::basic::TensorIO;
use tensor_io::{Connect, Disconnect, Sender, Serve, Step, basic};
use tokio::net::TcpListener;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::{Mutex, mpsc, oneshot};
use tonic::codegen::BoxStream;
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;
use tonic::{Request, Response, Status, Streaming};

mod proto {
    tonic::include_proto!("lake.runtime.v1");
}

use proto::runtime_server::{Runtime, RuntimeServer};
use proto::{
    Empty,
    EndRequestRequest,
    GenerateRequest,
    GenerateResponse,
    LoadRequest,
    MetricsResponse,
    SetNeighboursRequest,
};

type Reply<T> = oneshot::Sender<Result<T, Status>>;

enum Command {
    Load(LoadRequest, Reply<Empty>),
    SetNeighbours(SetNeighboursRequest, Reply<Empty>),
    Start(Reply<Empty>),
    Stop(Reply<Empty>),
    Unload(Reply<Empty>),
    Metrics(Reply<MetricsResponse>),
    SubmitStep(String, Vec<i32>, Reply<i32>),
    Shutdown,
    EndRequest((), Reply<Empty>),
}

#[derive(Default)]
enum Tio {
    #[default]
    Transitioning,
    Disconnected(TensorIO<basic::Serving, basic::Disconnected>),
    Connected(TensorIO<basic::Serving, basic::Connected>),
}

#[derive(Clone)]
struct RuntimeService {
    commands: mpsc::Sender<Command>,
    generation: Arc<Mutex<u64>>,
}

impl RuntimeService {
    fn new(commands: mpsc::Sender<Command>) -> Self {
        Self {
            commands,
            generation: Arc::default(),
        }
    }

    async fn submit_step(&self, request_id: String, token_ids: Vec<i32>) -> Result<i32, Status> {
        self.call(|reply| Command::SubmitStep(request_id, token_ids, reply))
            .await
            .map(Response::into_inner)
    }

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

    async fn end_request(
        &self,
        _request: Request<EndRequestRequest>,
    ) -> Result<Response<Empty>, Status> {
        self.call(|reply| Command::EndRequest((), reply)).await
    }

    async fn generate(
        &self,
        request: Request<Streaming<GenerateRequest>>,
    ) -> Result<Response<BoxStream<GenerateResponse>>, Status> {
        let mut generation = self
            .generation
            .clone()
            .try_lock_owned()
            .map_err(|_| Status::resource_exhausted("a Generate stream is already active"))?;
        *generation += 1;

        // Own the guard in the stream state so EOF, an error, or a dropped stream releases it.
        // The generation is the worker's request ID, even when clients reuse their own IDs.
        let state = (
            self.clone(),
            request.into_inner(),
            generation,
            None::<String>,
        );

        println!("lake/engine: Starting response generation");

        let responses = stream::try_unfold(
            state,
            |(service, mut input, generation, caller_id)| async move {
                let Some(GenerateRequest {
                    request_id,
                    token_ids,
                    ..
                }) = input.message().await?
                else {
                    return Ok(None);
                };
                if let Some(caller_id) = caller_id {
                    if request_id != caller_id {
                        return Err(Status::invalid_argument(
                            "request ID changed within the stream",
                        ));
                    }
                    if token_ids.len() != 1 {
                        return Err(Status::invalid_argument(
                            "expected one token ID after the prompt",
                        ));
                    }
                } else if request_id.is_empty() || token_ids.is_empty() {
                    return Err(Status::invalid_argument(
                        "a request ID and prompt tokens are required",
                    ));
                }

                // submit_step uses the worker's greedy path. Wait for its token before reading again.
                let token_id = service
                    .submit_step(generation.to_string(), token_ids)
                    .await?;
                let response = GenerateResponse {
                    request_id: request_id.clone(),
                    token_id,
                    stage_compute_ms: Vec::new(),
                };
                Ok(Some((
                    response,
                    (service, input, generation, Some(request_id)),
                )))
            },
        );
        Ok(Response::new(Box::pin(responses)))
    }
}

#[derive(Default)]
struct WorkerState {
    model: Option<Model>,
    kv_cache: Option<KvCache>,
    cache_request: Option<String>,
    leader_request: Option<LeaderRequest>,
    request_generation: u64,
    neighbours: Option<(SocketAddr, SocketAddr)>,
    started: bool,
    tio: Tio,
}

struct LeaderRequest {
    id: String,
    wire_id: String,
    pending: Option<Reply<i32>>,
}

impl WorkerState {
    fn new(tio_addr: SocketAddr) -> Result<(Self, SocketAddr)> {
        let (tio, bound_addr) = TensorIO::new()
            .serve(tio_addr)
            .map_err(|(_, error)| error)?;
        let state = Self {
            tio: Tio::Disconnected(tio),
            ..Self::default()
        };
        Ok((state, bound_addr))
    }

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

        let kv_cache = model
            .new_cache(20000)
            .map_err(|e| Status::internal(format!("could not create kv_cache: {e}")))?;

        self.model = Some(model);
        self.kv_cache = Some(kv_cache);
        self.cache_request = None;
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
        let (_, next) = if let Some(neighbors) = self.neighbours {
            neighbors
        } else {
            return Err(Status::failed_precondition("neighbours not configured"));
        };

        let tio = std::mem::take(&mut self.tio);

        let conn_result = match tio {
            Tio::Connected(tensorio) => tensorio.disconnect().connect(next),
            Tio::Disconnected(tensorio) => tensorio.connect(next),
            Tio::Transitioning => {
                return Err(Status::internal(
                    "internal TensorIO is in a poisoned state, this should never happen",
                ));
            }
        };

        match conn_result {
            Ok(tio) => {
                self.tio = Tio::Connected(tio);
            }
            Err((tio, e)) => {
                self.tio = Tio::Disconnected(tio);
                return Err(Status::not_found(format!(
                    "could not connect to remote server: {}",
                    e
                )));
            }
        }

        self.started = true;
        println!("lake/engine: Started inference loop");
        Ok(Empty {})
    }

    fn stop(&mut self) -> Empty {
        self.started = false;
        if let Some(reply) = self
            .leader_request
            .take()
            .and_then(|request| request.pending)
        {
            let _ = reply.send(Err(Status::failed_precondition("runtime stopped")));
        }
        self.cache_request = None;
        Empty {}
    }

    fn unload(&mut self) -> Result<Empty, Status> {
        self.require_idle()?;
        if self.model.is_none() {
            return Err(Status::failed_precondition("no model loaded"));
        }
        self.model = None;
        self.neighbours = None;
        self.kv_cache = None;
        Ok(Empty {})
    }

    fn end_request(&self) -> Result<Empty, Status> {
        Ok(Empty {})
    }

    fn submit_step(&mut self, id: String, tokens: Vec<i32>, reply: Reply<i32>) {
        if reply.is_closed() {
            return;
        }
        match self.begin_step(&id, &tokens) {
            Ok(wire_id) => {
                self.leader_request = Some(LeaderRequest {
                    id,
                    wire_id,
                    pending: Some(reply),
                });
            }
            Err(error) => {
                let _ = reply.send(Err(error));
            }
        }
    }

    fn begin_step(&mut self, id: &str, tokens: &[i32]) -> Result<String, Status> {
        let model = self
            .model
            .as_ref()
            .filter(|model| self.started && model.is_first())
            .ok_or_else(|| {
                Status::failed_precondition("steps require a started first partition")
            })?;
        if model.is_last() {
            return Err(Status::failed_precondition(
                "steps require a separate last partition",
            ));
        }
        if id.is_empty()
            || tokens.is_empty()
            || tokens
                .iter()
                .any(|&token| token < 0 || token as u32 >= model.hparams().n_vocab)
        {
            return Err(Status::invalid_argument(
                "a request ID and valid token IDs are required",
            ));
        }

        if let Some(pending) = self
            .leader_request
            .as_ref()
            .and_then(|request| request.pending.as_ref())
        {
            if !pending.is_closed() {
                return Err(Status::failed_precondition("a step is already in flight"));
            }
            // Retire the wire ID so a cancelled reply cannot resolve a later submission.
            self.leader_request = None;
        }
        let wire_id = match &self.leader_request {
            Some(request) if request.id == id => request.wire_id.clone(),
            _ => {
                self.request_generation += 1;
                format!("{}:{id}", self.request_generation)
            }
        };
        let cache = self
            .kv_cache
            .as_ref()
            .ok_or_else(|| Status::internal("no KV cache"))?;
        let used = if self.cache_request.as_ref() == Some(&wire_id) {
            cache.n_past()
        } else {
            0
        };
        if tokens.len() > (cache.n_ctx() - used) as usize {
            return Err(Status::invalid_argument(
                "token IDs exceed the remaining context",
            ));
        }
        let result = self.forward_step(Step {
            activations: Tensor::from_i32(tokens),
            request_id: wire_id.clone(),
            temperature: 0.0,
        });
        if result.is_err() {
            self.leader_request = None;
            self.cache_request = None;
        }
        result?;
        Ok(wire_id)
    }

    fn receive_step(&mut self, next_step: Step) -> Result<(), Status> {
        if let Some(model) = self.model.as_ref().filter(|model| model.is_first()) {
            let Some(request) = &mut self.leader_request else {
                return Ok(());
            };
            if next_step.request_id != request.wire_id {
                return Ok(());
            }
            let Some(reply) = request.pending.take() else {
                return Ok(());
            };
            let tensor = next_step.activations;
            let token = if tensor.ne == [1, 1, 1, 1] && tensor.data.len() == size_of::<i32>() {
                tensor.to_i32().and_then(|ids| ids.first().copied())
            } else {
                None
            };
            let result = token
                .filter(|&id| id >= 0 && (id as u32) < model.hparams().n_vocab)
                .ok_or_else(|| Status::internal("expected one returned i32 token ID"));
            let valid = result.is_ok();
            if reply.send(result).is_err() || !valid {
                self.leader_request = None;
                self.cache_request = None;
            }
            return Ok(());
        }
        self.forward_step(next_step)
    }

    fn forward_step(&mut self, next_step: Step) -> Result<(), Status> {
        let model = if let Some(model) = &self.model {
            model
        } else {
            return Err(Status::internal("model is None"));
        };
        let kv_cache = if let Some(kv_cache) = &mut self.kv_cache {
            kv_cache
        } else {
            return Err(Status::internal("kv_cache is None"));
        };

        if self.cache_request.as_ref() != Some(&next_step.request_id) {
            kv_cache.clear();
            self.cache_request = Some(next_step.request_id.clone());
        }
        let out_step = match model.forward(kv_cache, &next_step.activations) {
            Ok(o) => o,
            Err(e) => {
                self.cache_request = None;
                return Err(Status::internal(format!("Forward pass failure: {e}")));
            }
        };

        let out_step = if model.is_last() {
            let token = out_step
                .argmax()
                .ok_or_else(|| Status::internal("no logits for greedy token"))?;
            Tensor::from_i32(&[token])
        } else {
            out_step
        };
        let Tio::Connected(tensorio) = &self.tio else {
            return Err(Status::unavailable("Tensor I/O is disconnected"));
        };

        if let Err(e) = tensorio.send(Step {
            activations: out_step,
            request_id: next_step.request_id,
            temperature: next_step.temperature,
        }) {
            return Err(Status::unavailable(format!(
                "Failed to send step to next node: {e}"
            )));
        }
        Ok(())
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
    tensor_io_addr: SocketAddr,
    shutdown: impl Future<Output = ()>,
) -> Result<()> {
    ensure!(
        addr.ip().is_loopback(),
        "--runtime requires a loopback address"
    );
    let listener = TcpListener::bind(addr).await?;
    eprintln!("Lake Runtime listening on {}", listener.local_addr()?);
    serve_listener(listener, shutdown, tensor_io_addr).await
}

async fn serve_listener(
    listener: TcpListener,
    shutdown: impl Future<Output = ()>,
    tio_addr: SocketAddr,
) -> Result<()> {
    let (ready_tx, ready_rx) = oneshot::channel();
    let (commands, worker) = start_worker(ready_tx, tio_addr)?;
    ready_rx.await??;

    let service = RuntimeService::new(commands.clone());

    let server_result = Server::builder()
        .add_service(RuntimeServer::new(service))
        .serve_with_incoming_shutdown(TcpIncoming::from(listener), shutdown)
        .await;
    let worker_result = stop_worker(commands, worker).await;

    server_result?;
    worker_result
}

fn start_worker(
    ready: oneshot::Sender<Result<SocketAddr>>,
    tio_addr: SocketAddr,
) -> Result<(mpsc::Sender<Command>, JoinHandle<()>)> {
    let (commands, mut pending) = mpsc::channel(1);
    let worker = thread::Builder::new()
        .name("lake-engine-worker".into())
        .spawn(move || {
            let (mut state, bound_addr) = match WorkerState::new(tio_addr) {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };

            let _ = ready.send(Ok(bound_addr));

            // TODO: POC jank. Get rid of this round-robin spinlock.
            let mut did_something = false;
            loop {
                if !did_something {
                    std::thread::sleep(Duration::new(0, 1000000));
                }
                did_something = false;

                match pending.try_recv() {
                    Ok(command) => {
                        did_something = true;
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
                            Command::SubmitStep(id, tokens, reply) => {
                                state.submit_step(id, tokens, reply)
                            }
                            Command::Shutdown => break,
                            Command::EndRequest(_, reply) => {
                                let _ = reply.send(state.end_request());
                            }
                        }
                    }
                    Err(TryRecvError::Disconnected) => {
                        state.stop();
                        let _ = state.unload();
                        break;
                    }
                    _ => {}
                }

                if state.started {
                    let tensorio = match &mut state.tio {
                        Tio::Transitioning => {
                            eprintln!("Skipping inference loop: Tio::Transitioning");
                            continue;
                        }
                        Tio::Disconnected(_) => {
                            eprintln!("Skipping inference loop: Tio::Disconnected");
                            continue;
                        }
                        Tio::Connected(t) => t,
                    };

                    let next_step = if let Some(s) = tensorio.try_recv() {
                        s
                    } else {
                        continue;
                    };
                    if let Err(e) = state.receive_step(next_step) {
                        eprintln!("Peer step failed: {e}");
                    }

                    did_something = true;
                } else {
                    // Drain the upstream when stopped to prevent upstream nodes from blocking on
                    // send().
                    match &mut state.tio {
                        Tio::Connected(t) => {
                            t.drain();
                        }
                        Tio::Disconnected(t) => {
                            t.drain();
                        }
                        _ => {}
                    }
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

    #[test]
    fn rejects_step_before_start() -> Result<()> {
        let (reply, mut response) = oneshot::channel();
        WorkerState::default().submit_step("request".into(), vec![1], reply);
        assert_eq!(
            response.try_recv()?.unwrap_err().code(),
            Code::FailedPrecondition
        );
        Ok(())
    }

    #[tokio::test]
    #[ignore = "needs the pinned SmolLM2-135M-Instruct-Q8_0.gguf model"]
    async fn generate_round_trips_greedy_tokens_between_two_workers() -> Result<()> {
        // SmolLM2's llama.cpp fixture in ggml_rs/tests/model.rs.
        let prompt = vec![
            1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1, 520, 9531, 198,
        ];
        let file = env::var("LAKE_MODEL_135M").unwrap_or_else(|_| {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../models/SmolLM2-135M-Instruct-Q8_0.gguf"
            )
            .into()
        });
        ensure!(Path::new(&file).is_file(), "missing model at {file}");

        let (a_ready, a_addr) = oneshot::channel();
        let (a, a_worker) = start_worker(a_ready, ([127, 0, 0, 1], 0).into())?;
        let (b_ready, b_addr) = oneshot::channel();
        let (b, b_worker) = start_worker(b_ready, ([127, 0, 0, 1], 0).into())?;
        let (a_service, b_service) = (
            RuntimeService::new(a.clone()),
            RuntimeService::new(b.clone()),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = format!("http://{}", listener.local_addr()?);
        let (shutdown, stopped) = oneshot::channel();
        let server = tokio::spawn(
            Server::builder()
                .add_service(RuntimeServer::new(a_service.clone()))
                .serve_with_incoming_shutdown(TcpIncoming::from(listener), async {
                    let _ = stopped.await;
                }),
        );

        let result = timeout(Duration::from_secs(120), async {
            let (a_addr, b_addr) = (a_addr.await??, b_addr.await??);
            for (node, peer, first_unit, last_unit) in
                [(&a_service, b_addr, 1, 16), (&b_service, a_addr, 17, 32)]
            {
                node.call(|reply| {
                    Command::Load(
                        LoadRequest {
                            file: file.clone(),
                            first_unit,
                            last_unit,
                        },
                        reply,
                    )
                })
                .await?;
                node.call(|reply| {
                    Command::SetNeighbours(
                        SetNeighboursRequest {
                            previous_addr: peer.to_string(),
                            next_addr: peer.to_string(),
                        },
                        reply,
                    )
                })
                .await?;
                node.call(Command::Start).await?;
            }

            let mut client = RuntimeClient::connect(endpoint).await?;
            let request = |token_ids| GenerateRequest {
                request_id: "request".into(),
                token_ids,
                temperature: 0.7,
            };
            let (send, mut input) = mpsc::channel(1);
            send.send(request(prompt.clone())).await?;
            let mut tokens = client
                .generate(stream::poll_fn(move |cx| input.poll_recv(cx)))
                .await?
                .into_inner();
            let first = tokens.message().await?.context("missing first token")?;
            assert_eq!((&*first.request_id, first.token_id), ("request", 504));
            assert!(first.stage_compute_ms.is_empty());

            send.send(request(vec![first.token_id])).await?;
            drop(send);
            let second = tokens.message().await?.context("missing feedback token")?;
            assert_eq!((&*second.request_id, second.token_id), ("request", 3575));
            assert!(tokens.message().await?.is_none());

            let mut next = client
                .generate(stream::iter([request(prompt.clone())]))
                .await?
                .into_inner();
            assert_eq!(next.message().await?, Some(first));
            assert!(next.message().await?.is_none());

            for (feedback, expected) in [
                (
                    GenerateRequest {
                        request_id: "other".into(),
                        ..request(vec![504])
                    },
                    "request ID changed within the stream",
                ),
                (
                    request(vec![504, 504]),
                    "expected one token ID after the prompt",
                ),
            ] {
                let mut tokens = client
                    .generate(stream::iter([request(prompt.clone()), feedback]))
                    .await?
                    .into_inner();
                assert_eq!(tokens.message().await?.unwrap().token_id, 504);
                let error = tokens.message().await.unwrap_err();
                assert_eq!(error.code(), Code::InvalidArgument);
                assert_eq!(error.message(), expected);
            }

            Ok::<(), anyhow::Error>(())
        })
        .await;

        let _ = shutdown.send(());
        let (a_stopped, b_stopped, server_stopped) = timeout(Duration::from_secs(5), async {
            tokio::join!(stop_worker(a, a_worker), stop_worker(b, b_worker), server)
        })
        .await?;
        a_stopped?;
        b_stopped?;
        server_stopped??;
        result.context("timed out waiting for the two-worker inference sequence")?
    }

    #[tokio::test]
    async fn worker_stops_when_all_command_senders_drop() -> Result<()> {
        let (ready_tx, ready_rx) = oneshot::channel();
        let (commands, worker) = start_worker(ready_tx, SocketAddr::from(([127, 0, 0, 1], 0)))?;
        ready_rx.await??;

        // No Shutdown is sent: the worker must notice the closed command channel and exit.
        drop(commands);

        let joined = timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || worker.join()),
        )
        .await??;
        joined.map_err(|_| anyhow!("runtime worker panicked"))?;
        Ok(())
    }

    #[tokio::test]
    async fn worker_stops_while_a_command_sender_is_alive() -> Result<()> {
        let (ready_tx, ready_rx) = oneshot::channel();
        let (commands, worker) = start_worker(ready_tx, SocketAddr::from(([127, 0, 0, 1], 0)))?;
        ready_rx.await??;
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
        let server = tokio::spawn(serve_listener(
            listener,
            async {
                let _ = stopped.await;
            },
            SocketAddr::from(([127, 0, 0, 1], 0)),
        ));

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
    async fn generate_releases_stream_guard_after_error_and_cancel() -> Result<()> {
        with_runtime(async |mut client| {
            let (send, mut input) = mpsc::channel(1);
            let mut active = client
                .generate(stream::poll_fn(move |cx| input.poll_recv(cx)))
                .await?
                .into_inner();
            let empty = stream::empty::<GenerateRequest>;
            let overlap = client.generate(empty()).await.unwrap_err();
            assert_eq!(overlap.code(), Code::ResourceExhausted);

            send.send(GenerateRequest {
                request_id: "request".into(),
                ..GenerateRequest::default()
            })
            .await?;
            let invalid = active.message().await.unwrap_err();
            assert_eq!(invalid.code(), Code::InvalidArgument);

            let (_send, mut input) = mpsc::channel(1);
            let mut request = Request::new(stream::poll_fn(move |cx| input.poll_recv(cx)));
            let cancel = request.cancellation_handle();
            let active = client.generate(request).await?.into_inner();
            // Reset the RPC while its request body is still open.
            cancel.cancel();
            drop(active);
            loop {
                match client.generate(empty()).await {
                    Ok(response) => {
                        assert!(response.into_inner().message().await?.is_none());
                        break;
                    }
                    Err(status) if status.code() == Code::ResourceExhausted => {
                        tokio::task::yield_now().await;
                    }
                    Err(status) => return Err(status.into()),
                }
            }
            let unstarted = client
                .generate(stream::iter([GenerateRequest {
                    request_id: "request".into(),
                    token_ids: vec![1],
                    temperature: 0.0,
                }]))
                .await?
                .into_inner()
                .message()
                .await
                .unwrap_err();
            assert_eq!(unstarted.code(), Code::FailedPrecondition);
            Ok(())
        })
        .await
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
    async fn loads_partition_and_starts_with_a_live_peer() -> Result<()> {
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

            // Start() needs a live TensorIO peer to connect to.
            // serve() blocks on the server thread's ready signal, so
            // bind it off the runtime; keep the handle alive for the whole test.
            let (_peer, peer_addr) = tokio::task::spawn_blocking(|| {
                TensorIO::new()
                    .serve(([127, 0, 0, 1], 0).into())
                    .map_err(|(_tio, error)| error)
            })
            .await??;
            client
                .set_neighbours(SetNeighboursRequest {
                    previous_addr: "127.0.0.1:50071".into(),
                    next_addr: peer_addr.to_string(),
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

    // Plain #[test]: WorkerState::new blocks on the TIO server's ready channel, which
    // panics on a tokio runtime thread.
    #[test]
    #[ignore = "needs the pinned SmolLM2-135M-Instruct-Q8_0.gguf model"]
    fn unload_clears_the_kv_cache() -> Result<()> {
        let file = env::var("LAKE_MODEL_135M").unwrap_or_else(|_| {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../models/SmolLM2-135M-Instruct-Q8_0.gguf"
            )
            .into()
        });
        ensure!(Path::new(&file).is_file(), "missing model at {file}");

        let (mut state, _) = WorkerState::new(SocketAddr::from(([127, 0, 0, 1], 0)))?;
        state.load(LoadRequest {
            file,
            first_unit: 2,
            last_unit: 2,
        })?;
        assert!(state.kv_cache.is_some());

        state.unload()?;
        assert!(state.kv_cache.is_none());
        Ok(())
    }
}
