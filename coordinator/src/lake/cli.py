"""
The lake command. Run `lake node` on every follower, then `lake leader` on the leader.

Start each device's runtime (lake_engine) first. For a leader at 10.0.0.1 and a node at 10.0.0.2:

    # on the node
    lake_engine --runtime 127.0.0.1:50061 --tensor-io 10.0.0.2:50071
    lake node   --listen 10.0.0.2:50051 --runtime 127.0.0.1:50061

    # on the leader
    lake_engine --runtime 127.0.0.1:50061 --tensor-io 10.0.0.1:50071
    lake leader --listen 10.0.0.1:50051 --runtime 127.0.0.1:50061 \
                --nodes 10.0.0.2:50051 --model /abs/path/m.gguf "prompt"

--listen is where this device's Core listens. It is also the device's ID in the Lake network,
so it must be an address the other devices can reach. --runtime is this device's lake_engine.

lake_engine's --tensor-io is where it receives tensors from the previous node. It must be on
the same IP as --listen, at the --listen port + 20, because that is where Core tells the other
nodes to send (TENSOR_IO_PORT_OFFSET in core.py). The model path is opened by each device's
lake_engine, so use the same absolute path on every device.

lake node joins the first leader that invites it, runs the partition it is given, and goes
back to waiting if its leader stops calling. lake leader invites the nodes, loads the model
across them and itself, prints the response to the prompt, then releases every partition.
"""

import argparse
import contextlib
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

import grpc
from tokenizers import Tokenizer

from lake.coordination_service import CoreClient, CoreRpcError, GrpcCoreClient
from lake.coordinator import Coordinator
from lake.core import LEADER_TIMEOUT, Core
from lake.core_server import start_core_server
from lake.errors import NotLoaded, NoValidScheme, RequestFailed, Unconfirmed, UnknownDevice
from lake.runtime_client import GrpcRuntime, RuntimeRpcError
from lake.types import (
    ChatMessage,
    CoreStatus,
    DeviceID,
    DevState,
    MemberState,
    Request,
)

RUNTIME_WAIT = 5.0
"""Seconds to wait at startup for this device's runtime to accept connections."""

STATUS_INTERVAL = 1.0
"""Seconds between lake node's checks of its leader and status."""

HEARTBEAT_INTERVAL = 5.0
"""
Seconds between the leader's ReportHealth calls to each node, from just before the model loads.

Each call restarts the node's LEADER_TIMEOUT, so a node does not decide the leader has failed
while the leader is busy generating. It must stay well under LEADER_TIMEOUT.
"""

SERVER_GRACE = 1.0
"""Seconds a stopping Core server gives calls in progress to finish."""

LEADER_ERRORS = (NoValidScheme, NotLoaded, RequestFailed, Unconfirmed, UnknownDevice)
"""Coordinator errors that end lake leader with a message instead of a traceback."""

LEADER_ERRORS = (NoValidScheme, NotLoaded, RequestFailed, Unconfirmed, UnknownDevice)
"""Coordinator errors that end lake leader with a message instead of a traceback."""

_SMOLLM2_EOS = "<|im_end|>"
_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[3] / "models/SmolLM2-1.7B-Instruct-tokenizer.json"
)


def parse_address(value: str) -> str:
    """Validate a host:port address."""
    try:
        address = urlsplit(f"//{value}")
        port = address.port
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid address {value!r}: {error}") from error

    if (
        not address.hostname
        or port is None
        or not 1 <= port <= 65535
        or address.path
        or address.query
        or address.fragment
        or address.username is not None
        or address.password is not None
        or any(character.isspace() for character in value)
    ):
        raise argparse.ArgumentTypeError(f"expected a host:port address, got {value!r}")

    return value


def parse_nodes(value: str) -> tuple[str, ...]:
    """Parse a comma-separated list of host:port addresses."""
    nodes = tuple(parse_address(node.strip()) for node in value.split(","))
    if len(set(nodes)) != len(nodes):
        raise argparse.ArgumentTypeError("node addresses must be unique")
    return nodes


def build_parser() -> argparse.ArgumentParser:
    """Return the parser for the lake command and its node and leader subcommands."""
    parser = argparse.ArgumentParser(prog="lake")
    sub = parser.add_subparsers(dest="command", required=True)

    node = sub.add_parser("node", help="run Core and wait for a leader")
    leader = sub.add_parser("leader", help="run Core and the Coordinator, and answer prompts")
    for subcommand in (node, leader):
        subcommand.add_argument(
            "--listen",
            type=parse_address,
            required=True,
            metavar="HOST:PORT",
            help="where this device's Core listens; also its device ID",
        )
        subcommand.add_argument(
            "--runtime",
            type=parse_address,
            required=True,
            metavar="HOST:PORT",
            help="this device's running lake_engine",
        )

    # post-poc: implement structuring arguments as a list to simplify string parsing
    leader.add_argument("prompt", help="first prompt to send to the model")
    leader.add_argument("--nodes", type=parse_nodes, default=(), metavar="HOST:PORT,...")
    leader.add_argument("--model", required=True, metavar="FILE", help="GGUF model file")
    leader.add_argument(
        "--max-tokens", type=int, default=256, metavar="N", help="most tokens to generate"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Primary entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "node":
        return run_node(args.listen, args.runtime)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return run_leader(
        args.listen, args.runtime, args.nodes, args.model, args.prompt, args.max_tokens
    )


def run_node(
    listen: DeviceID,
    runtime_address: str,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """
    Run lake node until Ctrl+C, and return the exit code.

    Every STATUS_INTERVAL it checks that its leader is still calling (Core.check_leader) and
    prints the node's status when it changes. A node whose leader is lost unloads its partition
    and waits for the next leader.
    """
    try:
        core, runtime, server = start_local_core(listen, runtime_address)
    except TimeoutError as error:
        print(f"lake node: {error}", file=sys.stderr)
        return 1

    print(f"lake node: listening on {listen}", file=sys.stderr)
    last_status = None
    try:
        while True:
            if core.check_leader():
                print(
                    f"lake node: no call from the leader for {LEADER_TIMEOUT:.0f} s, left its network",
                    file=sys.stderr,
                )
            status = core.get_status()
            if status != last_status:
                print(f"lake node: {describe_status(status)}", file=sys.stderr)
                last_status = status
            sleep(STATUS_INTERVAL)
    except KeyboardInterrupt:
        pass
    finally:
        stop_local_core(runtime, server)
    return 0


def run_leader(
    listen: DeviceID,
    runtime_address: str,
    nodes: Sequence[DeviceID],
    model_file: str,
    prompt: str,
    max_tokens: int,
) -> int:
    """
    Run the leader, answer prompts until /quit or EOF, and release all partitions.

    Invites the nodes, loads model_file across them and the leader, prints the response as it
    streams, then releases every partition, whether or not that succeeded.
    """
    try:
        tokenizer = Tokenizer.from_file(str(_TOKENIZER_PATH))
    except Exception as error:  # noqa: BLE001 - Tokenizers raises plain Exception.
        print(f"lake leader: could not tokenize with {_TOKENIZER_PATH}: {error}", file=sys.stderr)
        return 1
    if tokenizer.token_to_id(_SMOLLM2_EOS) is None:
        print(
            f"lake leader: tokenizer is missing SmolLM2 EOS {_SMOLLM2_EOS}",
            file=sys.stderr,
        )
        return 1

    try:
        core, runtime, server = start_local_core(listen, runtime_address)
    except TimeoutError as error:
        print(f"lake leader: {error}", file=sys.stderr)
        return 1

    clients = {device: GrpcCoreClient(device, caller=listen) for device in (listen, *nodes)}
    node_clients = {device: clients[device] for device in nodes}
    coordinator = Coordinator(
        clients,
        runtime_address=runtime_address,
        tokenizer=tokenizer,
    )
    coordinator.init(listen)
    # The Coordinator only invites other devices, but it loads a partition on the leader's own
    # Core too, which only accepts that from its leader. So the leader's Core joins its own
    # network here.
    core.receive_invite(listen)
    heartbeat = Heartbeat(node_clients)

    exit_code = 1
    try:
        coordinator.invite_devices(set(nodes))
        unreachable = [
            device for device in nodes if coordinator.device_dict[device] == DevState.FAILED
        ]
        if unreachable:
            print(f"lake leader: could not invite {', '.join(unreachable)}", file=sys.stderr)
            return exit_code

        heartbeat.start()
        coordinator.load_model(model_file)
        for segment in coordinator.current_scheme:
            print(
                f"lake leader: {segment.node} runs units {segment.first}-{segment.last}",
                file=sys.stderr,
            )

        run_prompt_loop(
            coordinator.serve_request,
            prompt,
            max_tokens,
            count_tokens=lambda: coordinator.last_response_tokens,
        )
        exit_code = 0
    except NotImplementedError:
        print("lake leader: Coordinator.serve_request is not implemented yet", file=sys.stderr)
        exit_code = 1
    except LEADER_ERRORS as error:
        print(f"lake leader: {type(error).__name__}: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        heartbeat.stop()
        release_partitions(clients)
        for client in clients.values():
            client.close()
        stop_local_core(runtime, server)
    return exit_code


def run_prompt_loop(
    serve_request: Callable[[Request], Generator[str]],
    first_prompt: str,
    max_tokens: int,
    count_tokens: Callable[[], int] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """
    Serve the initial prompt and subsequent user prompts with accumulated chat history.

    After each answer, prints how long it took to stderr (see describe_answer_timing).
    count_tokens returns how many tokens the last answer had; without it, the token count
    and rate are left out.
    """
    messages = [ChatMessage("user", first_prompt)]
    while True:
        request = Request(messages=tuple(messages), max_tokens=max_tokens, temperature=0.0)
        response: list[str] = []
        started = clock()
        first_text_at = None
        stream = serve_request(request)
        with contextlib.closing(stream):
            for text in stream:
                if first_text_at is None:
                    first_text_at = clock()
                print(text, end="", flush=True)
                response.append(text)
        print()
        finished = clock()
        tokens = count_tokens() if count_tokens is not None else None
        first_text_seconds = None if first_text_at is None else first_text_at - started
        timing = describe_answer_timing(tokens, finished - started, first_text_seconds)
        # Blank lines set the summary apart from the answer above and the next prompt below.
        print(f"\nlake leader: {timing}\n", file=sys.stderr)
        messages.append(ChatMessage("assistant", "".join(response)))

        try:
            prompt = input("You: ")
        except EOFError:
            return
        if prompt == "/quit":
            return
        messages.append(ChatMessage("user", prompt))


def describe_answer_timing(
    tokens: int | None, total_seconds: float, first_text_seconds: float | None
) -> str:
    """
    Describe how long an answer took, for example
    "87 tokens in 4.10 s - first after 0.38 s - 21.2 tokens/s".

    The first text waits for the whole prompt to be processed, so the rate is measured after it:
    it is the generation speed. tokens is None when the count is unknown.
    """
    if tokens is None:
        summary = f"answered in {total_seconds:.2f} s"
    else:
        summary = f"{tokens} tokens in {total_seconds:.2f} s"
    if first_text_seconds is None:
        return f"{summary} - no text"
    summary += f" - first after {first_text_seconds:.2f} s"
    generating_seconds = total_seconds - first_text_seconds
    if tokens is not None and tokens > 1 and generating_seconds > 0:
        summary += f" - {(tokens - 1) / generating_seconds:.1f} tokens/s"
    return summary


def start_local_core(
    listen: DeviceID, runtime_address: str
) -> tuple[Core, GrpcRuntime, grpc.Server]:
    """
    Start this device's Core, driving the runtime at runtime_address, and serve it on listen.

    Raises TimeoutError if no runtime is listening on runtime_address.
    """
    runtime = GrpcRuntime(runtime_address)
    try:
        runtime.wait_until_reachable(RUNTIME_WAIT)
    except TimeoutError:
        runtime.close()
        raise
    # The proof of concept has no owner to ask, so a node joins the first leader that invites it.
    core = Core(runtime, auto_accept_invites=True)
    core.init(listen)
    server, _ = start_core_server(core, listen)
    return core, runtime, server


def stop_local_core(runtime: GrpcRuntime, server: grpc.Server) -> None:
    """
    Stop serving Core, then stop and unload the runtime.

    The runtime keeps running after lake exits, and refuses a new Load while a partition is still
    running, so it is cleared here for the next run. Errors are ignored: it may hold nothing.
    """
    server.stop(SERVER_GRACE).wait()
    with contextlib.suppress(RuntimeRpcError):
        runtime.stop()
    with contextlib.suppress(RuntimeRpcError):
        runtime.unload()
    runtime.close()


def release_partitions(clients: Mapping[DeviceID, CoreClient]) -> None:
    """Ask every Core to release its partition, ignoring Cores that fail or hold nothing."""
    for client in clients.values():
        with contextlib.suppress(CoreRpcError):
            client.release_partition()


def describe_status(status: CoreStatus) -> str:
    """Describe a node's status in a few words, for lake node's log."""
    match status.member_state:
        case MemberState.IDLE:
            return "waiting for a leader"
        case MemberState.INVITED:
            return f"invited by {status.leader}"
        case MemberState.MEMBER:
            return f"in the network of {status.leader}"
        case MemberState.LOADED:
            return f"running units {status.first_unit}-{status.last_unit} for {status.leader}"


class Heartbeat:
    """
    Calls ReportHealth on every node each HEARTBEAT_INTERVAL, in a background thread.

    Temporary, for the proof of concept only. It stands in for Coordinator.monitor_network,
    which is not implemented yet. It keeps each node's leader timeout from expiring during
    generation, and prints any node that stops answering.
    """

    # post-poc: replace with Coordinator.monitor_network, which also records each node's Report
    # and rebuilds the network when a node fails, then delete this class.

    def __init__(self, node_clients: Mapping[DeviceID, CoreClient]) -> None:
        self.node_clients = node_clients
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, name="lake-heartbeat", daemon=True)

    def start(self) -> None:
        """Start calling the nodes."""
        self.thread.start()

    def stop(self) -> None:
        """Stop calling the nodes, and wait for a call in progress to finish."""
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join()

    def _run(self) -> None:
        """Call every node, then wait HEARTBEAT_INTERVAL, until stop is called."""
        while not self.stopped.wait(HEARTBEAT_INTERVAL):
            for device, client in self.node_clients.items():
                try:
                    client.report_health()
                except CoreRpcError as error:
                    print(f"lake leader: {device} did not answer: {error}", file=sys.stderr)
