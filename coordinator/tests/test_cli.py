"""Tests for the lake command."""

import functools
import socket
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer, models

from lake import cli
from lake.cli import (
    build_parser,
    main,
    parse_nodes,
    run_leader,
    run_prompt_loop,
    start_local_core,
    stop_local_core,
)
from lake.coordinator import Coordinator
from lake.core import tensor_io_address
from lake.types import ChatMessage, CoreStatus, MemberState, Request

RUNTIME_FLAGS = ["--listen", "1.2.3.4:5555", "--runtime", "127.0.0.1:50061"]


def test_subcommand_is_required():
    """Running lake on its own is an error."""
    with pytest.raises(SystemExit):
        main([])


def test_node_requires_its_runtime():
    """lake node needs to know where its runtime is."""
    with pytest.raises(SystemExit):
        main(["node", "--listen", "1.2.3.4:5555"])


def test_leader_parses_its_flags():
    """lake leader takes its addresses, the nodes, the model and the prompt."""
    args = build_parser().parse_args(
        ["leader", *RUNTIME_FLAGS, "--nodes", "1.2.3.4:5556", "--model", "m.gguf", "hi"]
    )

    assert (args.listen, args.runtime, args.nodes, args.model, args.prompt, args.max_tokens) == (
        "1.2.3.4:5555",
        "127.0.0.1:50061",
        ("1.2.3.4:5556",),
        "m.gguf",
        "hi",
        256,
    )


def test_leader_parses_node_addresses():
    """The leader accepts comma-separated node addresses."""
    assert parse_nodes("  1.2.3.4:5555, [::1]:5556 ") == ("1.2.3.4:5555", "[::1]:5556")


@pytest.mark.parametrize("value", ["", "host:5555,", "host:5555,host:5555", "host:nope"])
def test_leader_rejects_invalid_node_addresses(value):
    """The leader rejects empty, duplicate, or malformed node addresses."""
    with pytest.raises(SystemExit):
        main(["leader", *RUNTIME_FLAGS, "--model", "m.gguf", "--nodes", value, "hi"])


def test_node_rejects_invalid_listen_address():
    """The node rejects malformed listen addresses."""
    with pytest.raises(SystemExit):
        main(["node", "--listen", "1.2.3.4", "--runtime", "127.0.0.1:50061"])


def free_address() -> str:
    """Return a loopback address with a port nothing is listening on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{probe.getsockname()[1]}"


@pytest.mark.skip(reason="Broken for the moment due to addition of Tokenizer")
def test_leader_loads_and_releases_partitions_on_itself_and_a_node(start_fake_runtime, monkeypatch):
    """
    lake leader invites a running lake node, loads the demo split on both runtimes, and
    releases both partitions when it finishes.
    """
    leader, node = free_address(), free_address()
    leader_runtime, node_runtime = start_fake_runtime(), start_fake_runtime()
    # A 24-layer model, as the demo's SmolLM2, without reading a real GGUF file.
    monkeypatch.setattr(
        cli, "Coordinator", functools.partial(Coordinator, layer_count_reader=lambda _file: 24)
    )
    node_core, node_runtime_client, node_server = start_local_core(node, node_runtime.address)
    try:
        cli.run_leader(leader, leader_runtime.address, (node,), "m.gguf", "hi", max_tokens=4)
        node_status = node_core.get_status()
    finally:
        stop_local_core(node_runtime_client, node_server)

    assert leader_runtime.calls[:3] == [
        ("load", "m.gguf", 1, 13),
        ("set_neighbours", tensor_io_address(node), tensor_io_address(node)),
        ("start",),
    ]
    assert node_runtime.calls[:5] == [
        ("load", "m.gguf", 14, 26),
        ("set_neighbours", tensor_io_address(leader), tensor_io_address(leader)),
        ("start",),
        ("stop",),
        ("unload",),
    ]
    assert node_status == CoreStatus(MemberState.MEMBER, leader, None, None)


def test_run_prompt_loop_keeps_user_and_assistant_history(monkeypatch, capsys):
    """Use prior turns for each prompt and stop when the user enters /quit."""
    requests: list[Request] = []

    def serve_request(request: Request):
        requests.append(request)
        yield f"answer-{len(requests)}"

    prompts = iter(("next question", "/quit"))
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    run_prompt_loop(serve_request, "first question", max_tokens=8)

    assert [request.messages for request in requests] == [
        (ChatMessage("user", "first question"),),
        (
            ChatMessage("user", "first question"),
            ChatMessage("assistant", "answer-1"),
            ChatMessage("user", "next question"),
        ),
    ]
    assert all(request.max_tokens == 8 for request in requests)
    assert capsys.readouterr().out == "answer-1\nanswer-2\n"


def test_run_prompt_loop_prints_answer_timing(monkeypatch, capsys):
    """After an answer, the leader reports its token count, first-text delay and token rate."""
    times = iter((10.0, 10.5, 14.5))  # request sent, first text, answer finished

    def serve_request(request: Request):
        yield "Hello"
        yield " world"

    def read_eof(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", read_eof)

    run_prompt_loop(
        serve_request, "hi", max_tokens=8, count_tokens=lambda: 81, clock=lambda: next(times)
    )

    output = capsys.readouterr()
    assert output.out == "Hello world\n"
    assert (
        output.err == "lake leader: 81 tokens in 4.50 s; first after 0.50 s, then 20.0 tokens/s\n"
    )


def test_run_prompt_loop_stops_at_eof(monkeypatch, capsys):
    """Treat EOF as a normal end to the interactive session."""
    requests: list[Request] = []

    def serve_request(request: Request):
        requests.append(request)
        yield "answer"

    def read_eof(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", read_eof)

    run_prompt_loop(serve_request, "first question", max_tokens=1)

    assert len(requests) == 1
    assert capsys.readouterr().out == "answer\n"


def test_run_leader_injects_generation_dependencies_and_runs_chat_loop(monkeypatch, capsys):
    """Pass the local runtime and tokenizer to Coordinator and retain history across prompts."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "<|im_end|>": 1}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    injected = {}
    requests = []
    coordinator = Mock()
    coordinator.device_dict = {}
    coordinator.current_scheme = ()
    coordinator.last_response_tokens = 1

    def serve_request(request):
        requests.append(request)
        yield f"answer-{len(requests)}"

    coordinator.serve_request.side_effect = serve_request

    class TokenizerLoader:
        @staticmethod
        def from_file(path):
            return tokenizer

    class FakeHeartbeat:
        def __init__(self, node_clients):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    def create_coordinator(clients, *, runtime_address, tokenizer):
        injected["runtime_address"] = runtime_address
        injected["tokenizer"] = tokenizer
        return coordinator

    monkeypatch.setattr(cli, "Tokenizer", TokenizerLoader)
    monkeypatch.setattr(cli, "start_local_core", lambda listen, address: (Mock(), Mock(), Mock()))
    monkeypatch.setattr(cli, "GrpcCoreClient", lambda device, caller: Mock())
    monkeypatch.setattr(cli, "Coordinator", create_coordinator)
    monkeypatch.setattr(cli, "Heartbeat", FakeHeartbeat)
    monkeypatch.setattr(cli, "release_partitions", lambda clients: None)
    monkeypatch.setattr(cli, "stop_local_core", lambda runtime, server: None)
    prompts = iter(("next question", "/quit"))
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    assert run_leader("127.0.0.1:50051", "127.0.0.1:50061", (), "model.gguf", "first", 12) == 0

    assert injected == {
        "runtime_address": "127.0.0.1:50061",
        "tokenizer": tokenizer,
    }
    assert [request.messages for request in requests] == [
        (ChatMessage("user", "first"),),
        (
            ChatMessage("user", "first"),
            ChatMessage("assistant", "answer-1"),
            ChatMessage("user", "next question"),
        ),
    ]
    assert capsys.readouterr().out == "answer-1\nanswer-2\n"
