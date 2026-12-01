"""Tests for the lake command."""

import functools
import socket

import pytest

from lake import cli
from lake.cli import build_parser, main, parse_nodes, start_local_core, stop_local_core
from lake.coordinator import Coordinator
from lake.core import tensor_io_address
from lake.types import CoreStatus, MemberState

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
