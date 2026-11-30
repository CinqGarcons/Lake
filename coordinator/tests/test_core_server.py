"""Tests for the Core gRPC server, called through the leader's GrpcCoreClient."""

from unittest.mock import Mock

import grpc
import pytest

from lake.coordination_service import CoreRpcError, GrpcCoreClient
from lake.core import Core
from lake.core_server import start_core_server
from lake.types import CoreStatus, MemberState, Report

LEADER = "10.0.0.1:50051"
NODE = "10.0.0.2:50051"


@pytest.fixture
def runtime():
    """A fake runtime that records its calls and reports fixed health."""
    fake = Mock()
    fake.metrics.return_value = Report(free_memory_bytes=4096, token_rate=2.5)
    return fake


@pytest.fixture
def core(runtime):
    """A node's Core that joins the first leader that invites it, as in the proof of concept."""
    node = Core(runtime, auto_accept_invites=True)
    node.init(NODE)
    return node


@pytest.fixture
def address(core):
    """The address of a running Core server for core."""
    server, port = start_core_server(core, "127.0.0.1:0")
    yield f"127.0.0.1:{port}"
    server.stop(grace=0).wait()


def client_for(address, caller):
    """A leader-side client that names itself as caller on every call."""
    return GrpcCoreClient(address, caller=caller)


def status_code(error: CoreRpcError) -> grpc.StatusCode:
    """The gRPC status code behind a failed client call."""
    cause = error.__cause__
    assert isinstance(cause, grpc.RpcError)
    return cause.code()  # pyright: ignore[reportAttributeAccessIssue]


def test_leader_runs_a_node_over_grpc(address, core, runtime):
    """Invite, load, report health and release each reach Core and the runtime."""
    leader = client_for(address, LEADER)
    try:
        leader.receive_invite(LEADER)
        leader.load_partition("m.gguf", 14, 26, LEADER, LEADER)
        assert core.get_status() == CoreStatus(MemberState.LOADED, LEADER, 14, 26)
        runtime.load.assert_called_once_with("m.gguf", 14, 26)

        assert leader.report_health() == Report(free_memory_bytes=4096, token_rate=2.5)

        leader.release_partition()
        assert core.get_status() == CoreStatus(MemberState.MEMBER, LEADER, None, None)
    finally:
        leader.close()


def test_call_from_another_device_is_permission_denied(address):
    """Only the node's leader may load a partition."""
    leader = client_for(address, LEADER)
    stranger = client_for(address, "10.0.0.9:50051")
    try:
        leader.receive_invite(LEADER)
        with pytest.raises(CoreRpcError) as failure:
            stranger.load_partition("m.gguf", 1, 13, LEADER, LEADER)
    finally:
        leader.close()
        stranger.close()

    assert status_code(failure.value) == grpc.StatusCode.PERMISSION_DENIED


def test_load_failure_reaches_the_leader(address, runtime):
    """A runtime that cannot load is reported to the leader with the runtime's message."""
    runtime.load.side_effect = RuntimeError("out of memory")
    leader = client_for(address, LEADER)
    try:
        leader.receive_invite(LEADER)
        with pytest.raises(CoreRpcError) as failure:
            leader.load_partition("m.gguf", 1, 13, LEADER, LEADER)
    finally:
        leader.close()

    assert status_code(failure.value) == grpc.StatusCode.INTERNAL
    assert "out of memory" in str(failure.value)
