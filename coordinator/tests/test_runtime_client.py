"""Tests for GrpcRuntime, the client Core uses to drive the runtime, against a fake runtime."""

from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from lake import runtime_pb2, runtime_pb2_grpc
from lake.runtime_client import GrpcRuntime, RuntimeRpcError
from lake.types import Report


class FakeRuntime(runtime_pb2_grpc.RuntimeServicer):
    """Records the calls it receives, and fails Load if load_error is set."""

    def __init__(self):
        self.calls = []
        self.load_error = None
        self.port = 0

    def Load(self, request, context):
        """Record the partition to load, or fail with load_error."""
        if self.load_error:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, self.load_error)
        self.calls.append(("load", request.file, request.first_unit, request.last_unit))
        return runtime_pb2.Empty()

    def SetNeighbours(self, request, context):
        """Record the neighbour addresses."""
        self.calls.append(("set_neighbours", request.previous_addr, request.next_addr))
        return runtime_pb2.Empty()

    def Start(self, request, context):
        """Record a start."""
        self.calls.append(("start",))
        return runtime_pb2.Empty()

    def Stop(self, request, context):
        """Record a stop."""
        self.calls.append(("stop",))
        return runtime_pb2.Empty()

    def Unload(self, request, context):
        """Record an unload."""
        self.calls.append(("unload",))
        return runtime_pb2.Empty()

    def Metrics(self, request, context):
        """Return fixed metrics."""
        return runtime_pb2.MetricsResponse(free_memory_bytes=4096, token_rate=2.5)


@pytest.fixture
def fake_runtime():
    """A fake runtime served on a free loopback port."""
    fake = FakeRuntime()
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        runtime_pb2_grpc.add_RuntimeServicer_to_server(fake, server)
        fake.port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        yield fake
        server.stop(grace=0).wait()


@pytest.fixture
def runtime(fake_runtime):
    """A GrpcRuntime connected to fake_runtime."""
    client = GrpcRuntime(f"127.0.0.1:{fake_runtime.port}")
    yield client
    client.close()


def test_each_method_sends_its_rpc(runtime, fake_runtime):
    """Core's calls reach the runtime as the matching RPCs, with their arguments."""
    runtime.wait_until_reachable(timeout=5)
    runtime.load("m.gguf", 14, 26)
    runtime.set_neighbours("10.0.0.1:50071", "10.0.0.1:50071")
    runtime.start()
    runtime.stop()
    runtime.unload()

    assert fake_runtime.calls == [
        ("load", "m.gguf", 14, 26),
        ("set_neighbours", "10.0.0.1:50071", "10.0.0.1:50071"),
        ("start",),
        ("stop",),
        ("unload",),
    ]
    assert runtime.metrics() == Report(free_memory_bytes=4096, token_rate=2.5)


def test_failed_rpc_raises_with_the_runtime_message(runtime, fake_runtime):
    """A runtime error reaches Core as RuntimeRpcError, keeping the runtime's message."""
    fake_runtime.load_error = "first_unit out of range"

    with pytest.raises(RuntimeRpcError, match="first_unit out of range"):
        runtime.load("m.gguf", 30, 31)


def test_unreachable_runtime_times_out():
    """Waiting for a runtime that is not running fails with a clear error."""
    runtime = GrpcRuntime("127.0.0.1:1")
    try:
        with pytest.raises(TimeoutError, match=r"127\.0\.0\.1:1"):
            runtime.wait_until_reachable(timeout=0.2)
    finally:
        runtime.close()
