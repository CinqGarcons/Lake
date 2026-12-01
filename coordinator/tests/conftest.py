"""Test helpers shared by several test files."""

from concurrent.futures import ThreadPoolExecutor

import grpc
import pytest

from lake import runtime_pb2, runtime_pb2_grpc


class FakeRuntime(runtime_pb2_grpc.RuntimeServicer):
    """A stand-in for lake_engine that records the calls it receives, and fails Load if told to."""

    def __init__(self):
        self.calls = []
        self.load_error = None
        self.address = ""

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
def start_fake_runtime():
    """Start fake runtimes on free loopback ports. Each call returns a new FakeRuntime."""
    servers = []

    def start():
        fake = FakeRuntime()
        server = grpc.server(ThreadPoolExecutor(max_workers=2))
        runtime_pb2_grpc.add_RuntimeServicer_to_server(fake, server)
        fake.address = f"127.0.0.1:{server.add_insecure_port('127.0.0.1:0')}"
        server.start()
        servers.append(server)
        return fake

    yield start
    for server in servers:
        server.stop(grace=0).wait()
