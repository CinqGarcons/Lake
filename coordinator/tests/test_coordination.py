"""Tests for the Core gRPC client."""

from concurrent.futures import ThreadPoolExecutor

import grpc

from lake import coordination_pb2, coordination_pb2_grpc
from lake.coordination_service import CALLER_METADATA_KEY, GrpcCoreClient
from lake.types import Report


class _FakeCoreService(coordination_pb2_grpc.CoreServicer):
    """Capture requests received by the generated gRPC service."""

    def __init__(self):
        self.calls = []

    def ReceiveInvite(self, request, context):
        """Record an invitation request."""
        self.calls.append(
            ("invite", request.leader_id, dict(context.invocation_metadata())[CALLER_METADATA_KEY])
        )
        return coordination_pb2.Empty()

    def LoadPartition(self, request, context):
        """Record a partition assignment."""
        self.calls.append(
            (
                "load",
                request.file,
                request.first_unit,
                request.last_unit,
                request.previous_node,
                request.next_node,
                dict(context.invocation_metadata())[CALLER_METADATA_KEY],
            )
        )
        return coordination_pb2.Empty()

    def ReleasePartition(self, request, context):
        """Record a partition release."""
        self.calls.append(
            (
                "release",
                request.SerializeToString(),
                dict(context.invocation_metadata())[CALLER_METADATA_KEY],
            )
        )
        return coordination_pb2.Empty()

    def ReportHealth(self, request, context):
        """Return a sample health report."""
        self.calls.append(
            (
                "health",
                request.SerializeToString(),
                dict(context.invocation_metadata())[CALLER_METADATA_KEY],
            )
        )
        return coordination_pb2.ReportHealthResponse(free_memory_bytes=4096, token_rate=2.5)


def test_grpc_core_client_sends_requests_and_caller_metadata():
    """The client serializes each coordinator operation over gRPC."""
    service = _FakeCoreService()
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        coordination_pb2_grpc.add_CoreServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        client = GrpcCoreClient(f"127.0.0.1:{port}", caller="leader")
        try:
            client.receive_invite("leader")
            client.load_partition("model.gguf", 0, 15, "", "follower")
            client.release_partition()
            report = client.report_health()
        finally:
            client.close()
            server.stop(grace=0).wait()

    assert service.calls == [
        ("invite", "leader", "leader"),
        ("load", "model.gguf", 0, 15, "", "follower", "leader"),
        ("release", b"", "leader"),
        ("health", b"", "leader"),
    ]
    assert report == Report(free_memory_bytes=4096, token_rate=2.5)
