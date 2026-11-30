"""
The gRPC server that lets the leader's Coordinator call this node's Core.

Every node, the leader included, runs one of these. It serves the Core service in
proto/coordination.proto, and each RPC calls the matching Core method:

    ReceiveInvite    -> Core.receive_invite
    LoadPartition    -> Core.load_partition
    ReleasePartition -> Core.release_partition
    ReportHealth     -> Core.report_health

The leader's side of these calls is GrpcCoreClient in coordination_service.py. It names itself
in the lake-device-id metadata of every call, which this server passes to Core as the caller,
so Core can refuse calls that do not come from its leader.

Core's errors are sent back as gRPC status codes (see STATUS_FOR_ERROR), with the error's
message as the details.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NoReturn

import grpc

from lake import coordination_pb2, coordination_pb2_grpc
from lake.coordination_service import CALLER_METADATA_KEY
from lake.core import Core
from lake.errors import Busy, LoadFailed, NotInitialised, NotLeader
from lake.types import DeviceID

STATUS_FOR_ERROR: dict[type[Exception], grpc.StatusCode] = {
    NotInitialised: grpc.StatusCode.FAILED_PRECONDITION,
    Busy: grpc.StatusCode.FAILED_PRECONDITION,
    NotLeader: grpc.StatusCode.PERMISSION_DENIED,
    LoadFailed: grpc.StatusCode.INTERNAL,
}
"""The gRPC status code the leader receives for each error Core can raise."""

SERVER_THREADS = 4
"""How many calls the server runs at once. Any small number works: every RPC takes Core's lock."""


class CoreServer(coordination_pb2_grpc.CoreServicer):
    """
    Answers the leader's Core RPCs by calling this node's Core.

    The methods are named after the RPCs, as the generated CoreServicer requires.
    """

    def __init__(self, core: Core) -> None:
        self.core = core

    def ReceiveInvite(
        self, request: coordination_pb2.ReceiveInviteRequest, context: grpc.ServicerContext
    ) -> coordination_pb2.Empty:
        """Record the leader's invitation to join its Lake network."""
        call_core(context, lambda: self.core.receive_invite(request.leader_id))
        return coordination_pb2.Empty()

    def LoadPartition(
        self, request: coordination_pb2.LoadPartitionRequest, context: grpc.ServicerContext
    ) -> coordination_pb2.Empty:
        """Load and start the partition the leader assigned. Returns once it is running."""
        caller = caller_of(context)
        call_core(
            context,
            lambda: self.core.load_partition(
                caller,
                request.file,
                request.first_unit,
                request.last_unit,
                request.previous_node,
                request.next_node,
            ),
        )
        return coordination_pb2.Empty()

    def ReleasePartition(
        self, request: coordination_pb2.Empty, context: grpc.ServicerContext
    ) -> coordination_pb2.Empty:
        """Stop and unload this node's partition."""
        caller = caller_of(context)
        call_core(context, lambda: self.core.release_partition(caller))
        return coordination_pb2.Empty()

    def ReportHealth(
        self, request: coordination_pb2.Empty, context: grpc.ServicerContext
    ) -> coordination_pb2.ReportHealthResponse:
        """Return this node's free memory and token throughput."""
        caller = caller_of(context)
        report = call_core(context, lambda: self.core.report_health(caller))
        return coordination_pb2.ReportHealthResponse(
            free_memory_bytes=report.free_memory_bytes, token_rate=report.token_rate
        )


def caller_of(context: grpc.ServicerContext) -> DeviceID:
    """Return the device ID the caller put in its lake-device-id metadata."""
    for key, value in context.invocation_metadata():
        if key == CALLER_METADATA_KEY and isinstance(value, str):
            return value
    context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"missing {CALLER_METADATA_KEY} metadata")
    raise AssertionError("context.abort always raises")


def call_core[Result](context: grpc.ServicerContext, core_call: Callable[[], Result]) -> Result:
    """
    Run core_call and return its result.

    If it raises one of Core's errors, end the RPC with that error's status code instead.
    """
    try:
        return core_call()
    except tuple(STATUS_FOR_ERROR) as error:
        abort_with_error(context, error)


def abort_with_error(context: grpc.ServicerContext, error: Exception) -> NoReturn:
    """End the current RPC with the status code for error, and its message as the details."""
    context.abort(STATUS_FOR_ERROR[type(error)], str(error) or type(error).__name__)
    raise AssertionError("context.abort always raises")


def start_core_server(core: Core, address: str) -> tuple[grpc.Server, int]:
    """
    Serve core on address ("IP:port") in background threads, and return the server and its port.

    Port 0 lets the operating system pick a free port, which the returned port tells you.
    Call server.stop(grace) to shut it down.
    """
    server = grpc.server(ThreadPoolExecutor(max_workers=SERVER_THREADS))
    coordination_pb2_grpc.add_CoreServicer_to_server(CoreServer(core), server)
    port = server.add_insecure_port(address)
    server.start()
    return server, port
