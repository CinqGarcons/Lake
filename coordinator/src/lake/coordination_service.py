"""Synchronous gRPC client for a node's Core service."""

from collections.abc import Callable
from typing import Any, Protocol

import grpc

from lake import coordination_pb2, coordination_pb2_grpc
from lake.types import DeviceID, Report

NODE_TIMEOUT = 5.0
LOAD_TIMEOUT = 60.0
"""Seconds to wait for LoadPartition, which reads the node's part of the model from disk."""
CALLER_METADATA_KEY = "lake-device-id"


class CoreClient(Protocol):
    """Client on the core node for reception of invites and messages."""

    def receive_invite(self, leader: DeviceID) -> None:
        """Invite this node to join the leader's Lake network."""

    def load_partition(
        self, file: str, first: int, last: int, previous: DeviceID, next_: DeviceID
    ) -> None:
        """Load an inclusive layer range and connect it to its neighbours."""

    def release_partition(self) -> None:
        """Unload this node's model partition."""

    def report_health(self) -> Report:
        """Return the node's current health report."""
        ...


class CoreRpcError(Exception):
    """A Core RPC failed or exceeded its deadline."""

    def __init__(self, operation: str, address: str, error: grpc.RpcError):
        code = error.code()
        details = error.details()
        super().__init__(f"{operation} RPC to {address} failed ({code}): {details}")


class GrpcCoreClient:
    """A synchronous client for one Core service."""

    def __init__(self, address: str, caller: DeviceID, timeout: float = NODE_TIMEOUT) -> None:
        self.address = address
        self.caller = caller
        self.timeout = timeout
        self.channel = grpc.insecure_channel(address)
        self.stub = coordination_pb2_grpc.CoreStub(self.channel)

    def receive_invite(self, leader: DeviceID) -> None:
        """Send an invitation request to Core."""
        self._call(
            "ReceiveInvite",
            self.stub.ReceiveInvite,
            coordination_pb2.ReceiveInviteRequest(leader_id=leader),
        )

    def load_partition(
        self, file: str, first: int, last: int, previous: DeviceID, next_: DeviceID
    ) -> None:
        """Load an inclusive layer range on Core."""
        request = coordination_pb2.LoadPartitionRequest(
            file=file,
            first_unit=first,
            last_unit=last,
            previous_node=previous,
            next_node=next_,
        )
        self._call("LoadPartition", self.stub.LoadPartition, request, timeout=LOAD_TIMEOUT)

    def release_partition(self) -> None:
        """Ask Core to unload its model partition."""
        self._call("ReleasePartition", self.stub.ReleasePartition, coordination_pb2.Empty())

    def report_health(self) -> Report:
        """Fetch Core's current health report."""
        response = self._call("ReportHealth", self.stub.ReportHealth, coordination_pb2.Empty())
        return Report(free_memory_bytes=response.free_memory_bytes, token_rate=response.token_rate)

    def close(self) -> None:
        """Close the underlying gRPC channel."""
        self.channel.close()

    def _call(
        self,
        operation: str,
        rpc: Callable[..., Any],
        request: object,
        timeout: float | None = None,
    ) -> Any:
        """Make one RPC, waiting timeout seconds for it, or self.timeout if not given."""
        try:
            return rpc(
                request,
                timeout=self.timeout if timeout is None else timeout,
                metadata=((CALLER_METADATA_KEY, self.caller),),
            )
        except grpc.RpcError as error:
            raise CoreRpcError(operation, self.address, error) from error
