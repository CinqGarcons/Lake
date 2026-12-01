"""
The client Core uses to drive this node's runtime (the Rust Inference Engine).

The runtime is a separate process on the same device. It serves the Runtime service in
proto/runtime.proto on a loopback address, given to lake_engine as --runtime. GrpcRuntime turns
each method of Core's Runtime interface into one RPC:

    load           -> Load
    set_neighbours -> SetNeighbours
    start          -> Start
    stop           -> Stop
    unload         -> Unload
    metrics        -> Metrics

A failed RPC raises RuntimeRpcError. Core turns errors during a load into LoadFailed for the leader.
"""

from collections.abc import Callable
from typing import Any

import grpc

from lake import runtime_pb2, runtime_pb2_grpc
from lake.types import Report

RUNTIME_TIMEOUT = 5.0
"""Seconds to wait for a runtime RPC other than Load and Start."""

RUNTIME_LOAD_TIMEOUT = 50.0
"""Seconds to wait for Load, which reads the partition from disk."""

RUNTIME_START_TIMEOUT = 30.0
"""Seconds to wait for Start, which connects this node's Tensor I/O to the next node."""

# One LoadPartition from the leader runs Load, SetNeighbours and Start, so these add up to less
# than the leader's LOAD_TIMEOUT (coordination_service.py). A slow step then fails here first, and
# the leader gets the runtime's error instead of its own deadline.


class RuntimeRpcError(Exception):
    """A runtime RPC failed or exceeded its deadline."""

    def __init__(self, operation: str, address: str, error: grpc.RpcError):
        code = error.code()
        details = error.details()
        super().__init__(f"{operation} RPC to runtime {address} failed ({code}): {details}")


class GrpcRuntime:
    """Core's Runtime interface, implemented by calling the runtime process over gRPC."""

    def __init__(self, address: str) -> None:
        self.address = address
        self.channel = grpc.insecure_channel(address)
        self.stub = runtime_pb2_grpc.RuntimeStub(self.channel)

    def wait_until_reachable(self, timeout: float) -> None:
        """Wait up to timeout seconds for the runtime to accept connections, or raise TimeoutError."""
        try:
            grpc.channel_ready_future(self.channel).result(timeout=timeout)
        except grpc.FutureTimeoutError as error:
            raise TimeoutError(f"no runtime is listening on {self.address}") from error

    def load(self, model_file: str, first_unit: int, last_unit: int) -> None:
        """Read units first_unit to last_unit (inclusive) of the GGUF model_file into memory."""
        request = runtime_pb2.LoadRequest(
            file=model_file, first_unit=first_unit, last_unit=last_unit
        )
        self._call("Load", self.stub.Load, request, timeout=RUNTIME_LOAD_TIMEOUT)

    def set_neighbours(self, previous_address: str, next_address: str) -> None:
        """Set the Tensor I/O addresses ("IP:port") of the neighbouring nodes."""
        request = runtime_pb2.SetNeighboursRequest(
            previous_addr=previous_address, next_addr=next_address
        )
        self._call("SetNeighbours", self.stub.SetNeighbours, request)

    def start(self) -> None:
        """Start running the loaded partition on incoming requests."""
        self._call("Start", self.stub.Start, runtime_pb2.Empty(), timeout=RUNTIME_START_TIMEOUT)

    def stop(self) -> None:
        """Stop running the partition. It stays loaded."""
        self._call("Stop", self.stub.Stop, runtime_pb2.Empty())

    def unload(self) -> None:
        """Free the memory of the loaded partition."""
        self._call("Unload", self.stub.Unload, runtime_pb2.Empty())

    def metrics(self) -> Report:
        """Return the device's free GPU-accessible memory and token throughput."""
        response = self._call("Metrics", self.stub.Metrics, runtime_pb2.Empty())
        return Report(free_memory_bytes=response.free_memory_bytes, token_rate=response.token_rate)

    def close(self) -> None:
        """Close the connection to the runtime."""
        self.channel.close()

    def _call(
        self,
        operation: str,
        rpc: Callable[..., Any],
        request: object,
        timeout: float = RUNTIME_TIMEOUT,
    ) -> Any:
        """Make one RPC, waiting up to timeout seconds, and raise RuntimeRpcError if it fails."""
        try:
            return rpc(request, timeout=timeout)
        except grpc.RpcError as error:
            raise RuntimeRpcError(operation, self.address, error) from error
