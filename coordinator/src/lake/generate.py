"""Synchronous token generation against the leader's runtime."""

import logging
import sys
from collections.abc import Generator, Iterable
from queue import SimpleQueue

import grpc

from lake import runtime_pb2, runtime_pb2_grpc

logger = logging.getLogger(__name__)
_SHUTDOWN_TIMEOUT = 1.0


def generate_tokens(
    address: str,
    prompt_ids: Iterable[int],
    request_id: str,
    *,
    max_tokens: int,
    eos_token_id: int,
    temperature: float = 0.0,
    timeout: float = 60.0,
) -> Generator[int]:
    """
    Yield up to max_tokens from one Generate RPC with the given deadline.

    End the runtime request when iteration finishes or is closed early.
    """
    if max_tokens <= 0:
        return

    # gRPC consumes requests in a separate thread. None ends its request iterator.
    requests: SimpleQueue[runtime_pb2.GenerateRequest | None] = SimpleQueue()
    requests.put(
        runtime_pb2.GenerateRequest(
            request_id=request_id, token_ids=prompt_ids, temperature=temperature
        )
    )

    final_token = None
    with grpc.insecure_channel(address) as channel:
        stub = runtime_pb2_grpc.RuntimeStub(channel)
        responses = stub.Generate(iter(requests.get, None), timeout=timeout)
        try:
            for token_count, response in enumerate(responses, start=1):
                token_id = response.token_id
                if token_id == eos_token_id:
                    break
                if token_count == max_tokens:
                    # Close the stream before yielding the final token.
                    final_token = token_id
                    break
                yield token_id
                requests.put(
                    runtime_pb2.GenerateRequest(
                        request_id=request_id, token_ids=[token_id], temperature=temperature
                    )
                )
        finally:
            requests.put(None)
            active_exception = sys.exception()
            # Give the runtime time to observe the half-close before ending this request.
            try:
                error = responses.exception(timeout=_SHUTDOWN_TIMEOUT)
            except grpc.FutureTimeoutError:
                error = None
                responses.cancel()
            try:
                stub.EndRequest(
                    runtime_pb2.EndRequestRequest(request_id=request_id),
                    timeout=_SHUTDOWN_TIMEOUT,
                )
            except grpc.RpcError as end_error:
                if error is None and active_exception is None:
                    raise
                logger.warning("could not end runtime request %s: %s", request_id, end_error)

    if final_token is not None:
        yield final_token
    if error is not None:
        raise error
