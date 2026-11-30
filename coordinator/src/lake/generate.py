"""Synchronous token generation against the leader's runtime."""

from collections.abc import Generator, Iterable
from queue import SimpleQueue

import grpc

from lake import runtime_pb2, runtime_pb2_grpc

_SHUTDOWN_TIMEOUT = 1.0


def generate_tokens(
    address: str,
    prompt_ids: Iterable[int],
    request_id: str,
    *,
    max_tokens: int,
    eos_token_id: int,
    timeout: float = 60.0,
) -> Generator[int]:
    """
    Yield up to max_tokens from one Generate RPC with the given deadline.

    Close the generator explicitly if stopping iteration early.
    """
    if max_tokens <= 0:
        return

    # gRPC consumes requests in a separate thread. None ends its request iterator.
    requests: SimpleQueue[runtime_pb2.GenerateRequest | None] = SimpleQueue()
    requests.put(
        runtime_pb2.GenerateRequest(request_id=request_id, token_ids=prompt_ids, temperature=0)
    )

    final_token = None
    with grpc.insecure_channel(address) as channel:
        responses = runtime_pb2_grpc.RuntimeStub(channel).Generate(
            iter(requests.get, None), timeout=timeout
        )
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
                        request_id=request_id, token_ids=[token_id], temperature=0
                    )
                )
        finally:
            requests.put(None)

        # Give the runtime time to observe the half-close and return its status.
        # Closing the channel cancels the call if it is still active.
        try:
            error = responses.exception(timeout=_SHUTDOWN_TIMEOUT)
        except grpc.FutureTimeoutError:
            error = None

    if final_token is not None:
        yield final_token
    if error is not None:
        raise error
