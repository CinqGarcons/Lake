"""Exercise the Coordinator's Generate stream over localhost gRPC."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import grpc
import pytest

from lake import runtime_pb2, runtime_pb2_grpc
from lake.generate import generate_tokens

EOS = 2
TIMEOUT = 3.0


class _FakeRuntime(runtime_pb2_grpc.RuntimeServicer):
    """Return one token per input and record how the request stream ends."""

    def __init__(self):
        self.tokens = (21, EOS)
        self.abort = False
        self.requests = []
        self.ended_requests = []
        self.half_closed = False
        self.finished = Event()

    def EndRequest(self, request, context):
        """Record that the Coordinator ended a request."""
        self.ended_requests.append(request.request_id)
        return runtime_pb2.Empty()

    def Generate(self, request_iterator, context):
        """Capture the prompt and feedback before sending each response."""
        try:
            for token in self.tokens:
                request = next(request_iterator)
                self.requests.append(request)
                if self.abort:
                    context.abort(grpc.StatusCode.UNAVAILABLE, "runtime stopped")
                yield runtime_pb2.GenerateResponse(request_id=request.request_id, token_id=token)
            self.requests.extend(request_iterator)
            self.half_closed = context.is_active()
        finally:
            self.finished.set()


@pytest.fixture
def runtime():
    """Start a runtime on an ephemeral localhost port."""
    service = _FakeRuntime()
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        runtime_pb2_grpc.add_RuntimeServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            yield service, f"127.0.0.1:{port}"
        finally:
            assert server.stop(grace=0).wait(TIMEOUT)


@pytest.mark.parametrize(
    ("runtime_tokens", "max_tokens", "temperature", "expected"),
    [((21, EOS), 5, 0.0, [21]), ((21, 22), 2, 0.7, [21, 22])],
    ids=["eos", "cap"],
)
def test_generate_half_closes_after_eos_or_cap(
    runtime, runtime_tokens, max_tokens, temperature, expected
):
    """Only the prompt and feedback needed to reach EOS or the cap reach the server."""
    service, address = runtime
    service.tokens = runtime_tokens
    tokens = generate_tokens(
        address,
        [10, 11],
        "r1",
        max_tokens=max_tokens,
        eos_token_id=EOS,
        temperature=temperature,
        timeout=TIMEOUT,
    )
    assert list(tokens) == expected

    assert service.finished.wait(TIMEOUT)
    assert service.half_closed
    assert service.requests == [
        runtime_pb2.GenerateRequest(request_id="r1", token_ids=[10, 11], temperature=temperature),
        runtime_pb2.GenerateRequest(request_id="r1", token_ids=[21], temperature=temperature),
    ]
    assert service.ended_requests == ["r1"]


def test_generate_closes_when_consumer_stops(runtime):
    """Closing a partly consumed stream releases the server without sending feedback."""
    service, address = runtime
    service.tokens = (21,)
    with closing(
        generate_tokens(address, [10, 11], "r1", max_tokens=5, eos_token_id=EOS, timeout=10.0)
    ) as tokens:
        assert next(tokens) == 21

    assert service.finished.wait(TIMEOUT)
    assert service.requests == [
        runtime_pb2.GenerateRequest(request_id="r1", token_ids=[10, 11], temperature=0),
    ]
    assert service.ended_requests == ["r1"]


def test_generate_propagates_transport_failure(runtime):
    """Surface a gRPC failure to the caller."""
    service, address = runtime
    service.abort = True
    tokens = generate_tokens(
        address, [10, 11], "r1", max_tokens=5, eos_token_id=EOS, timeout=TIMEOUT
    )
    with pytest.raises(grpc.RpcError) as exc:
        next(tokens)

    assert exc.value.code() == grpc.StatusCode.UNAVAILABLE
    assert service.finished.wait(TIMEOUT)
    assert service.ended_requests == ["r1"]
