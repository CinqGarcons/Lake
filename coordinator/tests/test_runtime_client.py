"""Tests for GrpcRuntime, the client Core uses to drive the runtime, against a fake runtime."""

import pytest

from lake.runtime_client import GrpcRuntime, RuntimeRpcError
from lake.types import Report


@pytest.fixture
def fake_runtime(start_fake_runtime):
    """A fake runtime served on a free loopback port."""
    return start_fake_runtime()


@pytest.fixture
def runtime(fake_runtime):
    """A GrpcRuntime connected to fake_runtime."""
    client = GrpcRuntime(fake_runtime.address)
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
