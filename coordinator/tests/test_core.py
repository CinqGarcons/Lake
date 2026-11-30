"""
Tests for Core, with a fake runtime and a clock the test moves by hand.

These cover what the proof of concept relies on: joining a leader automatically, loading and
releasing a partition, rejecting other devices, and shutting down when the leader goes silent.
"""

from unittest.mock import Mock, call

import pytest

from lake.core import LEADER_TIMEOUT, Core
from lake.errors import Busy, LoadFailed, NotLeader
from lake.types import CoreStatus, MemberState

LEADER = "10.0.0.1:5555"
OTHER = "10.0.0.2:5555"


class Clock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


@pytest.fixture
def clock():
    """A clock starting at 0."""
    return Clock()


@pytest.fixture
def runtime():
    """A fake runtime that records its calls."""
    return Mock()


@pytest.fixture
def member(runtime, clock):
    """A node that joined LEADER's network automatically, as in the proof of concept."""
    node = Core(runtime, clock, auto_accept_invites=True)
    node.init("10.0.0.3:5555")
    node.receive_invite(LEADER)
    return node


def test_invite_joins_the_leader_automatically(member):
    """With auto_accept_invites, an invitation makes the node a member of the leader's network."""
    assert member.get_status() == CoreStatus(MemberState.MEMBER, LEADER, None, None)


def test_invite_from_another_leader_is_busy(member):
    """A node in one leader's network cannot be taken over by another leader."""
    with pytest.raises(Busy):
        member.receive_invite(OTHER)


def test_load_partition_runs_the_runtime(member, runtime):
    """
    Loading loads the assigned units, sets the neighbours, then starts the runtime.

    The neighbours are given as Core addresses, and the runtime gets their Tensor I/O addresses:
    the same host, at the Core port plus TENSOR_IO_PORT_OFFSET (20).
    """
    member.load_partition(LEADER, "m.gguf", 1, 13, "10.0.0.1:50051", "10.0.0.2:50052")

    assert runtime.mock_calls == [
        call.load("m.gguf", 1, 13),
        call.set_neighbours("10.0.0.1:50071", "10.0.0.2:50072"),
        call.start(),
    ]
    assert member.get_status() == CoreStatus(MemberState.LOADED, LEADER, 1, 13)


def test_load_failure_raises_load_failed(member, runtime):
    """A runtime error becomes LoadFailed and leaves the node a member with nothing loaded."""
    runtime.load.side_effect = RuntimeError("out of memory")

    with pytest.raises(LoadFailed):
        member.load_partition(LEADER, "m.gguf", 1, 13, OTHER, OTHER)

    assert member.get_status() == CoreStatus(MemberState.MEMBER, LEADER, None, None)


def test_only_the_leader_can_load_a_partition(member, runtime):
    """A device other than the node's leader cannot assign it a partition."""
    with pytest.raises(NotLeader):
        member.load_partition(OTHER, "m.gguf", 1, 13, OTHER, OTHER)

    runtime.load.assert_not_called()


def test_release_partition_stops_and_unloads(member, runtime):
    """Releasing frees the partition but keeps the node in the network."""
    member.load_partition(LEADER, "m.gguf", 1, 13, OTHER, OTHER)
    runtime.reset_mock()

    member.release_partition(LEADER)

    assert runtime.mock_calls == [call.stop(), call.unload()]
    assert member.get_status() == CoreStatus(MemberState.MEMBER, LEADER, None, None)


def test_leader_call_restarts_the_timeout(member, clock):
    """A call from the leader counts as the leader being alive."""
    clock.now = LEADER_TIMEOUT
    member.report_health(LEADER)
    clock.now += LEADER_TIMEOUT

    assert member.check_leader() is False


def test_long_load_does_not_count_against_the_timeout(member, runtime, clock):
    """A load longer than LEADER_TIMEOUT does not make the node leave right after it finishes."""

    def slow_load(*_args):
        clock.now += LEADER_TIMEOUT + 1

    runtime.load.side_effect = slow_load
    member.load_partition(LEADER, "m.gguf", 1, 13, OTHER, OTHER)

    assert member.check_leader() is False


def test_check_leader_shuts_down_after_timeout(member, runtime, clock):
    """No call from the leader for LEADER_TIMEOUT unloads the partition and leaves the network."""
    member.load_partition(LEADER, "m.gguf", 1, 13, OTHER, OTHER)
    clock.now = LEADER_TIMEOUT + 1

    assert member.check_leader() is True
    runtime.unload.assert_called_once()
    assert member.get_status() == CoreStatus(MemberState.IDLE, None, None, None)


def test_check_leader_leaves_even_if_runtime_fails_to_stop(member, runtime, clock):
    """A runtime error during shutdown is raised, but the node still unloads and goes idle."""
    member.load_partition(LEADER, "m.gguf", 1, 13, OTHER, OTHER)
    runtime.stop.side_effect = RuntimeError("runtime gone")
    clock.now = LEADER_TIMEOUT + 1

    with pytest.raises(RuntimeError):
        member.check_leader()

    runtime.unload.assert_called_once()
    assert member.get_status() == CoreStatus(MemberState.IDLE, None, None, None)
