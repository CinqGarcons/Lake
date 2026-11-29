"""Tests for coordinator lifecycle, invitations, and model allocation."""

from unittest.mock import Mock, call

import grpc
import pytest

from lake.coordination_service import CoreRpcError
from lake.coordinator import Coordinator, gguf_layer_count, handoff_poc_partitions
from lake.errors import NotInitialised, NoValidScheme, Unconfirmed, UnknownDevice
from lake.types import DevState, NetState, Report, Segment


class FakeRpcError(grpc.RpcError):
    """Unavailable RPC error for transport-failure tests."""

    def code(self):
        """Return the simulated gRPC status."""
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        """Return the simulated failure details."""
        return "node unavailable"


class FakeCore:
    """Fake Core client that records coordinator requests."""

    def __init__(self, device, calls, *, fail_invite=False, fail_load=False):
        self.device = device
        self.calls = calls
        self.fail_invite = fail_invite
        self.fail_load = fail_load

    def receive_invite(self, leader):
        """Record an invitation and optionally fail it."""
        self.calls.append((self.device, "invite", leader))
        if self.fail_invite:
            raise CoreRpcError("ReceiveInvite", self.device, FakeRpcError())

    def load_partition(self, file, first, last, previous, next_):
        """Record a partition load and optionally fail it."""
        self.calls.append((self.device, "load", file, first, last, previous, next_))
        if self.fail_load:
            raise CoreRpcError("LoadPartition", self.device, FakeRpcError())

    def release_partition(self):
        """Record partition release."""
        self.calls.append((self.device, "release"))

    def report_health(self):
        """Return a sample health report."""
        return Report(mem=1024, rate=1.5)


def build_coordinator(*, fail_leader_load=False, fail_follower_invite=False, layer_count=40):
    """Construct a coordinator and fake Core clients."""
    calls = []
    clients = {
        "leader": FakeCore("leader", calls, fail_load=fail_leader_load),
        "follower": FakeCore("follower", calls, fail_invite=fail_follower_invite),
    }
    coordinator = Coordinator(clients, layer_count_reader=lambda _: layer_count)
    return coordinator, calls


def test_init_sets_leader_confirmed_and_model_unloaded():
    """Initialization sets leader membership and the unloaded state."""
    coordinator = Coordinator()

    coordinator.init("leader")

    assert coordinator.initialised
    assert coordinator.current_device == "leader"
    assert coordinator.network_state == NetState.UNLOADED
    assert coordinator.device_dict == {"leader": DevState.CONFIRMED}


def test_invite_devices_confirms_successful_core_rpc():
    """A successful invitation RPC confirms the follower."""
    coordinator, calls = build_coordinator()
    coordinator.init("leader")

    coordinator.invite_devices({"follower"})

    assert coordinator.device_dict["follower"] == DevState.CONFIRMED
    assert ("follower", "invite", "leader") in calls


def test_invite_devices_marks_rpc_failure_failed():
    """A failed invitation RPC marks the follower failed."""
    coordinator, _ = build_coordinator(fail_follower_invite=True)
    coordinator.init("leader")

    coordinator.invite_devices({"follower"})

    assert coordinator.device_dict["follower"] == DevState.FAILED


def test_invite_devices_removes_followers_not_selected():
    """Only devices selected in the latest invitation are eligible for loading."""
    coordinator, _ = build_coordinator()
    coordinator.init("leader")
    coordinator.invite_devices({"follower"})

    coordinator.invite_devices(set())

    assert coordinator.device_dict == {"leader": DevState.CONFIRMED, "follower": DevState.CONFIRMED}


def test_invite_devices_requires_initialization_and_configured_client():
    """Invitations require initialization and a configured Core client."""
    coordinator = Coordinator()

    with pytest.raises(NotInitialised):
        coordinator.invite_devices({"follower"})

    coordinator.init("leader")
    with pytest.raises(UnknownDevice):
        coordinator.invite_devices({"follower"})


def test_load_model_requires_invitation_responses():
    """Model loading waits until no invitations are pending."""
    coordinator, _ = build_coordinator()
    coordinator.init("leader")
    coordinator.device_dict["follower"] = DevState.INVITED

    with pytest.raises(Unconfirmed):
        coordinator.load_model("model.gguf", split=16)


@pytest.mark.parametrize(
    ("split", "leader_last", "follower_first"), [(1, 2, 3), (16, 17, 18), (39, 40, 41)]
)
def test_load_model_loads_follower_before_leader_and_commits_scheme(
    split, leader_last, follower_first
):
    """Partitions load downstream-first and the scheme commits on success."""
    coordinator, calls = build_coordinator()
    coordinator.init("leader")
    coordinator.invite_devices({"follower"})

    coordinator.load_model("model.gguf", split=split)

    assert [call for call in calls if call[1] == "load"] == [
        ("follower", "load", "model.gguf", follower_first, 42, "leader", "leader"),
        ("leader", "load", "model.gguf", 1, leader_last, "follower", "follower"),
    ]
    assert coordinator.current_scheme == (
        Segment("leader", 1, leader_last),
        Segment("follower", follower_first, 42),
    )
    assert coordinator.network_state == NetState.IDLE
    assert coordinator.file == "model.gguf"


@pytest.mark.parametrize(("layer_count", "last_unit"), [(40, 42), (22, 24)])
def test_load_model_assigns_all_units_to_single_node(layer_count, last_unit):
    """A standalone leader receives all units and is its own previous and next neighbour."""
    coordinator, calls = build_coordinator(layer_count=layer_count)
    coordinator.init("leader")

    coordinator.load_model("model.gguf")

    assert calls == [("leader", "load", "model.gguf", 1, last_unit, "leader", "leader")]
    assert coordinator.current_scheme == (Segment("leader", 1, last_unit),)
    assert coordinator.network_state == NetState.IDLE


def test_load_model_rolls_back_downstream_partition_when_leader_fails():
    """A failed upstream load releases downstream partitions already loaded."""
    coordinator, calls = build_coordinator(fail_leader_load=True)
    coordinator.init("leader")
    coordinator.invite_devices({"follower"})

    with pytest.raises(NoValidScheme):
        coordinator.load_model("model.gguf", split=16)

    assert calls[1:] == [
        ("follower", "load", "model.gguf", 18, 42, "leader", "leader"),
        ("leader", "load", "model.gguf", 1, 17, "follower", "follower"),
        ("leader", "release"),
        ("follower", "release"),
    ]
    assert coordinator.device_dict["leader"] == DevState.FAILED
    assert coordinator.network_state == NetState.INSUFFICIENT
    assert coordinator.current_scheme == ()


@pytest.mark.parametrize("split", [None, -1, 0, 40, 41])
def test_load_model_rejects_split_outside_layer_range(split):
    """A cut point must leave at least one layer on both nodes."""
    coordinator, calls = build_coordinator()
    coordinator.init("leader")
    coordinator.invite_devices({"follower"})

    with pytest.raises(NoValidScheme):
        coordinator.load_model("model.gguf", split=split)

    assert calls == [("follower", "invite", "leader")]
    assert coordinator.next_scheme == ()
    assert coordinator.network_state == NetState.INSUFFICIENT


def test_gguf_layer_count_reads_expected_metadata(monkeypatch):
    """The layer-count reader uses llama.block_count metadata."""

    class Field:
        def contents(self):
            return 40

    class Reader:
        def __init__(self, file):
            assert file == "model.gguf"

        def get_field(self, key):
            assert key == "llama.block_count"
            return Field()

    monkeypatch.setattr("lake.coordinator.GGUFReader", Reader)

    assert gguf_layer_count("model.gguf") == 40


def test_handoff_loads_each_nodes_own_partition():
    """Send each recipient its inclusive range and the other node as both neighbours."""
    file = "models/demo.gguf"
    scheme = (Segment("node-b", 1, 3), Segment("node-a", 4, 10))
    load_partition = Mock()

    handoff_poc_partitions(file, scheme, 10, load_partition)

    assert load_partition.call_args_list == [
        call("node-b", file, 1, 3, "node-a", "node-a"),
        call("node-a", file, 4, 10, "node-b", "node-b"),
    ]


def test_handoff_rejects_invalid_scheme_before_loading():
    """A gap in the second segment prevents even the first node from receiving a call."""
    scheme = (Segment("node-b", 1, 3), Segment("node-a", 5, 10))
    load_partition = Mock()

    with pytest.raises(NoValidScheme):
        handoff_poc_partitions("models/demo.gguf", scheme, 10, load_partition)

    load_partition.assert_not_called()
