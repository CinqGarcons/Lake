"""
The Core module: the part of Lake that runs on every node.

A Lake network is a set of devices that together run one model. One device, the leader, also
runs the Coordinator, which decides which device runs which part of the model. Every device,
the leader included, runs Core, which:

- answers the leader's discovery scans and invitations,
- loads the part of the model (the partition) the leader assigns it,
- reports its health to the leader, and
- shuts itself down if the leader stops talking to it.

A node moves through these member states (see MemberState):

    IDLE --receive_invite--> INVITED --answer_invite(True)--> MEMBER --load_partition--> LOADED
     ^                          |                               ^                          |
     +---answer_invite(False)---+                               +----release_partition-----+

A node created with auto_accept_invites=True, as in the proof of concept, skips INVITED and
joins as a MEMBER as soon as a leader invites it. The leader's own Core is invited by its
Coordinator in the same way.

From any state other than IDLE, check_leader returns the node to IDLE if the leader has not
called it for LEADER_TIMEOUT seconds.

Who calls what:
- The leader's Coordinator calls answer_scan, receive_invite, load_partition,
  release_partition and report_health over the network.
- The Lake Client on this device calls answer_invite with the owner's answer, and get_status.
- The node's main loop calls check_leader periodically.

Core does not run the model itself. It drives the node's runtime (the Inference Engine), which
loads the partition, exchanges tensors with the neighbouring nodes, and measures health.
"""

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Protocol

from lake.errors import Busy, LoadFailed, NoInvitation, NotInitialised, NotLeader
from lake.types import CoreStatus, DeviceID, MemberState, Report

LEADER_TIMEOUT = 30.0
"""Seconds without a call from the leader after which a node assumes the leader has failed."""

TENSOR_IO_PORT_OFFSET = 20
"""
How far a node's Tensor I/O port is above its Core port, on the same host.

The leader only knows each node's Core address (its device ID), but the runtimes exchange tensors
over Tensor I/O, which listens on a different port. For the proof of concept, every node's runtime
is started with its Tensor I/O on its Core port plus this offset, so Core can work the address out:
Core 127.0.0.1:50052 means Tensor I/O 127.0.0.1:50072.
"""


def tensor_io_address(device_id: DeviceID) -> str:
    """Return the Tensor I/O address of the node whose Core listens on device_id ("IP:port")."""
    host, port = device_id.rsplit(":", 1)
    return f"{host}:{int(port) + TENSOR_IO_PORT_OFFSET}"


class Runtime(Protocol):
    """
    The node's Inference Engine, as Core sees it.

    The real runtime is a separate Rust process reached over gRPC. Tests pass a fake instead.
    A partition is a range of partition units: unit 1 is the token embedding, the last unit is
    the output head, and the units in between are the model's transformer layers.
    """

    def load(self, model_file: str, first_unit: int, last_unit: int) -> None:
        """Read units first_unit to last_unit (inclusive) of the GGUF model_file into memory."""

    def set_neighbours(self, previous_address: str, next_address: str) -> None:
        """
        Set the Tensor I/O addresses ("IP:port") of the neighbouring nodes.

        previous_address sends this node its input, and next_address receives its output.
        """

    def start(self) -> None:
        """Start running the loaded partition on incoming requests."""

    def stop(self) -> None:
        """Stop running the partition. It stays loaded."""

    def unload(self) -> None:
        """Free the memory of the loaded partition."""

    def metrics(self) -> Report:
        """Return the device's free GPU-accessible memory and token throughput."""
        ...


class Core:
    """
    One node's membership in a Lake network, its partition, and its health.

    Every public method holds self.lock, so the network server may call them from several
    threads at once. Every method other than init raises NotInitialised until init is called.

    Methods only the leader may call take the calling device as their first argument, caller,
    and raise NotLeader if it is not this node's leader. Each such call also counts as the
    leader being alive for check_leader.
    """

    def __init__(
        self,
        runtime: Runtime,
        clock: Callable[[], float] = time.monotonic,
        auto_accept_invites: bool = False,
    ):
        """
        Create a node that drives runtime. clock returns the time in seconds.

        If auto_accept_invites is True, the node joins any leader that invites it without asking
        its owner. The proof of concept runs this way, since it has no Lake Client to ask with.
        """
        self.runtime = runtime
        self.clock = clock
        self.auto_accept_invites = auto_accept_invites
        self.lock = threading.Lock()
        self.initialised = False
        self.device_id: DeviceID | None = None
        """This node's own device ID."""
        self.member_state = MemberState.IDLE
        """Where this node is in joining a Lake network and loading a partition."""
        self.leader: DeviceID | None = None
        """The leader that invited this node. None while IDLE."""
        self.model_file: str | None = None
        """The GGUF file the loaded partition was read from. None unless LOADED."""
        self.first_unit: int | None = None
        """The first partition unit loaded. None unless LOADED."""
        self.last_unit: int | None = None
        """The last partition unit loaded. None unless LOADED."""
        self.previous_node: DeviceID | None = None
        """The node that sends this node its input. None unless LOADED."""
        self.next_node: DeviceID | None = None
        """The node this node sends its output to. None unless LOADED."""
        self.last_leader_query: float | None = None
        """When the leader last called this node, by self.clock. None while IDLE."""

    def init(self, device_id: DeviceID) -> None:
        """Start as the node device_id, in no Lake network and with no partition."""
        with self.lock:
            self.device_id = device_id
            self.member_state = MemberState.IDLE
            self.leader = self.last_leader_query = None
            self.initialised = True

    def answer_scan(self, scanner: DeviceID) -> DeviceID:
        """Answer a discovery scan from the device scanner with this node's device ID."""
        with self.lock:
            return self._require_initialised()

    def receive_invite(self, inviter: DeviceID) -> None:
        """
        Record an invitation from inviter to join its Lake network.

        An IDLE node becomes INVITED and waits for its owner to answer (answer_invite), or
        becomes a MEMBER straight away if auto_accept_invites is set. A node already invited by or in the network of inviter stays as it is, so a leader
        rebuilding its network does not need the owner to confirm again.
        Raises Busy if the node belongs to a different leader.
        """
        with self.lock:
            self._require_initialised()
            if self.member_state != MemberState.IDLE and self.leader != inviter:
                raise Busy(f"already in a Lake network led by {self.leader}")
            if self.member_state == MemberState.IDLE:
                self.leader = inviter
                if self.auto_accept_invites:
                    self.member_state = MemberState.MEMBER
                else:
                    self.member_state = MemberState.INVITED
            self.last_leader_query = self.clock()

    def answer_invite(self, accepted: bool) -> None:
        """
        Accept or decline the waiting invitation, as the device's owner chose.

        Accepting makes the node a MEMBER of the inviter's network. Declining returns it to IDLE.
        Raises NoInvitation if the node is not INVITED.
        """
        with self.lock:
            self._require_initialised()
            if self.member_state != MemberState.INVITED:
                raise NoInvitation
            if accepted:
                self.member_state = MemberState.MEMBER
                self.last_leader_query = self.clock()
            else:
                self._leave_network()

    def load_partition(
        self,
        caller: DeviceID,
        model_file: str,
        first_unit: int,
        last_unit: int,
        previous_node: DeviceID,
        next_node: DeviceID,
    ) -> None:
        """
        Load and start units first_unit to last_unit of model_file, as the leader assigned.

        previous_node sends this node its input, and next_node receives its output. Any
        partition already running is unloaded first. Returns once the partition is running.
        Raises LoadFailed, leaving the node a MEMBER with nothing loaded, if the runtime fails.
        """
        with self.lock:
            self._require_leader(caller)
            self._unload_partition()
            try:
                self.runtime.load(model_file, first_unit, last_unit)
                self.runtime.set_neighbours(
                    tensor_io_address(previous_node), tensor_io_address(next_node)
                )
                self.runtime.start()
            except Exception as error:
                # Free whatever was loaded before the failure. A second error here would only
                # hide the first, which is the one the leader needs.
                with contextlib.suppress(Exception):
                    self.runtime.unload()
                raise LoadFailed(str(error)) from error
            finally:
                self.last_leader_query = self.clock()
            self.member_state = MemberState.LOADED
            self.model_file = model_file
            self.first_unit = first_unit
            self.last_unit = last_unit
            self.previous_node = previous_node
            self.next_node = next_node

    def release_partition(self, caller: DeviceID) -> None:
        """Stop and unload this node's partition. The node stays a MEMBER of the network."""
        with self.lock:
            self._require_leader(caller)
            self._unload_partition()

    def report_health(self, caller: DeviceID) -> Report:
        """Return the node's free memory and token throughput to the leader."""
        with self.lock:
            self._require_leader(caller)
            return self.runtime.metrics()

    def check_leader(self) -> bool:
        """
        Leave the network if the leader has not called this node for LEADER_TIMEOUT seconds.

        Lake cannot elect a new leader, so a node whose leader has failed unloads its
        partition and returns to IDLE. Returns True if it did, so the caller can shut down.
        """
        with self.lock:
            self._require_initialised()
            if self.member_state == MemberState.IDLE or self.last_leader_query is None:
                return False
            if self.clock() - self.last_leader_query <= LEADER_TIMEOUT:
                return False
            self._leave_network()
            return True

    def get_status(self) -> CoreStatus:
        """Return the node's member state, its leader and the partition units it holds."""
        with self.lock:
            self._require_initialised()
            return CoreStatus(self.member_state, self.leader, self.first_unit, self.last_unit)

    def _require_initialised(self) -> DeviceID:
        """Raise NotInitialised before init, and return this node's device ID after it."""
        if not self.initialised or self.device_id is None:
            raise NotInitialised
        return self.device_id

    def _require_leader(self, caller: DeviceID) -> None:
        """
        Raise NotLeader unless caller is the leader of a network this node has joined.

        A successful check records the call as proof that the leader is alive.
        """
        self._require_initialised()
        joined = self.member_state in (MemberState.MEMBER, MemberState.LOADED)
        if not joined or caller != self.leader:
            raise NotLeader(caller)
        self.last_leader_query = self.clock()

    def _unload_partition(self) -> None:
        """
        Stop and unload the running partition, if any, and keep the node's membership.

        The partition is forgotten before the runtime is called, so a runtime error still
        leaves Core consistent. The error is then raised to the caller.
        """
        was_loaded = self.member_state == MemberState.LOADED
        if was_loaded:
            self.member_state = MemberState.MEMBER
        self.model_file = self.first_unit = self.last_unit = None
        self.previous_node = self.next_node = None
        if was_loaded:
            try:
                self.runtime.stop()
            finally:
                # Unload even if stop failed, so the partition's memory is freed.
                self.runtime.unload()

    def _leave_network(self) -> None:
        """Unload any partition, forget the leader, and return to IDLE even if unloading fails."""
        try:
            self._unload_partition()
        finally:
            self.member_state = MemberState.IDLE
            self.leader = self.last_leader_query = None
