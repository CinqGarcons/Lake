"""The Coordinator module."""

import logging
from collections.abc import Callable, Iterator, Mapping

from gguf import GGUFReader

from lake.coordination_service import CoreClient, CoreRpcError
from lake.errors import NotInitialised, NoValidScheme, Unconfirmed, UnknownDevice
from lake.scheme import check_scheme
from lake.types import DeviceID, DevState, NetState, Report, Request, Scheme, Segment

logger = logging.getLogger(__name__)


def gguf_layer_count(file: str) -> int:
    """Read the transformer layer count from GGUF metadata."""
    reader = GGUFReader(file)
    field = reader.get_field("llama.block_count")
    if field is None:
        raise ValueError(f"{file!r} does not contain GGUF metadata llama.block_count")

    count = field.contents()
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"{file!r} has an invalid llama.block_count value")
    return count


def handoff_poc_partitions(
    file: str,
    p: Scheme,
    n: int,
    load_partition: Callable[[DeviceID, str, int, int, DeviceID, DeviceID], None],
) -> None:
    """
    Validate the full scheme, then call load_partition once per node in execution order.

    The callable takes the recipient ID followed by the arguments to Core.load_partition.
    The first node sends activations to the last, which feeds tokens back to the first,
    so each node's previous and next neighbours are the same peer.
    """
    check_scheme(p, n)
    first, last = p
    load_partition(first.node, file, first.first, first.last, last.node, last.node)
    load_partition(last.node, file, last.first, last.last, first.node, first.node)


class Coordinator:
    """The leader's view of its Lake network, and the entry point for inference requests."""

    def __init__(
        self,
        core_clients: Mapping[DeviceID, CoreClient] | None = None,
        layer_count_reader: Callable[[str], int] = gguf_layer_count,
    ) -> None:

        self.initialised = False
        self.current_device: DeviceID | None = None
        self.device_dict: dict[DeviceID, DevState] = {}
        self.rep: dict[DeviceID, Report] = {}
        self.last_seen: dict[DeviceID, float] = {}
        self.file: str | None = None
        self.current_scheme: Scheme = ()
        self.next_scheme: Scheme = ()
        self.network_state = NetState.UNLOADED
        self.active = 0
        self.core_clients = dict(core_clients or {})
        self.layer_count_reader = layer_count_reader

    def init(self, device: DeviceID) -> None:
        """Start as the leader device, with no model loaded."""
        self.initialised = True
        self.network_state = NetState.UNLOADED
        self.current_device = device
        self.device_dict = {device: DevState.CONFIRMED}

    def invite_devices(self, s: set[DeviceID]) -> None:
        """Invite the discovered devices in s."""

        self._require_initialised()
        assert self.current_device is not None

        selected = sorted(device for device in s if device != self.current_device)

        # Identify any new devices that are unknown to the coordinator
        unknown = set(selected).difference(self.core_clients)
        if unknown:
            raise UnknownDevice(f"no Core client configured for: {', '.join(sorted(unknown))}")

        # Attempt to add new device(s) to the network
        for device in selected:
            self.device_dict[device] = DevState.INVITED
            try:
                self.core_clients[device].receive_invite(self.current_device)
            except CoreRpcError as error:
                self.device_dict[device] = DevState.FAILED
                logger.warning("invitation to %s failed: %s", device, error)
            else:
                self.device_dict[device] = DevState.CONFIRMED

    def load_model(self, file: str, split: int | None = None) -> None:
        """
        Load a GGUF model on the leader and optionally one follower.

        For two nodes, split counts the leader's transformer blocks. Core receives
        1-based inclusive partition units, with the embedding first and the head last.
        """

        # Ensure that model and accompanying data are acceptable
        self._require_initialised()
        assert self.current_device is not None

        if DevState.INVITED in self.device_dict.values():
            raise Unconfirmed

        self.network_state = NetState.ALLOCATING
        try:
            layer_count = self.layer_count_reader(file)
        except (OSError, ValueError) as error:
            self.network_state = NetState.INSUFFICIENT
            raise NoValidScheme(f"could not read layer count from {file!r}") from error

        if layer_count < 1:
            self.network_state = NetState.INSUFFICIENT
            raise NoValidScheme("the model must contain at least one layer")

        followers = sorted(
            device
            for device, state in self.device_dict.items()
            if device != self.current_device and state == DevState.CONFIRMED
        )
        if len(followers) > 1:
            self.network_state = NetState.INSUFFICIENT
            # Temporary error for POC (only 2 devices)
            raise NoValidScheme("the POC split supports only the leader and one follower")

        if not followers:
            if split is not None:
                self.network_state = NetState.INSUFFICIENT
                raise NoValidScheme("--split requires one confirmed follower")
            # Preserve the existing single-node load's zero-based block bounds.
            scheme = (Segment(self.current_device, 0, layer_count - 1),)
        else:
            if split is None or not 1 <= split < layer_count:
                self.network_state = NetState.INSUFFICIENT
                raise NoValidScheme(f"split must be between 1 and {layer_count - 1} for this model")
            leader_last = split + 1
            total_units = layer_count + 2
            scheme = (
                Segment(self.current_device, 1, leader_last),
                Segment(followers[0], leader_last + 1, total_units),
            )
            try:
                check_scheme(scheme, total_units)
            except NoValidScheme:
                self.network_state = NetState.INSUFFICIENT
                raise

        missing_clients = {segment.node for segment in scheme}.difference(self.core_clients)
        if missing_clients:
            self.network_state = NetState.INSUFFICIENT
            raise UnknownDevice(
                f"no Core client configured for: {', '.join(sorted(missing_clients))}"
            )

        # Define which layers of the model (scheme) will exist on each node.
        self.next_scheme = scheme
        loaded: list[Segment] = []
        try:
            for index in range(len(scheme) - 1, -1, -1):
                segment = scheme[index]
                previous = scheme[index - 1].node
                next_ = scheme[(index + 1) % len(scheme)].node
                self.core_clients[segment.node].load_partition(
                    file, segment.first, segment.last, previous, next_
                )
                loaded.append(segment)
        except CoreRpcError as error:
            self.device_dict[segment.node] = DevState.FAILED
            for loaded_segment in (segment, *reversed(loaded)):
                try:
                    self.core_clients[loaded_segment.node].release_partition()
                except CoreRpcError as release_error:
                    self.device_dict[loaded_segment.node] = DevState.FAILED
                    logger.warning(
                        "could not roll back partition on %s: %s",
                        loaded_segment.node,
                        release_error,
                    )
            self.network_state = NetState.INSUFFICIENT
            raise NoValidScheme(f"failed to load partition on {segment.node}") from error

        self.file = file
        self.current_scheme = scheme
        self.network_state = NetState.IDLE

    def _require_initialised(self) -> None:
        if not self.initialised:
            raise NotInitialised

    # Remaining methods are considered beyond POC scope and have not yet been implemented.
    def monitor_network(self) -> None:
        """Query every node's health each HEALTH_INTERVAL."""
        raise NotImplementedError

    def serve_request(self, x: Request) -> Iterator[str]:
        """Generate a response to x, yielding each token's text."""
        raise NotImplementedError

    def unload_model(self) -> None:
        """Release every node's partition."""
        raise NotImplementedError
