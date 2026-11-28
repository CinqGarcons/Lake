"""The Coordinator module."""
import logging
from collections.abc import Callable, Iterator, Mapping

from gguf import GGUFReader

from lake.coordination import CoreClient, CoreRpcError
from lake.errors import NotInitialised, NoValidScheme, Unconfirmed, UnknownDevice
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


class Coordinator:
    """The leader's view of its Lake network, and the entry point for inference requests."""

    def __init__(
        self,
        core_clients: Mapping[DeviceID, CoreClient] | None = None,
        layer_count_reader: Callable[[str], int] = gguf_layer_count,
    ) -> None:
        self.initialised = False
        self.self: DeviceID | None = None
        self.dev: dict[DeviceID, DevState] = {}
        self.rep: dict[DeviceID, Report] = {}
        self.last_seen: dict[DeviceID, float] = {}
        self.file: str | None = None
        self.p: Scheme = ()
        self.p_next: Scheme = ()
        self.q = NetState.UNLOADED
        self.active = 0
        self.core_clients = dict(core_clients or {})
        self.layer_count_reader = layer_count_reader

    def init(self, device: DeviceID) -> None:
        """Start as the leader device, with no model loaded."""
        self.initialised = True
        self.q = NetState.UNLOADED
        self.self = device
        self.dev = {device: DevState.CONFIRMED}

    def invite_devices(self, s: set[DeviceID]) -> None:
        """Invite the discovered devices in s."""
        self._require_initialised()
        assert self.self is not None

        selected = sorted(device for device in s if device != self.self)
        unknown = set(selected).difference(self.core_clients)
        if unknown:
            raise UnknownDevice(f"no Core client configured for: {', '.join(sorted(unknown))}")

        for device in tuple(self.dev):
            if device != self.self and device not in selected:
                del self.dev[device]
                self.rep.pop(device, None)
                self.last_seen.pop(device, None)

        for device in selected:
            self.dev[device] = DevState.DISCOVERED

        for device in selected:
            self.dev[device] = DevState.INVITED
            try:
                self.core_clients[device].receive_invite(self.self)
            except CoreRpcError as error:
                self.dev[device] = DevState.FAILED
                logger.warning("invitation to %s failed: %s", device, error)
            else:
                self.dev[device] = DevState.CONFIRMED

    def load_model(self, file: str, split: int | None = None) -> None:
        """
        Load a GGUF model across the leader and, optionally, one follower.

        For a two-node POC, split is the number of initial layers assigned to the
        leader. The follower receives all remaining layers.
        """
        self._require_initialised()
        assert self.self is not None

        if DevState.INVITED in self.dev.values():
            raise Unconfirmed

        self.q = NetState.ALLOCATING
        try:
            layer_count = self.layer_count_reader(file)
        except (OSError, ValueError) as error:
            self.q = NetState.INSUFFICIENT
            raise NoValidScheme(f"could not read layer count from {file!r}") from error

        if layer_count < 1:
            self.q = NetState.INSUFFICIENT
            raise NoValidScheme("the model must contain at least one layer")

        followers = sorted(
            device
            for device, state in self.dev.items()
            if device != self.self and state == DevState.CONFIRMED
        )
        if len(followers) > 1:
            self.q = NetState.INSUFFICIENT
            raise NoValidScheme("the POC split supports only the leader and one follower")

        if not followers:
            if split is not None:
                self.q = NetState.INSUFFICIENT
                raise NoValidScheme("--split requires one confirmed follower")
            scheme = (Segment(self.self, 0, layer_count - 1),)
        else:
            if split is None or not 1 <= split < layer_count:
                self.q = NetState.INSUFFICIENT
                raise NoValidScheme(f"split must be between 1 and {layer_count - 1} for this model")
            follower = followers[0]
            scheme = (
                Segment(self.self, 0, split - 1),
                Segment(follower, split, layer_count - 1),
            )

        missing_clients = {segment.node for segment in scheme}.difference(self.core_clients)
        if missing_clients:
            self.q = NetState.INSUFFICIENT
            raise UnknownDevice(
                f"no Core client configured for: {', '.join(sorted(missing_clients))}"
            )

        self.p_next = scheme
        loaded: list[Segment] = []
        try:
            for index in range(len(scheme) - 1, -1, -1):
                segment = scheme[index]
                previous = scheme[index - 1].node if index > 0 else ""
                next_ = scheme[index + 1].node if index + 1 < len(scheme) else ""
                self.core_clients[segment.node].load_partition(
                    file, segment.first, segment.last, previous, next_
                )
                loaded.append(segment)
        except CoreRpcError as error:
            self.dev[segment.node] = DevState.FAILED
            for loaded_segment in (segment, *reversed(loaded)):
                try:
                    self.core_clients[loaded_segment.node].release_partition()
                except CoreRpcError as release_error:
                    self.dev[loaded_segment.node] = DevState.FAILED
                    logger.warning(
                        "could not roll back partition on %s: %s",
                        loaded_segment.node,
                        release_error,
                    )
            self.q = NetState.INSUFFICIENT
            raise NoValidScheme(f"failed to load partition on {segment.node}") from error

        self.file = file
        self.p = scheme
        self.q = NetState.IDLE

    def _require_initialised(self) -> None:
        if not self.initialised:
            raise NotInitialised

    def monitor_network(self) -> None:
        """Query every node's health each HEALTH_INTERVAL."""
        raise NotImplementedError

    def serve_request(self, x: Request) -> Iterator[str]:
        """Generate a response to x, yielding each token's text."""
        raise NotImplementedError

    def unload_model(self) -> None:
        """Release every node's partition."""
        raise NotImplementedError
