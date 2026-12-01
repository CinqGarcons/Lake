"""The Coordinator module."""

import logging
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import closing
from uuid import uuid4

import grpc
from gguf import GGUFReader
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from lake.coordination_service import CoreClient, CoreRpcError
from lake.errors import (
    NotInitialised,
    NotLoaded,
    NoValidScheme,
    RequestFailed,
    Unconfirmed,
    UnknownDevice,
)
from lake.generate import generate_tokens
from lake.scheme import DEMO_SCHEME, check_scheme
from lake.types import ChatMessage, DeviceID, DevState, NetState, Report, Request, Scheme, Segment

logger = logging.getLogger(__name__)

_SMOLLM2_EOS = "<|im_end|>"
_SMOLLM2_SYSTEM_PROMPT = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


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


def _format_chat_prompt(messages: tuple[ChatMessage, ...]) -> str:
    """Render chat messages with the demo model's template."""
    return (
        "<|im_start|>system\n"
        f"{_SMOLLM2_SYSTEM_PROMPT}{_SMOLLM2_EOS}\n"
        + "".join(
            f"<|im_start|>{message.role}\n{message.content}{_SMOLLM2_EOS}\n" for message in messages
        )
        + "<|im_start|>assistant\n"
    )


class Coordinator:
    """The leader's view of its Lake network, and the entry point for inference requests."""

    def __init__(
        self,
        core_clients: Mapping[DeviceID, CoreClient] | None = None,
        layer_count_reader: Callable[[str], int] = gguf_layer_count,
        *,
        runtime_address: str | None = None,
        tokenizer: Tokenizer | None = None,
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
        self.runtime_address = runtime_address
        self.tokenizer = tokenizer
        self.request_lock = threading.Lock()
        self.last_response_tokens = 0
        """How many tokens the most recent serve_request generated, not counting the end token."""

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

    def load_model(self, file: str) -> None:
        """
        Load a GGUF model on the leader and optionally one follower using the demo scheme.

        Core receives 1-based inclusive partition units, with the embedding first
        and the head last.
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

        # Count the input embedding and output head as one unit each.
        total_units = layer_count + 2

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
            scheme = (Segment(self.current_device, 1, total_units),)
        else:
            demo_leader, demo_follower = DEMO_SCHEME
            scheme = (
                Segment(self.current_device, demo_leader.first, demo_leader.last),
                Segment(followers[0], demo_follower.first, demo_follower.last),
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
        failed_segment: Segment | None = None
        try:
            for index in range(len(scheme) - 1, -1, -1):
                segment = scheme[index]
                previous = scheme[index - 1].node
                next_ = scheme[(index + 1) % len(scheme)].node
                failed_segment = segment
                self.core_clients[segment.node].load_partition(
                    file, segment.first, segment.last, previous, next_
                )
                loaded.append(segment)
        except CoreRpcError as error:
            if failed_segment is None:
                raise
            self.device_dict[failed_segment.node] = DevState.FAILED
            for loaded_segment in (failed_segment, *reversed(loaded)):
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
            raise NoValidScheme(f"failed to load partition on {failed_segment.node}") from error

        self.file = file
        self.current_scheme = scheme
        self.network_state = NetState.IDLE

    def _require_initialised(self) -> None:
        if not self.initialised:
            raise NotInitialised

    def serve_request(self, x: Request) -> Generator[str]:
        """Generate a response to x, yielding decoded text as it becomes available."""
        self._require_initialised()
        with self.request_lock:
            if self.network_state != NetState.IDLE:
                raise NotLoaded
            runtime_address = self.runtime_address
            tokenizer = self.tokenizer
            if runtime_address is None or tokenizer is None:
                raise RuntimeError("serve_request requires a runtime address and tokenizer")
            self.network_state = NetState.GENERATING
            self.active += 1

        try:
            if not x.messages:
                raise ValueError("a request must contain at least one message")

            prompt_ids = tokenizer.encode(
                _format_chat_prompt(x.messages), add_special_tokens=False
            ).ids
            eos_token_id = tokenizer.token_to_id(_SMOLLM2_EOS)
            if eos_token_id is None:
                raise ValueError(f"tokenizer is missing SmolLM2 EOS {_SMOLLM2_EOS}")
            if not prompt_ids:
                raise ValueError("request messages produced no prompt tokens")

            tokens = generate_tokens(
                runtime_address,
                prompt_ids,
                uuid4().hex,
                max_tokens=x.max_tokens,
                eos_token_id=eos_token_id,
                temperature=x.temperature,
            )
            decoder = DecodeStream(skip_special_tokens=True)
            self.last_response_tokens = 0
            try:
                with closing(tokens):
                    for token in tokens:
                        self.last_response_tokens += 1
                        text = decoder.step(tokenizer, token)
                        if text:
                            yield text
            except grpc.RpcError as error:
                raise RequestFailed(f"runtime generation failed: {error}") from error
        finally:
            with self.request_lock:
                self.active -= 1
                if self.network_state == NetState.GENERATING:
                    self.network_state = NetState.IDLE

    # Remaining methods are considered beyond POC scope and have not yet been implemented.
    def monitor_network(self) -> None:
        """Query node health periodically."""
        raise NotImplementedError

    def unload_model(self) -> None:
        """Release every node's partition."""
        raise NotImplementedError
