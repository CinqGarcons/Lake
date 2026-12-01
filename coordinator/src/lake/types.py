"""Types shared by Core and the Coordinator, as defined in the MIS."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

type DeviceID = str


@dataclass(frozen=True)
class Report:
    """Free GPU-accessible memory in bytes, and token throughput in tokens per second."""

    free_memory_bytes: int
    token_rate: float


class MemberState(StrEnum):
    """Whether a node has no Lake network, an invitation, a network, or a partition."""

    IDLE = "idle"
    INVITED = "invited"
    MEMBER = "member"
    LOADED = "loaded"


@dataclass(frozen=True)
class CoreStatus:
    """A node's membership, its leader, and the first and last partition units it holds."""

    member_state: MemberState
    leader: DeviceID | None
    first_unit: int | None
    last_unit: int | None


class DevState(StrEnum):
    """How far a device has got in joining the leader's Lake network."""

    DISCOVERED = "discovered"
    INVITED = "invited"
    DECLINED = "declined"
    CONFIRMED = "confirmed"
    FAILED = "failed"


class NetState(StrEnum):
    """The states of the allocation state machine in SRS S.9.3."""

    UNLOADED = "U"
    ALLOCATING = "A"
    IDLE = "I"
    GENERATING = "G"
    RECOVERING = "R"
    INSUFFICIENT = "X"


@dataclass(frozen=True)
class Segment:
    """A node and the first and last partition units it holds (1-based, inclusive)."""

    node: DeviceID
    first: int
    last: int


type Scheme = tuple[Segment, ...]


@dataclass(frozen=True)
class ChatMessage:
    """A user or assistant turn in a chat request."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class Request:
    """A chat request: the conversation so far, the most tokens to generate, and the temperature."""

    messages: tuple[ChatMessage, ...]
    max_tokens: int
    temperature: float
