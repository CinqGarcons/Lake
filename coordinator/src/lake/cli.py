"""
The lake command. Run `lake node` on every node, `lake leader "prompt"` on the leader.

Examples:
    lake node --listen 1.2.3.4:5555
    lake leader "write code" --nodes 1.2.3.4:5555,1.2.3.4:5556
"""

import argparse
from collections.abc import Sequence
from urllib.parse import urlsplit


def parse_address(value: str) -> str:
    """Validate a host:port address."""
    try:
        address = urlsplit(f"//{value}")
        port = address.port
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid address {value!r}: {error}") from error

    if (
        not address.hostname
        or port is None
        or not 1 <= port <= 65535
        or address.path
        or address.query
        or address.fragment
        or address.username is not None
        or address.password is not None
        or any(character.isspace() for character in value)
    ):
        raise argparse.ArgumentTypeError(f"expected a host:port address, got {value!r}")

    return value


def parse_nodes(value: str) -> tuple[str, ...]:
    """Parse a comma-separated list of host:port addresses."""
    nodes = tuple(parse_address(node.strip()) for node in value.split(","))
    if len(set(nodes)) != len(nodes):
        raise argparse.ArgumentTypeError("node addresses must be unique")
    return nodes


def main(argv: Sequence[str] | None = None) -> int:
    """Primary entrypoint."""
    parser = argparse.ArgumentParser(prog="lake")
    sub = parser.add_subparsers(dest="command", required=True)
    node = sub.add_parser("node", help="run Core")
    node.add_argument("--listen", type=parse_address, metavar="HOST:PORT")
    leader = sub.add_parser("leader", help="run Core and the Coordinator")
    # post-poc: implement structuring arugment as a list to simplify string parsing
    leader.add_argument("prompt")
    leader.add_argument("--nodes", type=parse_nodes, default=(), metavar="HOST:PORT,...")
    args = parser.parse_args(argv)

    print(f"lake {args.command}: not implemented yet")
    return 1
