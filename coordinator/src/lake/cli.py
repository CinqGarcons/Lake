"""
The lake command. Run `lake node` on every node, `lake leader "prompt"` on the leader.

Examples:
    lake node --listen 1.2.3.4:5555
    lake leader "write code" --nodes 1.2.3.4:5555,1.2.3.4:5556
"""

import argparse
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

_SMOLLM2_EOS = "<|im_end|>"
_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[3] / "models/SmolLM2-1.7B-Instruct-tokenizer.json"
)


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


def _generate_prompt(prompt: str, address: str, max_tokens: int) -> int:
    import grpc
    from tokenizers import Tokenizer
    from tokenizers.decoders import DecodeStream

    from lake.generate import generate_tokens

    # https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/tokenizer_config.json
    chat_prompt = (
        "<|im_start|>system\n"
        f"You are a helpful AI assistant named SmolLM, trained by Hugging Face{_SMOLLM2_EOS}\n"
        f"<|im_start|>user\n{prompt}{_SMOLLM2_EOS}\n"
        "<|im_start|>assistant\n"
    )
    try:
        tokenizer = Tokenizer.from_file(str(_TOKENIZER_PATH))
        prompt_ids = tokenizer.encode(chat_prompt, add_special_tokens=False).ids
    except Exception as error:  # noqa: BLE001 - Tokenizers raises plain Exception.
        print(f"lake leader: could not tokenize with {_TOKENIZER_PATH}: {error}", file=sys.stderr)
        return 1

    eos_id = tokenizer.token_to_id(_SMOLLM2_EOS)
    if eos_id is None:
        print(f"lake leader: tokenizer is missing SmolLM2 EOS {_SMOLLM2_EOS}", file=sys.stderr)
        return 1
    if not prompt or not prompt_ids:
        print("lake leader: prompt produced no tokens", file=sys.stderr)
        return 1

    decoder = DecodeStream(skip_special_tokens=True)
    needs_newline = False
    tokens = generate_tokens(
        address, prompt_ids, uuid4().hex, max_tokens=max_tokens, eos_token_id=eos_id
    )
    try:
        with closing(tokens):
            for token in tokens:
                chunk = decoder.step(tokenizer, token)
                if chunk:
                    print(chunk, end="", flush=True)
                    needs_newline = not chunk.endswith("\n")
    except grpc.RpcError as error:
        if needs_newline:
            print(flush=True)
        print(f"lake leader: Generate failed: {error.details()}", file=sys.stderr)
        return 1

    if needs_newline:
        print(flush=True)
    return 0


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
    leader.add_argument(
        "--runtime", type=parse_address, metavar="HOST:PORT", help="connect to a running runtime"
    )
    leader.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        metavar="N",
        help="limit generated tokens (default 256)",
    )
    args = parser.parse_args(argv)

    if args.command == "leader" and args.runtime is not None:
        if args.max_tokens < 1:
            leader.error("--max-tokens must be positive")
        if args.nodes:
            leader.error("--runtime connects to an already running runtime and cannot use --nodes")
        return _generate_prompt(args.prompt, args.runtime, args.max_tokens)

    print(f"lake {args.command}: not implemented yet")
    return 1
