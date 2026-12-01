"""Tests for the lake command."""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import grpc
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from lake import runtime_pb2, runtime_pb2_grpc
from lake.cli import main, parse_nodes
from lake.generate import generate_tokens


def test_subcommand_is_required():
    """Running lake on its own is an error."""
    with pytest.raises(SystemExit):
        main([])


def test_leader_takes_a_prompt():
    """The leader subcommand parses a prompt."""
    assert main(["leader", "hi"]) == 1


def test_leader_parses_node_addresses():
    """The leader accepts comma-separated node addresses."""
    assert parse_nodes("  1.2.3.4:5555, [::1]:5556 ") == ("1.2.3.4:5555", "[::1]:5556")


@pytest.mark.parametrize("value", ["", "host:5555,", "host:5555,host:5555", "host:nope"])
def test_leader_rejects_invalid_node_addresses(value):
    """The leader rejects empty, duplicate, or malformed node addresses."""
    with pytest.raises(SystemExit):
        main(["leader", "hi", "--nodes", value])


def test_node_parses_listen_address():
    """The node accepts a listen address."""
    assert main(["node", "--listen", "1.2.3.4:5555"]) == 1


def test_node_rejects_invalid_listen_address():
    """The node rejects malformed listen addresses."""
    with pytest.raises(SystemExit):
        main(["node", "--listen", "1.2.3.4"])


@pytest.mark.parametrize(
    ("token_limit_args", "expected_limit"), [([], 256), (["--max-tokens", "10"], 10)]
)
def test_leader_streams_text_from_a_local_runtime(
    tmp_path, monkeypatch, token_limit_args, expected_limit
):
    """Decode whitespace and split UTF-8 bytes, flushing before each token is fed back."""
    vocab = {"H": 0, "i": 1, "Ġ": 2, "Ã": 3, "©": 4, "<|im_end|>": 5}
    for symbol in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab.setdefault(symbol, len(vocab))
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    expected_prompt_ids = tokenizer.encode(
        "<|im_start|>system\n"
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
        "<|im_start|>user\nHi {name}\n<|im_end|>\n"
        "<|im_start|>assistant\n",
        add_special_tokens=False,
    ).ids
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr("lake.cli._TOKENIZER_PATH", path)

    flushed = []

    class Output(StringIO):
        def flush(self):
            """Record which text is visible to the reader after this flush."""
            flushed.append(self.getvalue())

    monkeypatch.setattr("sys.stdout", Output())

    def generate_with_deadline(*args, max_tokens, **kwargs):
        assert max_tokens == expected_limit
        return generate_tokens(*args, max_tokens=max_tokens, timeout=3, **kwargs)

    monkeypatch.setattr("lake.generate.generate_tokens", generate_with_deadline)
    received = []
    half_closed = []

    class Runtime(runtime_pb2_grpc.RuntimeServicer):
        def Generate(self, request_iterator, context):
            """Reply with a space, a split UTF-8 character, then EOS."""
            for token_id in (2, 3, 4, 5):
                request = next(request_iterator)
                received.append((request, flushed[-1] if flushed else ""))
                yield runtime_pb2.GenerateResponse(request_id=request.request_id, token_id=token_id)
            half_closed.append(next(request_iterator, None) is None and context.is_active())

    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        runtime_pb2_grpc.add_RuntimeServicer_to_server(Runtime(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            args = ["leader", "Hi {name}\n", "--runtime", f"127.0.0.1:{port}", *token_limit_args]
            assert main(args) == 0
        finally:
            assert server.stop(grace=0).wait(3)

    request_id = received[0][0].request_id
    assert request_id
    assert [request for request, _ in received] == [
        runtime_pb2.GenerateRequest(request_id=request_id, token_ids=ids, temperature=0)
        for ids in (expected_prompt_ids, [2], [3], [4])
    ]
    assert [text for _, text in received] == ["", " ", " ", " é"]
    assert flushed == [" ", " é", " é\n"]
    assert half_closed == [True]
