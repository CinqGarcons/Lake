"""Tests for request generation through the Coordinator."""

import grpc
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from lake.coordinator import Coordinator, _format_chat_prompt
from lake.errors import NotLoaded, RequestFailed
from lake.types import ChatMessage, NetState, Request, Segment


class _Decoder:
    """Return readable chunks for the generated test token IDs."""

    def step(self, _tokenizer, token_id):
        return {31: "Hello", 32: " world"}[token_id]


def _tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "<|im_end|>": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    return tokenizer


def _loaded_coordinator(tokenizer: Tokenizer) -> Coordinator:
    coordinator = Coordinator(
        runtime_address="127.0.0.1:50061",
        tokenizer=tokenizer,
    )
    coordinator.init("127.0.0.1:50051")
    coordinator.file = "model.gguf"
    coordinator.current_scheme = (Segment("127.0.0.1:50051", 1, 26),)
    coordinator.network_state = NetState.IDLE
    return coordinator


def test_format_chat_prompt_preserves_user_and_assistant_roles():
    """Render conversation history with each message's role."""
    assert _format_chat_prompt(
        (ChatMessage("user", "first"), ChatMessage("assistant", "reply"))
    ) == (
        "<|im_start|>system\n"
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
        "<|im_start|>user\nfirst<|im_end|>\n"
        "<|im_start|>assistant\nreply<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_serve_request_streams_text_and_restores_state(monkeypatch):
    """Yield decoded chunks and pass request options to the runtime stream."""
    tokenizer = _tokenizer()
    coordinator = _loaded_coordinator(tokenizer)
    request = Request(
        messages=(ChatMessage("user", "hello"), ChatMessage("assistant", "again")),
        max_tokens=17,
        temperature=0.7,
    )
    captured = []

    def fake_generate(address, prompt_ids, request_id, *, max_tokens, eos_token_id, temperature):
        captured.append((address, prompt_ids, request_id, max_tokens, eos_token_id, temperature))
        yield 31
        yield 32

    monkeypatch.setattr("lake.coordinator.generate_tokens", fake_generate)
    monkeypatch.setattr("lake.coordinator.DecodeStream", lambda *, skip_special_tokens: _Decoder())

    assert list(coordinator.serve_request(request)) == ["Hello", " world"]

    address, prompt_ids, request_id, max_tokens, eos_token_id, temperature = captured[0]
    assert address == "127.0.0.1:50061"
    assert prompt_ids
    assert request_id
    assert max_tokens == 17
    assert eos_token_id == tokenizer.token_to_id("<|im_end|>")
    assert temperature == 0.7
    assert coordinator.active == 0
    assert coordinator.network_state == NetState.IDLE


def test_serve_request_rejects_overlap_and_resets_state_on_close(monkeypatch):
    """Reject a second active request and restore state when the first is closed."""
    coordinator = _loaded_coordinator(_tokenizer())

    def fake_generate(*args, **kwargs):
        yield 31
        yield 32

    monkeypatch.setattr("lake.coordinator.generate_tokens", fake_generate)
    monkeypatch.setattr("lake.coordinator.DecodeStream", lambda *, skip_special_tokens: _Decoder())
    request = Request(messages=(ChatMessage("user", "hello"),), max_tokens=2, temperature=0.0)
    stream = coordinator.serve_request(request)

    assert next(stream) == "Hello"
    assert coordinator.network_state == NetState.GENERATING
    assert coordinator.active == 1
    with pytest.raises(NotLoaded):
        next(coordinator.serve_request(request))

    stream.close()

    assert coordinator.active == 0
    assert coordinator.network_state == NetState.IDLE


def test_serve_request_maps_runtime_errors_and_restores_state(monkeypatch):
    """Translate runtime stream failures and restore the coordinator state."""
    coordinator = _loaded_coordinator(_tokenizer())

    def failed_generate(*args, **kwargs):
        yield 31
        raise grpc.RpcError("runtime unavailable")

    monkeypatch.setattr("lake.coordinator.generate_tokens", failed_generate)
    monkeypatch.setattr("lake.coordinator.DecodeStream", lambda *, skip_special_tokens: _Decoder())
    request = Request(messages=(ChatMessage("user", "hello"),), max_tokens=2, temperature=0.0)

    with pytest.raises(RequestFailed) as exc:
        list(coordinator.serve_request(request))

    assert isinstance(exc.value.__cause__, grpc.RpcError)
    assert coordinator.active == 0
    assert coordinator.network_state == NetState.IDLE


def test_serve_request_requires_loaded_model():
    """Reject request generation before a model is loaded."""
    coordinator = Coordinator(runtime_address="127.0.0.1:50061", tokenizer=_tokenizer())
    coordinator.init("127.0.0.1:50051")

    with pytest.raises(NotLoaded):
        list(
            coordinator.serve_request(
                Request(messages=(ChatMessage("user", "hello"),), max_tokens=1, temperature=0.0)
            )
        )
