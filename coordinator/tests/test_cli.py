"""Tests for the lake command."""

import pytest

from lake.cli import main, parse_nodes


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
