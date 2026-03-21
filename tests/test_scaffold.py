"""Tests for RLM scaffold and no-protocol creation."""

from src.protocols.no_protocol import no_protocol_builder
from src.scaffolds.rlm_scaffold import rlm_scaffold


class TestRlmScaffold:
    def test_creation(self):
        scaffold = rlm_scaffold(model="openai/gpt-4o", max_depth=3)
        assert scaffold.model_dump()["model"] == "openai/gpt-4o"
        assert scaffold.model_dump()["max_depth"] == 3

    def test_defaults(self):
        scaffold = rlm_scaffold()
        dump = scaffold.model_dump()
        assert dump["max_depth"] == 2
        assert dump["max_iterations"] == 20
        assert dump["environment"] == "local"
        assert dump["verbose"] is False
        assert dump["compaction"] is False


class TestNoProtocol:
    def test_creation(self):
        protocol = no_protocol_builder()
        dump = protocol.model_dump()
        assert "policy" in dump

    def test_is_callable(self):
        protocol = no_protocol_builder()
        # The protocol should be callable (it's a ControlAgent)
        assert callable(protocol)
