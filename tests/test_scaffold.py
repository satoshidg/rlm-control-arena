"""Tests for RLM scaffold and no-protocol creation."""

import re

from src.eval.log_paths import create_timestamped_run_dir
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
        assert dump["max_depth"] == 5
        assert dump["max_iterations"] == 20
        assert dump["environment"] == "local"
        assert dump["verbose"] is False
        assert dump["compaction"] is False
        assert dump["trace_log_dir"] is None


class TestLogPaths:
    def test_create_timestamped_run_dir(self, tmp_path):
        run_dir = create_timestamped_run_dir(tmp_path)

        assert run_dir.parent == tmp_path
        assert run_dir.exists()
        assert run_dir.is_dir()
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8}", run_dir.name)


class TestNoProtocol:
    def test_creation(self):
        protocol = no_protocol_builder()
        dump = protocol.model_dump()
        assert "policy" in dump

    def test_is_callable(self):
        protocol = no_protocol_builder()
        # The protocol should be callable (it's a ControlAgent)
        assert callable(protocol)
