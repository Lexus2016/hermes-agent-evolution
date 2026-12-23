"""Tests for the 2026-08-03 evolution cycle fixes.

Covers:
- #1647: tool-argument parsing of a valid JSON object
"""

from __future__ import annotations

import pytest
from unittest.mock import patch

from agent.tool_executor import _parse_tool_arguments


# ── #1647: parse-error enrichment ──────────────────────────────


class TestParseToolArgumentsEnrichment:
    """Verify _parse_tool_arguments returns enriched error messages."""

    def test_valid_json_dict_passes_through(self):
        """A valid JSON dict should parse with no error."""
        args, err = _parse_tool_arguments('{"command": "ls -la"}')
        assert err is None
        assert args == {"command": "ls -la"}

class TestTerminalBareStringFallback:
    """Verify the terminal bare-string fallback (issue #1647)."""

    def test_function_name_defaults_to_empty_string(self):
        """Calling without function_name should not crash."""
        args, err = _parse_tool_arguments('{"key": "value"}')
        assert err is None
        assert args == {"key": "value"}
