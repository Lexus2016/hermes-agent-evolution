"""Tests for tools.tool_failure_classifier.

The cross-tool classifier generalizes the terminal-only
``terminal_failure_classifier`` into a single entry point that classifies
failures from any core tool (terminal, file, search, browser, delegate, …)
into structured PALADIN-style categories (issue #1025, child of #1019).
"""

import pytest

import tools.tool_failure_classifier as tfc


# ---------------------------------------------------------------------------
# Tool-family detection
# ---------------------------------------------------------------------------


class TestToolFamily:
    @pytest.mark.parametrize(
        "tool_name, expected",
        [
            ("terminal", tfc.ToolType.terminal),
            ("terminal_tool", tfc.ToolType.terminal),
            ("read_file", tfc.ToolType.file),
            ("write_file", tfc.ToolType.file),
            ("apply_patch", tfc.ToolType.file),
            ("search_files", tfc.ToolType.search),
            ("web_search", tfc.ToolType.search),
            ("browser_tool", tfc.ToolType.browser),
            ("computer_use", tfc.ToolType.browser),
            ("delegate_task", tfc.ToolType.delegate),
            ("agent_team", tfc.ToolType.delegate),
        ],
    )
    def test_known_tools_map_to_family(self, tool_name, expected):
        assert tfc.tool_family(tool_name) == expected

    def test_unknown_tool_falls_back_to_generic(self):
        assert tfc.tool_family("some_unregistered_tool") == tfc.ToolType.generic

    def test_family_is_case_insensitive(self):
        assert tfc.tool_family("READ_FILE") == tfc.ToolType.file


# ---------------------------------------------------------------------------
# Generic (text-based) classification per category
# ---------------------------------------------------------------------------


class TestToolUnavailable:
    @pytest.mark.parametrize(
        "error",
        [
            "Yuanbao adapter is not connected",
            "openai package not installed",
            "WhatsApp plugin not registered or missing standalone_sender_fn",
            "STT is disabled in config.yaml (stt.enabled: false).",
            "Weixin adapter not available.",
        ],
    )
    def test_unavailable_dependencies(self, error):
        result = tfc.classify_tool_failure("some_tool", error)
        assert result.category == tfc.ToolFailureCategory.tool_unavailable
        assert result.should_retry is False


class TestInvalidArguments:
    @pytest.mark.parametrize(
        "error",
        [
            "path required",
            "old_string and new_string required",
            "old_text cannot be empty.",
            "Unknown mode: frobnicate",
            "Provide either 'goal' (single task) or 'tasks' (batch).",
            "Task 2 is missing a 'goal'.",
            "old_string not found. Use read_file to verify the current content.",
        ],
    )
    def test_argument_errors(self, error):
        result = tfc.classify_tool_failure("edit_file", error)
        assert result.category == tfc.ToolFailureCategory.invalid_arguments
        # A plain retry with the same arguments is futile.
        assert result.should_retry is False


class TestNotFound:
    @pytest.mark.parametrize(
        "error",
        [
            "File does not exist: /tmp/missing.txt",
            "No such file or directory",
            "No checkpoints exist for this directory",
        ],
    )
    def test_missing_target(self, error):
        result = tfc.classify_tool_failure("read_file", error)
        assert result.category == tfc.ToolFailureCategory.not_found
        assert result.should_retry is False


class TestPermissionDenied:
    @pytest.mark.parametrize(
        "error",
        [
            "Permission denied",
            "Operation not permitted",
            "Unauthorized RPC request",
            "Blocked: URL contains what appears to be an API key or token",
            "403 Forbidden",
        ],
    )
    def test_permission_errors(self, error):
        result = tfc.classify_tool_failure("browser_tool", error)
        assert result.category == tfc.ToolFailureCategory.permission_denied
        assert result.should_retry is False

    def test_hardline_blocked_is_permission_denied_non_retryable(self):
        """#2873 part 2 — the unconditional hardline block was previously
        classified as a generic persistent_error, which left retry machinery
        free to attempt command variants.  It must be classified as
        ``permission_denied`` with ``should_retry=False`` so the agent stops
        immediately."""
        error = (
            "BLOCKED (hardline): rm -rf / hits the unconditional blocklist. "
            "Do NOT retry this command or any variant of it — change approach entirely."
        )
        result = tfc.classify_tool_failure("terminal", error)
        assert result.category == tfc.ToolFailureCategory.permission_denied
        assert result.should_retry is False


class TestRateLimited:
    @pytest.mark.parametrize(
        "error",
        [
            "rate limit exceeded, retry after 30s",
            "429 Too Many Requests",
        ],
    )
    def test_rate_limit_errors(self, error):
        result = tfc.classify_tool_failure("web_search", error)
        assert result.category == tfc.ToolFailureCategory.rate_limited
        # Rate limits clear over time — a backoff retry can succeed.
        assert result.should_retry is True


class TestQuotaExhausted:
    """Quota/billing exhaustion is non-retriable (issue #1489).

    Unlike ``rate_limited`` (which clears over time), quota exhaustion means
    the account is out of credits or has hit its billing plan cap. Retrying
    cannot succeed until quota resets or billing is resolved.
    """

    @pytest.mark.parametrize(
        "error",
        [
            "quota exceeded for this API key",
            "billing limit exceeded — upgrade your plan",
            "insufficient credits for this request",
            "out of quota for vision API",
            "no credits remaining for this account",
            "usage limit exceeded for current period",
            "402 Payment Required",
            "payment required to continue using this service",
            "billing exhausted for this API key",
        ],
    )
    def test_quota_exhausted_errors(self, error):
        result = tfc.classify_tool_failure("vision_analyze", error)
        assert result.category == tfc.ToolFailureCategory.quota_exhausted
        assert result.should_retry is False

    def test_quota_exceeded_takes_priority_over_rate_limited(self):
        """'quota exceeded' must classify as quota_exhausted, not rate_limited."""
        result = tfc.classify_tool_failure("search_files", "quota exceeded")
        assert result.category == tfc.ToolFailureCategory.quota_exhausted
        assert result.should_retry is False


class TestTransientNetwork:
    @pytest.mark.parametrize(
        "error",
        [
            "curl: (6) Could not resolve host: example.test",
            "Connection refused",
            "network is unreachable",
            "Connection reset by peer",
        ],
    )
    def test_network_errors(self, error):
        result = tfc.classify_tool_failure("web_search", error)
        assert result.category == tfc.ToolFailureCategory.transient_network
        assert result.should_retry is True


class TestTimeout:
    def test_timeout_text(self):
        result = tfc.classify_tool_failure(
            "browser_tool", "Browser command 'click' timed out after 30s"
        )
        assert result.category == tfc.ToolFailureCategory.timeout
        assert result.should_retry is True


class TestUnexpectedOutput:
    @pytest.mark.parametrize(
        "error",
        [
            "Provider returned a non-dict result",
            "Non-JSON output from agent-browser for 'snapshot': <html>",
            "Browser command 'eval' returned no output",
            "xAI STT returned empty transcript",
        ],
    )
    def test_malformed_output(self, error):
        result = tfc.classify_tool_failure("browser_tool", error)
        assert result.category == tfc.ToolFailureCategory.unexpected_output
        assert result.should_retry is True


class TestPersistentError:
    def test_generic_traceback_is_persistent(self):
        result = tfc.classify_tool_failure(
            "code_execution",
            "Traceback (most recent call last):\nRuntimeError: boom",
        )
        assert result.category == tfc.ToolFailureCategory.persistent_error
        assert result.should_retry is False


class TestUnknown:
    def test_empty_error_is_unknown(self):
        result = tfc.classify_tool_failure("some_tool", "")
        assert result.category == tfc.ToolFailureCategory.unknown
        assert result.should_retry is False


# ---------------------------------------------------------------------------
# Result shape
# ---------------------------------------------------------------------------


class TestClassificationShape:
    def test_carries_tool_type_and_hint(self):
        result = tfc.classify_tool_failure("read_file", "path required")
        assert result.tool_type == tfc.ToolType.file
        assert isinstance(result.hint, str)
        assert result.hint  # non-empty, actionable

    def test_is_frozen(self):
        result = tfc.classify_tool_failure("read_file", "path required")
        with pytest.raises(Exception):
            result.category = tfc.ToolFailureCategory.unknown  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Terminal delegation: reuse the richer exit-code logic
# ---------------------------------------------------------------------------


class TestTerminalDelegation:
    def test_exit_124_is_timeout(self):
        result = tfc.classify_tool_failure("terminal", "", exit_code=124)
        # exit_code=124 (wall-clock timeout) is non-retryable — same command
        # will time out again (issue #2191).
        assert result.category == tfc.ToolFailureCategory.persistent_error
        assert result.tool_type == tfc.ToolType.terminal
        assert result.should_retry is False

    def test_exit_127_is_tool_unavailable(self):
        result = tfc.classify_tool_failure(
            "terminal", "bash: nope: command not found", exit_code=127
        )
        assert result.category == tfc.ToolFailureCategory.tool_unavailable
        assert result.should_retry is False

    def test_exit_126_is_permission_denied(self):
        result = tfc.classify_tool_failure(
            "terminal", "bash: /root/x: Permission denied", exit_code=126
        )
        assert result.category == tfc.ToolFailureCategory.permission_denied
        assert result.should_retry is False

    def test_high_consecutive_count_downgrades_retry(self):
        result = tfc.classify_tool_failure(
            "terminal", "", exit_code=124, consecutive_count=5
        )
        # Repeated timeouts stop being retryable — force a strategy change.
        assert result.should_retry is False

    def test_deterministic_timeout_maps_to_persistent(self):
        """timeout_deterministic from terminal classifier maps to
        ToolFailureCategory.persistent_error (issue #1091)."""
        result = tfc.classify_tool_failure(
            "terminal", "", exit_code=124, consecutive_count=2
        )
        assert result.category == tfc.ToolFailureCategory.persistent_error
        assert result.should_retry is False
        assert result.tool_type == tfc.ToolType.terminal

    def test_wall_clock_timeout_with_exit_code_is_non_retryable(self):
        """#2335 — terminal timeout with exit_code=124 must be non-retryable.

        The run_agent #2233 non-retryable diagnostic branch extracts
        exit_code from the terminal result JSON and passes it through.
        Without exit_code, the same timeout text is classified by the
        generic "timed out" text rule as retryable — the retry
        amplification path. This test documents the contract: exit_code=124
        must yield non-retryable, while the same text WITHOUT exit_code
        is retryable (demonstrating the gap the wiring closes).
        """
        timeout_json = (
            '{"output": "", "exit_code": 124, "error": '
            '"Command timed out after 120 seconds."}'
        )
        # WITH exit_code=124 — non-retryable (deterministic timeout)
        with_code = tfc.classify_tool_failure("terminal", timeout_json, exit_code=124)
        assert with_code.should_retry is False
        assert with_code.category == tfc.ToolFailureCategory.persistent_error

        # WITHOUT exit_code — text-based match yields retryable timeout.
        # This is the pre-#2335 behavior the wiring fix prevents.
        without_code = tfc.classify_tool_failure("terminal", timeout_json)
        assert without_code.should_retry is True
        assert without_code.category == tfc.ToolFailureCategory.timeout


# ---------------------------------------------------------------------------
# Extensibility
# ---------------------------------------------------------------------------


class TestRuleOrderFootguns:
    """Regression tests for first-match ordering hazards where a broad early
    pattern would otherwise steal an error that belongs to another category."""

    def test_deterministic_try_again_is_not_transient(self):
        # "try again" as friendly advice must not make a deterministic input
        # error look retryable.
        result = tfc.classify_tool_failure(
            "web_search", "invalid JSON. Try again with valid JSON."
        )
        assert result.category != tfc.ToolFailureCategory.transient_network

    def test_required_param_not_found_is_invalid_arguments(self):
        result = tfc.classify_tool_failure(
            "delegate_task", "Required parameter 'repo_name' not found."
        )
        assert result.category == tfc.ToolFailureCategory.invalid_arguments

    def test_missing_data_not_available_is_not_found(self):
        result = tfc.classify_tool_failure(
            "read_file", "The requested file version is not available."
        )
        assert result.category == tfc.ToolFailureCategory.not_found

    def test_adapter_not_available_is_still_tool_unavailable(self):
        result = tfc.classify_tool_failure("discord", "Weixin adapter not available.")
        assert result.category == tfc.ToolFailureCategory.tool_unavailable

    def test_blocked_transient_is_not_permission(self):
        result = tfc.classify_tool_failure(
            "browser_tool", "blocked: connection timed out while fetching package"
        )
        assert result.category == tfc.ToolFailureCategory.transient_network

    def test_blocked_security_is_still_permission(self):
        result = tfc.classify_tool_failure(
            "browser_tool",
            "Blocked: URL contains what appears to be an API key or token",
        )
        assert result.category == tfc.ToolFailureCategory.permission_denied

    def test_must_be_logged_in_is_permission(self):
        result = tfc.classify_tool_failure(
            "web_search", "You must be logged in to access this resource."
        )
        assert result.category == tfc.ToolFailureCategory.permission_denied


class TestExtensibility:
    def test_register_tool_family(self):
        tfc.register_tool_family("my_special_reader", tfc.ToolType.file)
        assert tfc.tool_family("my_special_reader") == tfc.ToolType.file

    def test_register_custom_rule(self):
        tfc.register_rule(
            r"kaboom sentinel pattern",
            tfc.ToolFailureCategory.rate_limited,
            should_retry=True,
        )
        result = tfc.classify_tool_failure("web_search", "kaboom sentinel pattern")
        assert result.category == tfc.ToolFailureCategory.rate_limited
        assert result.should_retry is True


# ---------------------------------------------------------------------------
# #3010 — opaque-`other` bucket diagnostics
# ---------------------------------------------------------------------------


class TestOtherBucketHint:

    def test_persistent_error_hint_is_actionable_and_names_fingerprint(self):
        result = tfc.classify_tool_failure(
            "memory", "SomethingUnusual blew up inside the vault"
        )
        assert result.category == tfc.ToolFailureCategory.persistent_error
        assert result.should_retry is False
        assert "do not blind-retry" in result.hint.lower()
        assert "Fingerprint:" in result.hint
        assert "SomethingUnusual blew up" in result.hint

    def test_empty_error_is_unknown_not_persistent(self):
        result = tfc.classify_tool_failure("memory", "   ")
        assert result.category == tfc.ToolFailureCategory.unknown
        assert result.should_retry is False


class TestErrorFingerprint:
    def test_exception_type_is_used(self):
        assert tfc.error_fingerprint("RuntimeError: boom in worker") == "RuntimeError"

    def test_first_line_used_when_no_exception_type(self):
        assert tfc.error_fingerprint("vault rejected the operation\nsecond line") == (
            "vault rejected the operation"
        )

    def test_normalizes_whitespace_and_trailing_punct(self):
        assert tfc.error_fingerprint("  vault    rejected  the  op.  ") == (
            "vault rejected the op"
        )

    def test_empty_is_empty_marker(self):
        assert tfc.error_fingerprint("") == "<empty>"
        assert tfc.error_fingerprint("\n\n") == "<empty>"

    def test_length_cap(self):
        assert len(tfc.error_fingerprint("x" * 500)) <= 120


class TestUnhandledDrilldown:
    def test_records_and_ranks_per_tool(self):
        dd = tfc.UnhandledDrilldown()
        dd.record("memory", "VaultKeyError: no such key")
        dd.record("memory", "VaultKeyError: no such key")
        dd.record("memory", "OtherThingError: no such key")
        dd.record("process", "VaultKeyError: no such key")
        top = dd.top()
        assert top[0].tool_name == "memory"
        assert top[0].fingerprint == "VaultKeyError"
        assert top[0].count == 2
        assert top[1].count == 1
        assert top[2].tool_name == "process"
        assert top[2].count == 1

    def test_reset_clears(self):
        dd = tfc.UnhandledDrilldown()
        dd.record("x", "boom")
        assert dd.top()
        dd.reset()
        assert dd.top() == []

    def test_to_dict_roundtrip(self):
        dd = tfc.UnhandledDrilldown()
        dd.record("x", "RuntimeError: boom")
        assert dd.top()[0].to_dict() == {
            "tool_name": "x",
            "fingerprint": "RuntimeError",
            "count": 1,
        }


# ---------------------------------------------------------------------------
# Terminal category -> shared category map
# ---------------------------------------------------------------------------


class TestTerminalCategoryMap:
    """The terminal classifier owns a richer category enum than the shared map.

    Regression: ``shell_syntax_error`` (#2243), ``output_encoding``,
    ``resource_limit`` and ``env_not_found`` (#2721) were added to
    ``FailureCategory`` after the shared map was written. A failed terminal call
    that hit one of them raised KeyError inside ``classify_tool_failure``. The
    always-on non-retryable diagnostic in run_agent calls it unguarded, so the
    exception replaced the tool's real output with a synthetic
    "Error executing tool: Error during API call #N" result and the agent had to
    spend another round on a failure that was deterministic to begin with.
    """

    @pytest.mark.parametrize("category", list(tfc._TerminalCategory))
    def test_every_terminal_category_is_mapped(self, category):
        assert category in tfc._TERMINAL_CATEGORY_MAP

    @pytest.mark.parametrize(
        ("exit_code", "stderr", "terminal_category"),
        [
            (
                2,
                "bash: -c: line 3: unexpected EOF while looking for matching `''\n"
                "bash: syntax error: unexpected end of file\n",
                "shell_syntax_error",
            ),
            (
                1,
                "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: "
                "invalid start byte\n",
                "output_encoding",
            ),
            (1, "OSError: [Errno 28] No space left on device\n", "resource_limit"),
            (1, "line 4: FOO: unbound variable\n", "env_not_found"),
        ],
    )
    def test_deterministic_terminal_failure_classifies_without_raising(
        self, exit_code, stderr, terminal_category
    ):
        terminal = tfc.classify_terminal_failure(
            command="", exit_code=exit_code, stdout="", stderr=stderr
        )
        # The input really reaches the terminal category under test.
        assert terminal.category.value == terminal_category

        result = tfc.classify_tool_failure(
            "terminal", stderr, exit_code=exit_code, stderr=stderr
        )

        assert result.tool_type is tfc.ToolType.terminal
        assert result.category is tfc.ToolFailureCategory.persistent_error
        assert result.should_retry is False
        assert result.hint == terminal.hint  # the specific terminal hint survives

    def test_a_terminal_category_missing_from_the_map_falls_back_instead_of_raising(
        self,
    ):
        stderr = "bash: syntax error near unexpected token `fi'\n"
        terminal = tfc.classify_terminal_failure(
            command="", exit_code=2, stdout="", stderr=stderr
        )
        # Simulate a FailureCategory member the shared map has not learned yet.
        missing = terminal.category
        saved = tfc._TERMINAL_CATEGORY_MAP.pop(missing)
        try:
            result = tfc.classify_tool_failure(
                "terminal", stderr, exit_code=2, stderr=stderr
            )
        finally:
            tfc._TERMINAL_CATEGORY_MAP[missing] = saved

        assert result.category is tfc.ToolFailureCategory.persistent_error
        assert result.should_retry is False
        assert result.hint == terminal.hint
