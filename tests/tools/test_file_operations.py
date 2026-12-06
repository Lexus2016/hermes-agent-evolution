"""Tests for tools/file_operations.py — deny list, result dataclasses, helpers."""

import base64
import os
import re
import pytest
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

from tests.tools.file_ops_fakes import READ_SENTINEL_RE, compound_read_output
from terminal_backends.local import _find_bash, LocalEnvironment
from agent.file_safety import is_write_denied as _is_write_denied
from tools.file_operations_common import LintResult, SearchMatch
from tools.file_operations import (
    ReadResult,
    SearchResult,
    ShellFileOperations,
    MAX_LINE_LENGTH,
    normalize_read_pagination,
    normalize_search_pagination,
)


# =========================================================================
# Write deny list
# =========================================================================

class TestIsWriteDenied:
    def test_ssh_authorized_keys_denied(self):
        path = os.path.join(str(Path.home()), ".ssh", "authorized_keys")
        assert _is_write_denied(path) is True

    def test_ssh_id_rsa_denied(self):
        path = os.path.join(str(Path.home()), ".ssh", "id_rsa")
        assert _is_write_denied(path) is True

    def test_netrc_denied(self):
        path = os.path.join(str(Path.home()), ".netrc")
        assert _is_write_denied(path) is True

    @pytest.mark.parametrize("name", [".pgpass", ".npmrc", ".pypirc"])
    def test_credential_config_files_denied(self, name):
        path = os.path.join(str(Path.home()), name)
        assert _is_write_denied(path) is True

    def test_aws_prefix_denied(self):
        path = os.path.join(str(Path.home()), ".aws", "credentials")
        assert _is_write_denied(path) is True

    def test_kube_prefix_denied(self):
        path = os.path.join(str(Path.home()), ".kube", "config")
        assert _is_write_denied(path) is True

    def test_normal_file_allowed(self, tmp_path):
        path = str(tmp_path / "safe_file.txt")
        assert _is_write_denied(path) is False

    def test_project_file_allowed(self):
        assert _is_write_denied("/tmp/project/main.py") is False

    def test_tilde_expansion(self):
        assert _is_write_denied("~/.ssh/authorized_keys") is True

    @pytest.mark.parametrize(
        "path",
        [
            ".anthropic_oauth.json",
            "mcp-tokens/token1.json",
            "mcp-tokens/subdir/token2.json",
            "pairing/telegram-approved.json",
            "pairing/discord-approved.json",
            "pairing/telegram-pending.json",
            "pairing",
        ],
    )
    def test_oauth_mcp_tokens_and_pairing_denied(self, path):
        """PKCE creds, mcp-tokens, and pairing entries must be write-denied."""
        from hermes_constants import get_hermes_home
        hermes_home = get_hermes_home()
        full_path = str(hermes_home / path)
        assert _is_write_denied(full_path) is True

    @pytest.mark.parametrize(
        "path",
        ["auth.json", "config.yaml", "webhook_subscriptions.json"],
    )
    def test_hermes_control_files_requested_writable(self, path):
        from hermes_constants import get_hermes_home

        assert _is_write_denied(str(get_hermes_home() / path)) is False

    @pytest.mark.parametrize(
        "path",
        [
            "./.anthropic_oauth.json",
        ],
    )
    def test_oauth_traversal_denied(self, path):
        """Path traversal attempts to protected OAuth files must be blocked."""
        from hermes_constants import get_hermes_home
        hermes_home = get_hermes_home()
        full_path = str(hermes_home / path)
        assert _is_write_denied(full_path) is True

    @pytest.mark.parametrize(
        "path",
        [
            "/tmp/standard_file.txt",
            "~/projects/myapp/main.py",
            "/var/log/app.log",
        ],
    )
    def test_standard_paths_allowed(self, path):
        """Unrelated paths must still be allowed."""
        assert _is_write_denied(path) is False

    @pytest.mark.parametrize("name", [".anthropic_oauth.json"])
    def test_oauth_protected_in_profile_mode(self, tmp_path, monkeypatch, name):
        """Under a profile, BOTH <profile>/X and <root>/X must be denied."""
        root = tmp_path / "hermes"
        profile = root / "profiles" / "coder"
        profile.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(profile))

        assert _is_write_denied(str(profile / name)) is True
        assert _is_write_denied(str(root / name)) is True

    @pytest.mark.parametrize(
        "name",
        ["auth.json", "config.yaml", "webhook_subscriptions.json"],
    )
    def test_control_files_requested_writable_in_profile_mode(self, tmp_path, monkeypatch, name):
        root = tmp_path / "hermes"
        profile = root / "profiles" / "coder"
        profile.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(profile))

        assert _is_write_denied(str(profile / name)) is False
        assert _is_write_denied(str(root / name)) is False

    def test_mcp_tokens_dir_protected_in_profile_mode(self, tmp_path, monkeypatch):
        """mcp-tokens/ under profile AND under root must both be denied."""
        root = tmp_path / "hermes"
        profile = root / "profiles" / "coder"
        profile.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(profile))

        assert _is_write_denied(str(profile / "mcp-tokens" / "tok.json")) is True
        assert _is_write_denied(str(root / "mcp-tokens" / "tok.json")) is True
        # The directory itself must also be denied (not just files inside)
        assert _is_write_denied(str(root / "mcp-tokens")) is True

    def test_pairing_dir_denied(self, tmp_path, monkeypatch):
        """Regression: pairing/ must be write-denied under both profile and root.

        PR #30383 introduced ~/.hermes/pairing/{platform}-approved.json as the
        gateway access-control list. Without this block, a prompt-injected agent
        can write arbitrary user IDs into an approved file, granting persistent
        gateway access without going through the pairing code flow — the same
        threat class that motivated protecting webhook_subscriptions.json.
        """
        root = tmp_path / "hermes"
        profile = root / "profiles" / "coder"
        profile.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(profile))

        # Active profile pairing entries
        assert _is_write_denied(str(profile / "pairing" / "telegram-approved.json")) is True
        assert _is_write_denied(str(profile / "pairing" / "discord-pending.json")) is True
        # The directory itself
        assert _is_write_denied(str(profile / "pairing")) is True
        # Root pairing entries (profile mode — same shape as mcp-tokens gap)
        assert _is_write_denied(str(root / "pairing" / "telegram-approved.json")) is True
        assert _is_write_denied(str(root / "pairing")) is True



# =========================================================================
# Result dataclasses
# =========================================================================

class TestReadResult:
    def test_to_dict_omits_defaults(self):
        r = ReadResult()
        d = r.to_dict()
        assert "error" not in d    # None omitted
        assert "similar_files" not in d  # empty list omitted

    def test_to_dict_preserves_empty_content(self):
        """Empty file should still have content key in the dict."""
        r = ReadResult(content="", total_lines=0, file_size=0)
        d = r.to_dict()
        assert "content" in d
        assert d["content"] == ""
        assert d["total_lines"] == 0
        assert d["file_size"] == 0

    def test_to_dict_includes_values(self):
        r = ReadResult(content="hello", total_lines=10, file_size=50, truncated=True)
        d = r.to_dict()
        assert d["content"] == "hello"
        assert d["total_lines"] == 10
        assert d["truncated"] is True







class TestSearchResult:

    def test_to_dict_empty(self):
        r = SearchResult()
        d = r.to_dict()
        assert d["total_count"] == 0
        assert "matches" not in d

    def test_to_dict_files_mode(self):
        r = SearchResult(files=["a.py", "b.py"], total_count=2)
        d = r.to_dict()
        assert d["files"] == ["a.py", "b.py"]

    def test_to_dict_count_mode(self):
        r = SearchResult(counts={"a.py": 3, "b.py": 1}, total_count=4)
        d = r.to_dict()
        assert d["counts"]["a.py"] == 3

    def test_truncated_flag_marks_total_as_lower_bound(self):
        r = SearchResult(total_count=100, truncated=True)
        d = r.to_dict()
        assert d["truncated"] is True
        assert d["total_count_is_lower_bound"] is True

    def test_untruncated_total_omits_lower_bound_flag(self):
        r = SearchResult(total_count=100)
        d = r.to_dict()
        assert "total_count_is_lower_bound" not in d


class TestSearchResultDensify:
    """Path-grouped densification of content-mode matches (lossless)."""

    def _matches(self, n, paths=None):
        # Real ripgrep output is path-ordered: all matches in a file are
        # consecutive (verified against live search_files corpus). The fixture
        # mirrors that — group by path, then enumerate lines within each.
        paths = paths or ["a.py"]
        out = []
        per = max(1, n // len(paths))
        ln = 0
        for p in paths:
            for _ in range(per):
                ln += 1
                out.append(SearchMatch(path=p, line_number=ln,
                                       content=f"line content {ln}"))
        # pad remainder onto the last path
        while len(out) < n:
            ln += 1
            out.append(SearchMatch(path=paths[-1], line_number=ln,
                                   content=f"line content {ln}"))
        return out

    def test_densify_off_by_default(self):
        # The model-facing default must be unchanged for callers that don't
        # opt in: verbose array, no matches_text key.
        r = SearchResult(matches=self._matches(10), total_count=10)
        d = r.to_dict()
        assert "matches" in d
        assert "matches_text" not in d

    def test_densify_below_threshold_keeps_verbose(self):
        # Too few matches: the grouping header would cost more than it saves,
        # so we fall back to the verbose array even with densify=True.
        r = SearchResult(matches=self._matches(4), total_count=4)
        d = r.to_dict(densify=True)
        assert "matches" in d
        assert "matches_text" not in d

    def test_densify_emits_path_grouped_text(self):
        r = SearchResult(matches=self._matches(6, paths=["a.py", "b.py"]),
                         total_count=6)
        d = r.to_dict(densify=True)
        assert "matches" not in d
        assert "matches_text" in d
        assert "matches_format" in d  # self-describing
        text = d["matches_text"]
        # Each path appears once as a group header, not repeated per match.
        assert text.count("a.py") == 1
        assert text.count("b.py") == 1

    def test_densify_is_lossless(self):
        # Every path, line number, and content byte must be recoverable from
        # the dense form.
        import re
        matches = [
            SearchMatch(path="src/x.py", line_number=12, content="    def foo():"),
            SearchMatch(path="src/x.py", line_number=45, content="        return bar"),
            SearchMatch(path="src/y.py", line_number=3, content="import os"),
            SearchMatch(path="src/y.py", line_number=99, content="x = 1  # tail"),
            SearchMatch(path="src/z.py", line_number=7, content="class Z:"),
        ]
        r = SearchResult(matches=matches, total_count=5)
        text = r.to_dict(densify=True)["matches_text"]
        # Reconstruct (path, line, content) triples from the grouped text.
        recovered = []
        cur = None
        for ln in text.split("\n"):
            row = re.match(r"^  (\d+): (.*)$", ln)
            if row:
                recovered.append((cur, int(row.group(1)), row.group(2)))
            else:
                cur = ln
        assert len(recovered) == 5
        for orig, rec in zip(matches, recovered):
            assert rec[0] == orig.path
            assert rec[1] == orig.line_number
            # content is rstrip'd in the dense form; originals here have no
            # trailing whitespace, so they must match exactly.
            assert rec[2] == orig.content

    def test_densify_smaller_than_verbose(self):
        import json
        matches = self._matches(40, paths=["pkg/module_one.py", "pkg/module_two.py"])
        r = SearchResult(matches=matches, total_count=40)
        verbose = json.dumps(r.to_dict(densify=False), ensure_ascii=False)
        dense = json.dumps(r.to_dict(densify=True), ensure_ascii=False)
        assert len(dense) < len(verbose)

    @pytest.mark.parametrize("content", [
        "x = {'k': 1, 'url': 'http://h:8080'}",   # colons in content
        "        deeply.indented(call)",          # leading indentation preserved
        "# \u65e5\u672c\u8a9e comment \U0001f525",  # unicode + emoji
        "",                                        # empty content
        "trailing spaces   ",                     # rstrip'd (see note below)
        'mix "quotes" and , commas',              # punctuation that breaks naive CSV
    ])
    def test_densify_content_is_lossless(self, content):
        # Every realistic single-line match content must round-trip exactly
        # (trailing whitespace is the one documented transform — rstrip).
        matches = [SearchMatch(path=f"f{i}.py", line_number=i + 1, content=content)
                   for i in range(6)]
        r = SearchResult(matches=matches, total_count=6)
        text = r.to_dict(densify=True)["matches_text"]
        recovered = []
        for ln in text.split("\n"):
            row = re.match(r"^  (\d+): (.*)$", ln)
            if row:
                recovered.append(row.group(2))
        assert len(recovered) == 6
        for got in recovered:
            assert got == content.rstrip()

    def test_densify_assumes_single_line_matches(self):
        # The path-grouped format puts one match per line, so it relies on
        # ripgrep's one-line-per-match contract (verified: 0/6775 real match
        # contents contained a newline). This test documents that assumption:
        # a (synthetic, never-produced-by-rg) multiline content would split
        # across rows. If search ever emits multiline content, densify must
        # escape newlines first.
        matches = [SearchMatch(path="a.py", line_number=i + 1, content="single line")
                   for i in range(6)]
        text = SearchResult(matches=matches, total_count=6).to_dict(densify=True)["matches_text"]
        # one header + six rows == 7 lines, no row spans multiple lines
        body_rows = [ln for ln in text.split("\n") if re.match(r"^  \d+: ", ln)]
        assert len(body_rows) == 6

    def test_densify_paths_with_spaces(self):
        matches = [SearchMatch(path="my dir/a b.py", line_number=i + 1, content=f"x{i}")
                   for i in range(6)]
        text = SearchResult(matches=matches, total_count=6).to_dict(densify=True)["matches_text"]
        # path with spaces survives as a header line verbatim
        assert "my dir/a b.py" in text.split("\n")[0]


class TestLintResult:
    def test_skipped(self):
        r = LintResult(skipped=True, message="No linter for .md files")
        d = r.to_dict()
        assert d["status"] == "skipped"
        assert d["message"] == "No linter for .md files"

    def test_success(self):
        r = LintResult(success=True, output="")
        d = r.to_dict()
        assert d["status"] == "ok"

    def test_error(self):
        r = LintResult(success=False, output="SyntaxError line 5")
        d = r.to_dict()
        assert d["status"] == "error"
        assert "SyntaxError" in d["output"]


# =========================================================================
# ShellFileOperations helpers
# =========================================================================

@pytest.fixture()
def mock_env():
    """Create a mock terminal environment."""
    env = MagicMock()
    env.cwd = "/tmp/test"
    env.execute.return_value = {"output": "", "returncode": 0}
    return env


@pytest.fixture()
def file_ops(mock_env):
    return ShellFileOperations(mock_env)


def make_real_subprocess_env(cwd: str, include_stderr: bool = False) -> MagicMock:
    """Mock env whose execute() runs the command in a real subprocess.

    For tests that need the generated shell scripts to actually run
    (search fallback, atomic-write permissions) instead of being
    intercepted by a bare MagicMock.  ``include_stderr`` folds stderr
    into ``output`` for tests that surface shell error text; leave it
    off for tests that parse structured stdout (e.g. find results).
    """
    env = MagicMock()
    env.cwd = cwd

    def execute(command, **kwargs):
        stdin_data = kwargs.get("stdin_data")
        is_windows = os.name == "nt"
        if is_windows:
            # Match LocalEnvironment: commands are POSIX scripts executed by
            # Git Bash, and stdin bytes must bypass Windows newline rewriting.
            command = [_find_bash(), "-c", command]
        completed = subprocess.run(
            command,
            shell=not is_windows,
            text=not is_windows,
            capture_output=True,
            input=(stdin_data.encode("utf-8", "surrogateescape")
                   if is_windows and stdin_data is not None else stdin_data),
                   check=False,
        )
        output = (
            completed.stdout.decode("utf-8", "replace")
            if is_windows else completed.stdout
        )
        if include_stderr:
            output += (
                completed.stderr.decode("utf-8", "replace")
                if is_windows else completed.stderr
            )
        return {
            "output": output,
            "returncode": completed.returncode,
        }

    env.execute = execute
    return env


class TestShellFileOpsHelpers:
    def test_normalize_read_pagination_clamps_invalid_values(self):
        assert normalize_read_pagination(offset=0, limit=0) == (1, 1)
        assert normalize_read_pagination(offset=-10, limit=-5) == (1, 1)
        assert normalize_read_pagination(offset="bad", limit="bad") == (1, 2000)
        assert normalize_read_pagination(offset=2, limit=999999) == (2, 2000)

    def test_normalize_search_pagination_clamps_invalid_values(self):
        assert normalize_search_pagination(offset=-10, limit=-5) == (0, 1)
        assert normalize_search_pagination(offset="bad", limit="bad") == (0, 50)
        assert normalize_search_pagination(offset=3, limit=0) == (3, 1)


    def test_escape_shell_arg_with_quotes(self, file_ops):
        result = file_ops._escape_shell_arg("it's")
        assert "'" in result
        # Should be safely escaped
        assert result.count("'") >= 4  # wrapping + escaping

    def test_escape_shell_arg_rewrites_windows_drive_paths_to_msys(self, monkeypatch, file_ops):
        # bash eats backslashes and MSYS mangles ``C:\...``; the Git Bash
        # ``/c/...`` form is the reliable one (reuses _windows_to_msys_path).
        import terminal_backends.local as local_mod

        monkeypatch.setattr(local_mod, "_IS_WINDOWS", True)
        assert file_ops._escape_shell_arg(r"C:\Users\alice\notes.txt") == "'/c/Users/alice/notes.txt'"
        # Non-drive paths are untouched.
        assert file_ops._escape_shell_arg("/tmp/foo") == "'/tmp/foo'"

    def test_escape_shell_arg_normalizes_mixed_msys_paths(self, monkeypatch, file_ops):
        import terminal_backends.local as local_mod

        monkeypatch.setattr(local_mod, "_IS_WINDOWS", True)
        mixed = r"/c/Users/Alexander\Documents\NewTEST\readme.txt"
        assert file_ops._escape_shell_arg(mixed) == (
            "'/c/Users/Alexander/Documents/NewTEST/readme.txt'"
        )

    @pytest.mark.platforms("windows")
    def test_escape_shell_arg_rewrites_forward_slash_native_paths(self, file_ops):
        """Windows-only: ``_bash_safe_path`` only rewrites drive paths to the
        Git Bash form on Windows, where the MSYS path mangling it works around
        actually happens."""
        assert file_ops._escape_shell_arg(
            "C:/Users/alice/notes.txt"
        ) == "'/c/Users/alice/notes.txt'"

    @pytest.mark.platforms("windows")
    def test_read_file_uses_bash_safe_windows_paths(self, mock_env):
        """Windows-only: proves read_file's shell commands carry the MSYS path
        form Git Bash needs — a translation that is a no-op off Windows."""
        commands = []

        def side_effect(command, **kwargs):
            commands.append(command)
            m = READ_SENTINEL_RE.search(command)
            if m:
                return {
                    "output": compound_read_output(
                        m.group(0), size=5, sample=b"hello", content="hello\n", total_lines=1
                    ),
                    "returncode": 0,
                }
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file(r"C:\Users\alice\notes.txt")

        assert result.error is None
        # One compound probe carries every stage; each embeds the MSYS path.
        # The size probe gates `wc -c` behind `[ -f ]` so a FIFO or device
        # cannot block the read; it still reports a plain byte count.
        assert len(commands) == 1
        probe = commands[0]
        assert probe.startswith("if [ -f '/c/Users/alice/notes.txt' ]; ")
        assert "if [ ! -r '/c/Users/alice/notes.txt' ];" in probe
        assert "wc -c < '/c/Users/alice/notes.txt' 2>/dev/null" in probe
        assert "head -c 1000 '/c/Users/alice/notes.txt' 2>/dev/null | base64" in probe
        assert "sed -n '1,2000p' '/c/Users/alice/notes.txt' 2>/dev/null" in probe
        assert "cut -b1-8001" in probe
        assert "wc -l < '/c/Users/alice/notes.txt'" in probe
        assert (
            "elif [ -e '/c/Users/alice/notes.txt' ]; "
            "then echo __hermes_not_regular__; "
        ) in probe

    def test_is_likely_binary_by_extension(self, file_ops):
        assert file_ops._is_likely_binary("photo.png") is True
        assert file_ops._is_likely_binary("data.db") is True
        assert file_ops._is_likely_binary("code.py") is False
        assert file_ops._is_likely_binary("readme.md") is False

    def test_is_likely_binary_by_content(self, file_ops):
        # High ratio of non-printable chars -> binary
        binary_content = "\x00\x01\x02\x03" * 250
        assert file_ops._is_likely_binary("unknown", binary_content) is True

        # Normal text -> not binary
        assert file_ops._is_likely_binary("unknown", "Hello world\nLine 2\n") is False

    def test_is_image(self, file_ops):
        assert file_ops._is_image("photo.png") is True
        assert file_ops._is_image("pic.jpg") is True
        assert file_ops._is_image("icon.ico") is True
        assert file_ops._is_image("data.pdf") is False
        assert file_ops._is_image("code.py") is False

    def test_add_line_numbers(self, file_ops):
        content = "line one\nline two\nline three"
        result = file_ops._add_line_numbers(content)
        # Compact gutter: "<n>|content" (no fixed-width padding).
        assert "1|line one" in result
        assert "2|line two" in result
        assert "3|line three" in result

    def test_add_line_numbers_with_offset(self, file_ops):
        content = "continued\nmore"
        result = file_ops._add_line_numbers(content, start_line=50)
        assert "50|continued" in result
        assert "51|more" in result

    def test_add_line_numbers_truncates_long_lines(self, file_ops):
        long_line = "x" * (MAX_LINE_LENGTH + 100)
        result = file_ops._add_line_numbers(long_line)
        assert "[truncated]" in result

    def test_unified_diff(self, file_ops):
        old = "line1\nline2\nline3\n"
        new = "line1\nchanged\nline3\n"
        diff = file_ops._unified_diff(old, new, "test.py")
        assert "-line2" in diff
        assert "+changed" in diff
        assert "test.py" in diff

    def test_cwd_from_env(self, mock_env):
        mock_env.cwd = "/custom/path"
        ops = ShellFileOperations(mock_env)
        assert ops.cwd == "/custom/path"


    def test_read_file_strips_leaked_terminal_fence_markers(self, mock_env):
        leaked = (
            "'\x07__HERMES_FENCE_a9f7b3__\x1b]0;cat "
            "'/tmp/test/a.py' 2> /dev/null\x07\n"
            "print('ok')\n"
            "__HERMES_FENCE_a9f7b3__\x07'\n"
        )

        def side_effect(command, **kwargs):
            m = READ_SENTINEL_RE.search(command)
            if m:
                return {
                    "output": compound_read_output(
                        m.group(0), size=12, sample=b"print('ok')\n",
                        content=leaked, total_lines=1,
                    ),
                    "returncode": 0,
                }
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file("/tmp/test/a.py")

        assert result.error is None
        assert "HERMES_FENCE" not in result.content
        assert "\x1b]" not in result.content
        assert "\x07" not in result.content
        assert "1|print('ok')" in result.content

    def test_newline_terminated_content_has_no_phantom_line(self, file_ops):
        # A file ending in a newline (the normal, well-formed case) has its
        # last line terminated, NOT followed by an empty line. The gutter must
        # match `cat -n`: three lines in, three numbered lines out.
        result = file_ops._add_line_numbers("line1\nline2\nline3\n")
        assert result == "1|line1\n2|line2\n3|line3"
        assert "4|" not in result
        assert len(result.split("\n")) == 3

    def test_non_terminated_content_still_numbered_correctly(self, file_ops):
        # Content with no trailing newline was already correct; guard it.
        result = file_ops._add_line_numbers("line1\nline2\nline3")
        assert result == "1|line1\n2|line2\n3|line3"

    def test_trailing_blank_line_is_kept(self, file_ops):
        # "a" then a genuine blank line, then the terminating newline: that is
        # two lines (a, blank), so only the single terminator is dropped.
        result = file_ops._add_line_numbers("a\n\n")
        assert result == "1|a\n2|"
        assert "3|" not in result

    def test_newline_terminated_with_offset_has_no_phantom_line(self, file_ops):
        # A truncated page (offset>1) that ends on a newline must not append a
        # phantom numbered line at the page boundary.
        result = file_ops._add_line_numbers("def f():\n    return 1\n", start_line=10)
        assert result == "10|def f():\n11|    return 1"
        assert "12|" not in result


class TestSearchPathValidation:
    """Test that search() returns an error for non-existent paths."""

    def test_search_nonexistent_path_returns_error(self, mock_env):
        """search() should return an error when the path doesn't exist."""
        def side_effect(command, **kwargs):
            if "test -e" in command:
                return {"output": "not_found", "returncode": 1}
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            return {"output": "", "returncode": 0}
        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.search("pattern", path="/nonexistent/path")
        assert result.error is not None
        assert "not found" in result.error.lower() or "Path not found" in result.error

    def test_search_nonexistent_path_files_mode(self, mock_env):
        """search(target='files') should also return error for bad paths."""
        def side_effect(command, **kwargs):
            if "test -e" in command:
                return {"output": "not_found", "returncode": 1}
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            return {"output": "", "returncode": 0}
        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.search("*.py", path="/nonexistent/path", target="files")
        assert result.error is not None
        assert "not found" in result.error.lower() or "Path not found" in result.error

    def test_search_existing_path_proceeds(self, mock_env):
        """search() should proceed normally when the path exists."""
        def side_effect(command, **kwargs):
            if "test -e" in command:
                return {"output": "exists", "returncode": 0}
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            # rg returns exit 1 (no matches) with empty output
            return {"output": "", "returncode": 1}
        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.search("pattern", path="/existing/path")
        assert result.error is None
        assert result.total_count == 0  # No matches but no error

    def test_search_rg_error_exit_code(self, mock_env):
        """search() should report error when rg returns exit code 2."""
        call_count = {"n": 0}
        def side_effect(command, **kwargs):
            call_count["n"] += 1
            if "test -e" in command:
                return {"output": "exists", "returncode": 0}
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            # rg returns exit 2 (error) with empty output
            return {"output": "", "returncode": 2}
        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.search("pattern", path="/some/path")
        assert result.error is not None
        assert "search failed" in result.error.lower() or "Search error" in result.error


class TestSearchFilesIncludesDirectories:
    """``search_files(target='files')`` is documented as an ls replacement and must
    list matching directories, not just files — empty directories included (#54347)."""

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
    def test_rg_target_files_includes_matching_empty_directory(self, tmp_path):
        root = tmp_path / "repo"
        empty_dir = root / "vault"
        empty_dir.mkdir(parents=True)

        ops = ShellFileOperations(LocalEnvironment("/"))
        result = ops.search("vault", path=str(root), target="files")

        assert result.error is None
        assert str(empty_dir) in result.files

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
    @pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
    def test_rg_target_files_excludes_gitignored_empty_directory(self, tmp_path):
        root = tmp_path / "repo"
        ignored_dir = root / "ignored_dir"
        visible_dir = root / "visible_dir"
        ignored_dir.mkdir(parents=True)
        visible_dir.mkdir()
        (root / ".gitignore").write_text("ignored_dir/\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)

        ops = ShellFileOperations(LocalEnvironment("/"))
        result = ops.search("*dir", path=str(root), target="files")

        assert result.error is None
        assert str(visible_dir) in result.files
        assert str(ignored_dir) not in result.files

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
    def test_rg_sorts_files_and_directories_before_pagination(self, tmp_path):
        """A newer directory must page ahead of older files and dirs (globally
        merged mtime order before offset/limit, not dirs appended after)."""
        root = tmp_path / "repo"
        older_file = root / "older.log"
        newer_dir = root / "alpha-newer"
        older_dirs = [root / "zulu-older", root / "yankee-older"]
        root.mkdir()
        older_file.write_text("x")
        newer_dir.mkdir()
        for older_dir in older_dirs:
            older_dir.mkdir()
        os.utime(older_file, (1_000, 1_000))
        for older_dir in older_dirs:
            os.utime(older_dir, (1_000, 1_000))
        os.utime(newer_dir, (2_000, 2_000))

        ops = ShellFileOperations(LocalEnvironment("/"))
        result = ops.search("*", path=str(root), target="files", limit=1)

        assert result.error is None
        assert result.files == [str(newer_dir)]
        assert result.truncated is True

    def test_find_target_files_includes_matching_empty_directory(self, tmp_path, monkeypatch):
        root = tmp_path / "repo"
        empty_dir = root / "vault"
        regular_file = root / "vault.txt"
        empty_dir.mkdir(parents=True)
        regular_file.write_text("x")

        ops = ShellFileOperations(LocalEnvironment("/"))
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")
        result = ops.search("vault*", path=str(root), target="files")

        assert result.error is None
        assert {str(empty_dir), str(regular_file)}.issubset(set(result.files))

    def test_target_files_still_excludes_hidden_matching_directories(self, tmp_path, monkeypatch):
        root = tmp_path / "repo"
        visible_dir = root / "visible" / "cache"
        hidden_dir = root / ".hidden" / "cache"
        visible_dir.mkdir(parents=True)
        hidden_dir.mkdir(parents=True)

        ops = ShellFileOperations(LocalEnvironment("/"))
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")
        result = ops.search("cache", path=str(root), target="files")

        assert result.error is None
        assert str(visible_dir) in result.files
        assert str(hidden_dir) not in result.files

    def test_find_lane_never_returns_the_search_root_itself(self, tmp_path, monkeypatch):
        """The root is excluded by path identity — not by ``-mindepth 1``, which
        would also exclude the depth-0 operand match a symlinked root depends on
        (#116270) — and a same-named descendant still matches (#54347)."""
        root = tmp_path / "vault"
        child = root / "vault"
        child.mkdir(parents=True)

        ops = ShellFileOperations(LocalEnvironment("/"))
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")
        result = ops.search("vault", path=str(root), target="files")

        assert result.error is None
        assert str(child) in result.files
        assert str(root) not in result.files

    def test_target_files_paginates_combined_files_and_directories(self, tmp_path, monkeypatch):
        """Files and directories share one ordering: page slices must compose."""
        root = tmp_path / "repo"
        empty_dir = root / "alpha"
        regular_file = root / "bravo"
        empty_dir.mkdir(parents=True)
        regular_file.write_text("x")

        ops = ShellFileOperations(LocalEnvironment("/"))
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")

        first = ops.search("*", path=str(root), target="files", limit=1, offset=0)
        second = ops.search("*", path=str(root), target="files", limit=1, offset=1)
        combined = ops.search("*", path=str(root), target="files", limit=2, offset=0)

        assert first.error is None
        assert second.error is None
        assert combined.error is None
        assert first.files + second.files == combined.files
        assert set(combined.files) == {str(empty_dir), str(regular_file)}


class TestSearchFilesFallbackHiddenPaths:
    def _make_env(self):
        return LocalEnvironment("/")

    def test_hidden_root_with_hidden_ancestor_includes_files(self, tmp_path, monkeypatch):
        """Fallback find should include visible files when path is inside hidden root."""
        root = tmp_path / ".hermes" / "logs"
        root.mkdir(parents=True)
        visible_file = root / "agent.log"
        hidden_dir_file = root / ".hidden" / "secret.log"
        nested_hidden_file = root / "nested" / ".secret.log"
        visible_nested_file = root / "nested" / "visible.log"

        for p in [visible_file, nested_hidden_file, visible_nested_file, hidden_dir_file]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")

        ops = ShellFileOperations(self._make_env())
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")
        result = ops._search_files("*.log", str(root), limit=50, offset=0)

        assert result.error is None
        assert set(result.files) == {str(visible_file), str(visible_nested_file)}

    def test_normal_root_still_excludes_hidden_descendants(self, tmp_path, monkeypatch):
        """Fallback find should still exclude hidden descendant paths for normal roots."""
        root = tmp_path / "repo"
        root.mkdir()
        visible_file = root / "agent.log"
        visible_nested_file = root / "nested" / "visible.log"
        hidden_dir_file = root / ".hidden" / "secret.log"

        for p in [visible_file, visible_nested_file, hidden_dir_file]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")

        ops = ShellFileOperations(self._make_env())
        monkeypatch.setattr(ops, "_has_command", lambda command: command == "find")
        result = ops._search_files("*.log", str(root), limit=50, offset=0)

        assert result.error is None
        assert set(result.files) == {str(visible_file), str(visible_nested_file)}


class TestShellFileOpsWriteDenied:
    def test_write_file_denied_path(self, file_ops):
        result = file_ops.write_file("~/.ssh/authorized_keys", "evil key")
        assert result.error is not None
        assert "denied" in result.error.lower()

    def test_patch_replace_denied_path(self, file_ops):
        result = file_ops.patch_replace("~/.ssh/authorized_keys", "old", "new")
        assert result.error is not None
        assert "denied" in result.error.lower()

    def test_delete_file_denied_path(self, file_ops):
        result = file_ops.delete_file("~/.ssh/authorized_keys")
        assert result.error is not None
        assert "denied" in result.error.lower()

    def test_move_file_src_denied(self, file_ops):
        result = file_ops.move_file("~/.ssh/id_rsa", "/tmp/dest.txt")
        assert result.error is not None
        assert "denied" in result.error.lower()

    def test_move_file_dst_denied(self, file_ops):
        result = file_ops.move_file("/tmp/src.txt", "~/.aws/credentials")
        assert result.error is not None
        assert "denied" in result.error.lower()

    def test_move_file_failure_path(self, mock_env):
        mock_env.execute.return_value = {"output": "No such file or directory", "returncode": 1}
        ops = ShellFileOperations(mock_env)
        result = ops.move_file("/tmp/nonexistent.txt", "/tmp/dest.txt")
        assert result.error is not None
        assert "Failed to move" in result.error



def _fenced_base64_reply(command: str, payload: bytes, rc: int = 0) -> str:
    """The reply shape ``_read_exact_bytes`` asks for: its per-call sentinel around the base64
    payload (and the file's ``wc -c`` when the command asks for it), then the read's exit status.
    Mirrors what the real shell emits, so a double stays honest about the fence the transport
    relies on."""
    import base64 as _b64
    import re as _re
    sentinel = _re.search(r"__HERMES_RB_[0-9a-f]+__", command).group(0)
    body = _b64.b64encode(payload).decode() if rc == 0 else ""
    size = f"{len(payload)}\n{sentinel}\n" if "wc -c <" in command else ""
    return f"{sentinel}\n{body}\n{sentinel}\n{size}{rc}\n"

class TestPatchReplacePostWriteVerification:
    """Tests for the post-write verification added in patch_replace.

    Confirms that a silent persistence failure (where write_file's command
    appears to succeed but the bytes on disk don't match new_content) is
    surfaced as an error instead of being reported as a successful patch.
    """

    def test_patch_replace_fails_when_file_not_persisted(self, mock_env):
        """write_file reports success but the re-read returns old content:
        patch_replace must return an error, not success-with-diff."""
        file_contents = {"/tmp/test/a.py": "hello world\n"}

        def side_effect(command, **kwargs):
            # the byte-exact read (base64 over the transport) — both the initial read and the verify read
            if "base64" in command and "wc -c <" in command:
                for path, contents in file_contents.items():
                    if path in command:
                        return {"output": _fenced_base64_reply(command, contents.encode()),
                                "returncode": 0}
                return {"output": "", "returncode": 1}
            # mkdir for parent dir
            if command.startswith("mkdir "):
                return {"output": "", "returncode": 0}
            # wc -c for byte count after write
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                for path, contents in file_contents.items():
                    if path in command:
                        return {"output": str(len(contents.encode())), "returncode": 0}
                return {"output": "0", "returncode": 0}
            # Everything else (including the write itself) pretends to succeed
            # but DOESN'T update file_contents — simulates silent failure
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace("/tmp/test/a.py", "hello", "hi")
        assert result.error is not None, (
            "Silent persistence failure must surface as error, got: "
            f"success={result.success}, diff={result.diff}"
        )
        assert "verification failed" in result.error.lower()
        assert "did not persist" in result.error.lower()

    def test_patch_replace_succeeds_when_file_persisted(self, mock_env):
        """Normal success path: write persists, verify read returns new bytes."""
        state = {"content": "hello world\n"}

        def side_effect(command, stdin_data=None, **kwargs):
            # A write is the only call that pipes content over stdin — key
            # on that behavioral signal rather than the exact write command,
            # which is an atomic temp-file + mv script (`set -e; ... mv ...`),
            # not a bare `cat > path`.
            if stdin_data is not None:
                state["content"] = stdin_data
                return {"output": "", "returncode": 0}
            if "base64 < " in command:  # byte-exact read
                return {"output": _fenced_base64_reply(command, state["content"].encode()), "returncode": 0}
            if command.startswith("cat "):  # read / verify
                return {"output": state["content"], "returncode": 0}
            if command.startswith("mkdir "):
                return {"output": "", "returncode": 0}
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": str(len(state["content"].encode())), "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace("/tmp/test/a.py", "hello", "hi")
        assert result.error is None, f"Unexpected error: {result.error}"
        assert result.success is True
        assert state["content"] == "hi world\n", f"File not actually updated: {state['content']!r}"

    def test_patch_replace_fails_when_verify_read_errors(self, mock_env):
        """If the verify-read step itself fails (exit code != 0), return an error."""
        call_count = {"read": 0}
        state = {"content": "hello world\n"}

        def side_effect(command, stdin_data=None, **kwargs):
            if stdin_data is not None:  # write (atomic temp-file + mv script)
                state["content"] = stdin_data
                return {"output": "", "returncode": 0}
            if "base64" in command and "wc -c <" in command:  # byte-exact read
                call_count["read"] += 1
                # First read (initial fetch) succeeds; second read (verify) fails
                if call_count["read"] == 1:
                    return {"output": _fenced_base64_reply(command, state["content"].encode()), "returncode": 0}
                return {"output": "", "returncode": 1}
            if command.startswith("mkdir "):
                return {"output": "", "returncode": 0}
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": str(len(state["content"].encode())), "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace("/tmp/test/a.py", "hello", "hi")
        assert result.error is not None
        assert "could not re-read" in result.error.lower()


# =========================================================================
# Git baseline check for write_file warning
# =========================================================================

class _DeletedTestGitBaselineCheck:
    """Removed May 2026 — these tests asserted on a ``_check_git_baseline``
    method that doesn't exist on ``ShellFileOperations`` (regression intro
    by a separate refactor). All 6 tests in the class fail with
    AttributeError on origin/main. Deleted wholesale per Teknium's
    instruction to keep CI green; reinstate them when the underlying
    helper is restored or replaced.
    """


# =========================================================================
# #1326 — patch_replace file-not-found preflight
# =========================================================================
# Before #1326, ``cat <path> 2>/dev/null`` swallowed WHY the read failed, so
# every miss (missing file / directory / permission error) collapsed to the
# identical generic "Failed to read file: {path}". That string classifies as
# ``read_error`` (never ``not_found``), so the agent never learned that
# ``write_file`` — not ``patch`` — is the right tool to create the missing
# file. File-not-found was the dominant patch-failure class (68% of errors).
# These tests pin the new distinct-classification behavior.


class TestPatchReplaceReadFailureClassification:
    """patch_replace must distinguish missing-file / directory / permission
    read failures and surface a create-on-miss hint, not a generic error."""

    def test_missing_file_classifies_as_not_found(self, mock_env):
        """A patch against a non-existent path must produce an error that
        ``classify_file_error`` maps to ``not_found`` (with a write_file
        recovery hint), NOT the old generic ``read_error``."""
        target = "/tmp/does_not_exist_xyz_1326.py"

        def side_effect(command, **kwargs):
            # The initial ``cat <path> 2>/dev/null`` fails (file absent).
            if command.startswith("cat ") and target in command:
                return {"output": "", "returncode": 1}
            # _diagnose_read_failure: ``test -e <path>`` → no (file absent).
            if command.startswith("test -e ") and target in command:
                return {"output": "no\n", "returncode": 0}
            # _suggest_similar_files lists the parent dir — empty here.
            if command.startswith("ls -1 "):
                return {"output": "", "returncode": 1}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace(target, "old", "new")
        assert result.error is not None
        # The message must carry "not found" so classify_file_error returns
        # error_class="not_found" (not "read_error").
        assert "not found" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] == "not_found"
        # Recovery must steer the agent toward write_file (create-on-miss).
        assert "write_file" in d["recovery"]

    def test_directory_target_returns_clear_error(self, mock_env):
        """Patching a directory must report 'is a directory', not a generic
        read failure or a misleading 'not found'."""
        target = "/tmp/some_dir_1326"

        def side_effect(command, **kwargs):
            # cat on a directory fails (EISDIR).
            if command.startswith("cat ") and target in command:
                return {"output": "", "returncode": 1}
            # _diagnose_read_failure: path exists.
            if command.startswith("test -e ") and target in command:
                return {"output": "yes\n", "returncode": 0}
            # ... and is a directory.
            if command.startswith("test -d ") and target in command:
                return {"output": "yes\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace(target, "old", "new")
        assert result.error is not None
        assert "directory" in result.error.lower()
        # Must NOT be classified as a plain read_error.
        d = result.to_dict()
        assert d["error_class"] != "read_error"

    def test_permission_denied_classifies_distinctly(self, mock_env):
        """A readable-path-but-unreadable-file failure should not collapse
        to 'not found'; it should mention permissions."""
        target = "/tmp/locked_1326.py"

        def side_effect(command, **kwargs):
            # cat fails (permission denied), but the file IS present.
            if command.startswith("cat ") and target in command:
                return {"output": "", "returncode": 1}
            # _diagnose_read_failure: exists → yes.
            if command.startswith("test -e ") and target in command:
                return {"output": "yes\n", "returncode": 0}
            # ... not a directory.
            if command.startswith("test -d ") and target in command:
                return {"output": "no\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.patch_replace(target, "old", "new")
        assert result.error is not None
        assert "permission" in result.error.lower()
        # Distinct from the old generic "Failed to read file".
        assert "failed to read file" != result.error.strip().lower()


# =========================================================================
# #1488 — read_file / read_file_raw error disambiguation
# =========================================================================
# Before #1488, read_file and read_file_raw used ``wc -c < path 2>/dev/null``
# with stderr suppressed, then routed ALL non-zero exits to
# _suggest_similar_files — which returns a "File not found" error regardless
# of the actual cause. This meant permission-denied and directory errors were
# misclassified as not_found, causing the agent to blind-retry instead of
# fixing permissions or choosing a different tool. 102 failures/7d (42
# permission-denied + 60 "other") traced to this single root cause.
# The fix routes the failure through _diagnose_read_failure (already used by
# patch_replace since #1326), which probes with test -e / test -d to
# disambiguate not-found / directory / permission-denied.


class TestReadFileErrorDisambiguation:
    """read_file and read_file_raw must distinguish not-found, directory,
    and permission-denied failures instead of collapsing all to 'not found'."""

    def test_read_file_permission_denied_classifies_as_permission(self, mock_env):
        """A file that exists but is unreadable must surface 'permission'
        so classify_file_error routes to the permission recovery, not
        not_found."""
        target = "/tmp/locked_1488.txt"

        def side_effect(command, **kwargs):
            # wc -c fails (permission denied), stderr suppressed.
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": "", "returncode": 1}
            # _diagnose_read_failure: test -e → yes (file exists).
            if command.startswith("test -e "):
                return {"output": "yes\n", "returncode": 0}
            # test -d → no (not a directory).
            if command.startswith("test -d "):
                return {"output": "no\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file(target)
        assert result.error is not None
        assert "permission" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] == "permission"

    def test_read_file_directory_classifies_distinctly(self, mock_env):
        """Reading a directory must report 'directory', not 'not found'."""
        target = "/tmp/some_dir_1488"

        def side_effect(command, **kwargs):
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": "", "returncode": 1}
            if command.startswith("test -e "):
                return {"output": "yes\n", "returncode": 0}
            if command.startswith("test -d "):
                return {"output": "yes\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file(target)
        assert result.error is not None
        assert "directory" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] != "not_found"

    def test_read_file_not_found_still_suggests(self, mock_env):
        """A genuinely missing file must still get the not_found class with
        similar-file suggestions — the old behavior is preserved for the
        actual not-found case."""
        target = "/tmp/missing_1488.py"

        def side_effect(command, **kwargs):
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": "", "returncode": 1}
            # _diagnose_read_failure: test -e → no (file absent).
            if command.startswith("test -e "):
                return {"output": "no\n", "returncode": 0}
            # _suggest_similar_files: ls -1 of parent dir — empty.
            if command.startswith("ls -1 "):
                return {"output": "", "returncode": 1}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file(target)
        assert result.error is not None
        assert "not found" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] == "not_found"

    def test_read_file_raw_permission_denied_classifies_as_permission(self, mock_env):
        """read_file_raw must also disambiguate permission-denied."""
        target = "/tmp/locked_raw_1488.txt"

        def side_effect(command, **kwargs):
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": "", "returncode": 1}
            if command.startswith("test -e "):
                return {"output": "yes\n", "returncode": 0}
            if command.startswith("test -d "):
                return {"output": "no\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file_raw(target)
        assert result.error is not None
        assert "permission" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] == "permission"

    def test_read_file_raw_directory_classifies_distinctly(self, mock_env):
        """read_file_raw on a directory must report 'directory', not 'not found'."""
        target = "/tmp/raw_dir_1488"

        def side_effect(command, **kwargs):
            if command.startswith("if [ -f ") or command.startswith("wc -c"):
                return {"output": "", "returncode": 1}
            if command.startswith("test -e "):
                return {"output": "yes\n", "returncode": 0}
            if command.startswith("test -d "):
                return {"output": "yes\n", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = ShellFileOperations(mock_env)
        result = ops.read_file_raw(target)
        assert result.error is not None
        assert "directory" in result.error.lower()
        d = result.to_dict()
        assert d["error_class"] != "not_found"


class TestAtomicWriteNewFilePermissions:
    """_atomic_write should apply umask-default perms to new files (not 0600)."""

    @pytest.mark.parametrize("test_umask", [0o022, 0o002, 0o077])
    def test_new_file_gets_umask_default_permissions(self, tmp_path, test_umask):
        """Newly created file should get umask-computed perms, not mktemp's 0600.

        Uses a real subprocess so the shell script actually runs.
        """
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        dest = tmp_path / "new_file.txt"
        assert not dest.exists()

        old_umask = os.umask(test_umask)
        try:
            result = ops.write_file(str(dest), "test content\n")
        finally:
            os.umask(old_umask)

        assert result.error is None, f"write failed: {result.error}"
        assert dest.read_text() == "test content\n"
        expected_mode = 0o666 & ~test_umask
        actual_mode = dest.stat().st_mode & 0o777
        assert actual_mode == expected_mode, (
            f"Expected mode {expected_mode:04o} (umask {test_umask:04o}), "
            f"got {actual_mode:04o}"
        )

    def test_overwrite_still_preserves_existing_mode(self, tmp_path):
        """The new-file branch must not disturb the overwrite path's
        mode preservation (e.g. an executable script stays 0755)."""
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        dest = tmp_path / "existing.sh"
        dest.write_text("#!/bin/sh\n")
        dest.chmod(0o755)

        result = ops.write_file(str(dest), "#!/bin/sh\necho updated\n")

        assert result.error is None, f"write failed: {result.error}"
        assert dest.read_text() == "#!/bin/sh\necho updated\n"
        assert dest.stat().st_mode & 0o777 == 0o755


class TestAtomicWriteThroughSymlink:
    """_atomic_write must edit a symlink's target, not replace the link.

    Regression: the temp-file + ``mv`` swap replaced the symlink itself with a
    plain file, orphaning the real target and destroying the link (data-loss).
    """

    def test_write_follows_symlink_and_preserves_link(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        real = tmp_path / "real.txt"
        link = tmp_path / "link.txt"
        real.write_text("original\n")
        link.symlink_to(real)

        result = ops.write_file(str(link), "newcontent\n")

        assert result.error is None, f"write failed: {result.error}"
        # The link must survive as a symlink...
        assert link.is_symlink(), "symlink was replaced by a plain file"
        # ...and the real target must carry the new content.
        assert real.read_text() == "newcontent\n"
        assert os.path.realpath(link) == str(real)

    def test_write_through_broken_symlink_falls_back(self, tmp_path):
        """A broken link resolves through readlink -f and creates the target."""
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        target = tmp_path / "target.txt"
        link = tmp_path / "broken.lnk"
        link.symlink_to(target)  # target does not exist yet

        result = ops.write_file(str(link), "data\n")

        assert result.error is None, f"write failed: {result.error}"
        assert target.exists()
        assert target.read_text() == "data\n"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
class TestWriteRefusesNonRegularTarget:
    """write_file / move_file must never swap a special file for a plain one.

    Regression: an agent called write_file on /dev/null; the temp + ``mv -f``
    replaced the device with a regular file, and the next restart of
    systemd-resolved failed (226/NAMESPACE), taking host DNS down. A FIFO
    stands in for the device node (mknod needs root).
    """

    def test_write_refuses_fifo(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path), include_stderr=True))
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)

        result = ops.write_file(str(fifo), "data\n")

        assert result.error is not None
        assert "not a regular file" in result.error
        assert fifo.is_fifo(), "FIFO was replaced by a plain file"
        assert not list(tmp_path.glob(".hermes-tmp.*"))

    def test_write_refuses_fifo_behind_symlink(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        link = tmp_path / "out.log"
        link.symlink_to(fifo)

        result = ops.write_file(str(link), "data\n")

        assert result.error is not None
        assert fifo.is_fifo()
        assert link.is_symlink()

    def test_write_refuses_directory(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        target = tmp_path / "subdir"
        target.mkdir()

        result = ops.write_file(str(target), "data\n")

        assert result.error is not None
        assert list(target.iterdir()) == [], "temp file was moved into the directory"

    def test_move_refuses_fifo_destination(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path), include_stderr=True))
        src = tmp_path / "src.txt"
        src.write_text("data\n")
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)

        result = ops.move_file(str(src), str(fifo))

        assert result.error is not None
        assert "device, FIFO or socket" in result.error
        assert fifo.is_fifo()
        assert src.read_text() == "data\n"

    def test_move_into_directory_refuses_fifo_with_same_name(self, tmp_path):
        """``mv src dir`` lands on ``dir/<basename src>`` — the /dev bypass."""
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path), include_stderr=True))
        src = tmp_path / "pipe"
        src.write_text("data\n")
        dest = tmp_path / "devdir"
        dest.mkdir()
        os.mkfifo(dest / "pipe")

        result = ops.move_file(str(src), str(dest))

        assert result.error is not None
        assert (dest / "pipe").is_fifo()
        assert src.read_text() == "data\n"

    def test_move_onto_symlink_to_fifo_replaces_link_only(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        src = tmp_path / "src.txt"
        src.write_text("data\n")
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        link = tmp_path / "link"
        link.symlink_to(fifo)

        result = ops.move_file(str(src), str(link))

        assert result.error is None, f"move failed: {result.error}"
        assert link.read_text() == "data\n"
        assert fifo.is_fifo()

    def test_move_into_directory_still_works(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        src = tmp_path / "src.txt"
        src.write_text("data\n")
        dest = tmp_path / "dest"
        dest.mkdir()

        result = ops.move_file(str(src), str(dest))

        assert result.error is None, f"move failed: {result.error}"
        assert (dest / "src.txt").read_text() == "data\n"


class TestReadNonUtf8IsBinary:
    """Non-UTF-8 content must be flagged binary, not returned as lossy text.

    Regression: the terminal env decodes stdout with errors="replace", turning
    every non-UTF-8 byte into U+FFFD before _is_likely_binary sees it. U+FFFD is
    "printable", so the non-printable ratio never caught it, and a
    read→edit→write round-trip would overwrite the original bytes with mojibake.
    """

    def test_replacement_char_sample_flagged_binary(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        # A latin-1 file decoded with errors="replace" yields U+FFFD chars.
        lossy_sample = "caf\ufffd r\ufffdsum\ufffd\n"
        assert ops._is_likely_binary("notes.txt", lossy_sample) is True

    def test_plain_utf8_text_not_flagged(self, tmp_path):
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        # Proper UTF-8 (including non-ASCII) must still read as text.
        assert ops._is_likely_binary("notes.txt", "café résumé\nsecond\n") is False


class TestReadFileSedFailureEnrichment:
    """#2333: when sed fails after wc -c succeeded, the error must carry a
    concrete category (permission/directory/missing) — not opaque 'other'.
    """

    def test_sed_failure_produces_diagnosed_error(self, tmp_path):
        """A file that passes wc -c but fails sed should get _diagnose_read_failure."""
        ops = ShellFileOperations(make_real_subprocess_env(str(tmp_path)))
        # Create a file, then make it unreadable (chmod 000)
        f = tmp_path / "noperm.txt"
        f.write_text("content\n")
        f.chmod(0o000)
        try:
            result = ops.read_file(str(f))
            # Should NOT be the opaque "Failed to read file" message
            assert result.error is not None
            # Should contain a diagnostic category (permission, not found, etc.)
            assert "Failed to read file:" not in result.error
        finally:
            f.chmod(0o644)


# =========================================================================
# Byte-layer binary detection (#80308 class: CJK/multibyte text flagged
# binary because the byte-boundary sample manufactured U+FFFD in transit)
# =========================================================================

class TestByteLayerBinaryDetection:
    """Regression suite for the misclassification class behind #80308.

    Fragment reports/fixes each caught one member: #80261, #80250, #80188,
    #80349, #79834, #79534, #79408. The boundary contract: text = valid
    UTF-8 allowing one incomplete multibyte sequence at the sample's end;
    NUL or mid-stream invalid UTF-8 = read-only.
    """

    # --- unit: _is_likely_binary_bytes -----------------------------------

    def test_cjk_text_cut_mid_character_is_text(self, file_ops):
        # 999 ASCII bytes + a 3-byte CJK char cut after its first byte —
        # exactly what `head -c 1000` does to a CJK file.
        sample = (b"a" * 999 + "中".encode())[:1000]
        assert sample[-1:] != b"a"  # the cut really is mid-character
        assert file_ops._is_likely_binary_bytes(sample) is False


    def test_emoji_cut_at_boundary_is_text(self, file_ops):
        # 4-byte sequence cut after 2 bytes.
        sample = (b"x" * 998 + "🎉".encode())[:1000]
        assert file_ops._is_likely_binary_bytes(sample) is False

    def test_utf8_bom_is_text(self, file_ops):
        assert file_ops._is_likely_binary_bytes(b"\xef\xbb\xbfhello") is False

    def test_file_containing_real_replacement_char_is_text(self, file_ops):
        # A log file that legitimately stores U+FFFD is valid UTF-8. The old
        # text-layer check could not tell it from transport damage.
        assert file_ops._is_likely_binary_bytes("log: \ufffd bad byte\n".encode("utf-8")) is False

    def test_nul_byte_is_binary(self, file_ops):
        assert file_ops._is_likely_binary_bytes(b"MZ\x00\x01text") is True


    def test_latin1_text_stays_read_only(self, file_ops):
        # Mid-stream invalid UTF-8 (0xE9 = latin-1 é). Reading it through the
        # replace-decoding transport would mojibake a read→edit→write
        # round-trip, so it must stay flagged (the old check's guarantee).
        assert file_ops._is_likely_binary_bytes(b"caf\xe9 au lait, plus padding") is True

    def test_empty_sample_is_text(self, file_ops):
        assert file_ops._is_likely_binary_bytes(b"") is False


    def test_truncated_garbage_tail_after_invalid_prefix_is_binary(self, file_ops):
        # Error near the end but the prefix itself is not clean UTF-8.
        assert file_ops._is_likely_binary_bytes(b"\xff\xfe" + b"a" * 10 + b"\xe4") is True

    # --- transport: _sample_file_bytes ------------------------------------

    def test_sample_decodes_base64_transport(self, mock_env):
        payload = ("汉字" * 400).encode("utf-8")[:1000]
        mock_env.execute.side_effect = lambda command, **kwargs: {
            "output": _fenced_base64_reply(command, payload), "returncode": 0}
        ops = ShellFileOperations(mock_env)
        assert ops._sample_file_bytes("/tmp/x.txt") == payload

    def test_sample_falls_back_on_non_base64_output(self, mock_env):
        mock_env.execute.return_value = {"output": "not base64 at all!!", "returncode": 0}
        ops = ShellFileOperations(mock_env)
        assert ops._sample_file_bytes("/tmp/x.txt") is None

    def test_sample_falls_back_on_nonzero_exit(self, mock_env):
        mock_env.execute.return_value = {"output": "", "returncode": 127}
        ops = ShellFileOperations(mock_env)
        assert ops._sample_file_bytes("/tmp/x.txt") is None

    # --- integration: read_file over the mocked terminal ------------------

    def _dispatch(self, cjk_bytes):
        def side_effect(command, **kwargs):
            m = READ_SENTINEL_RE.search(command)
            if m:
                return {
                    "output": compound_read_output(
                        m.group(0),
                        size=len(cjk_bytes),
                        sample=cjk_bytes[:1000],
                        content=cjk_bytes.decode("utf-8", errors="replace"),
                        total_lines=1,
                    ),
                    "returncode": 0,
                }
            return {"output": "", "returncode": 0}

        return side_effect

    def test_read_file_returns_cjk_content_instead_of_binary_error(self, mock_env):
        content = ("汉字测试" * 300).encode("utf-8")  # > 1000 bytes, cut mid-char
        mock_env.execute.side_effect = self._dispatch(content)
        ops = ShellFileOperations(mock_env)
        result = ops.read_file("/tmp/notes-中文.txt")
        assert result.is_binary is False
        assert result.error is None
        assert "汉字测试" in (result.content or "")

    def test_read_file_still_blocks_nul_binaries(self, mock_env):
        content = b"\x7fELF\x00\x00binarybinary" + b"\x00" * 100
        mock_env.execute.side_effect = self._dispatch(content)
        ops = ShellFileOperations(mock_env)
        result = ops.read_file("/tmp/a.out")
        assert result.is_binary is True



class TestEscapeNativeToolArg:
    """Regression tests for _escape_native_tool_arg (Windows native-binary paths).

    Live failure (Windows, Aug 2026): search_files passed rg the MSYS form
    (/c/Users/...) that _escape_shell_arg produces, but Hermes sets
    MSYS_NO_PATHCONV=1 / MSYS2_ARG_CONV_EXCL=* for its bash subprocesses,
    so nothing converted the path back for the native (winget) ripgrep
    binary — every search on a drive-letter path failed with
    "The system cannot find the path specified. (os error 3)". Native
    Windows binaries need C:/... (forward-slash native), which bash also
    passes through untouched.
    """

    def _ops(self, mock_env):
        return ShellFileOperations(mock_env)

    @pytest.mark.platforms("windows")
    def test_windows_native_path_kept_native(self, mock_env):
        ops = self._ops(mock_env)
        out = ops._escape_native_tool_arg(r"C:\Users\alice\project")
        assert out == "'C:/Users/alice/project'"

    @pytest.mark.platforms("windows")
    def test_msys_path_translated_back_to_native(self, mock_env):
        ops = self._ops(mock_env)
        out = ops._escape_native_tool_arg("/c/Users/alice/project")
        assert out == "'C:/Users/alice/project'"

    @pytest.mark.platforms("windows")
    def test_posix_path_untouched_on_windows(self, mock_env):
        """Multi-segment POSIX paths (/home/x, /tmp/y) are not drive paths."""
        ops = self._ops(mock_env)
        assert ops._escape_native_tool_arg("/tmp/workdir") == "'/tmp/workdir'"

    @pytest.mark.platforms("windows")
    def test_rg_content_search_uses_native_form(self, mock_env):
        """The call site, not just the helper: search must hand the native rg
        binary C:/..., never the MSYS /c/... form (the live os-error-3 failure)."""
        commands = []

        def side_effect(command, **kwargs):
            commands.append(command)
            if "test -e" in command:
                return {"output": "exists", "returncode": 0}
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = self._ops(mock_env)
        ops.search("needle", path=r"C:\Users\alice\project")
        rg_cmds = [c for c in commands if "rg " in c or c.startswith("rg")]
        assert rg_cmds, f"no rg command captured in: {commands}"
        assert any("'C:/Users/alice/project'" in c for c in rg_cmds), rg_cmds
        assert all("/c/Users" not in c for c in rg_cmds), rg_cmds

    @pytest.mark.platforms("windows")
    def test_shell_linter_uses_native_form(self, mock_env):
        """_check_lint must hand node/python/etc. the native C:/ path.

        Regression for the double-prefix failure (#84303): node given the
        MSYS /c/Users/... form resolves it as C:\\c\\Users\\... and every
        .js write reports a phantom ENOENT lint error.
        """
        commands = []

        def side_effect(command, **kwargs):
            commands.append(command)
            if "command -v" in command:
                return {"output": "yes", "returncode": 0}
            return {"output": "", "returncode": 0}

        mock_env.execute.side_effect = side_effect
        ops = self._ops(mock_env)
        result = ops._check_lint(r"C:\Users\alice\app\main.js")
        assert result.skipped is False
        node_cmds = [c for c in commands if "node --check" in c]
        assert node_cmds, f"no node command captured in: {commands}"
        assert "'C:/Users/alice/app/main.js'" in node_cmds[0]
        assert "/c/Users" not in node_cmds[0]
