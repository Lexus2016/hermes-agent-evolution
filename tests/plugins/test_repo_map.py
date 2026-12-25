"""Tests for the bundled ``repo_map`` plugin (``plugins/repo_map/``).

Ported from the fork's ``tools/repo_map.py`` and ``tests/tools/test_repo_map.py``. Every case loads the
plugin through the process plugin manager from a temp ``HERMES_HOME`` that does not list it in
``plugins.enabled``, then calls the tool through ``model_tools.handle_function_call``, the path the agent loop takes. Assertions
read the tool's JSON output, not the plugin's internals.
"""

import json
from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli import plugins

PLUGIN = "repo_map"


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Load the plugin that ships in plugins/, not a stub bundled dir.
    monkeypatch.delenv("HERMES_BUNDLED_PLUGINS", raising=False)
    return home


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return root


def _discover(home: Path, config: dict):
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins()
    return plugins.get_plugin_manager()


@pytest.fixture
def repo_map_on(hermes_home):
    manager = _discover(hermes_home, {"plugins": {"enabled": ["disk-cleanup"]}})
    yield manager
    plugins._reset_plugin_managers_for_tests()


def _write(root: Path, rel: str, content: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _call(args: dict, name: str = PLUGIN) -> dict:
    import model_tools

    raw = model_tools.handle_function_call(
        name, args, task_id="task-1", session_id="session-1", tool_call_id="call-1",
    )
    return json.loads(raw)


class TestPluginLoading:
    def test_unlisted_bundled_plugin_loads_and_registers_its_tool(self, repo_map_on):
        [row] = [p for p in repo_map_on.list_plugins() if p["name"] == PLUGIN]
        assert row["enabled"] is True, row
        assert row["source"] == "bundled", row
        assert not row["error"], row
        assert row["tools"] == 1, row

    def test_tool_is_registered_into_the_file_toolset(self, repo_map_on):
        from tools.schemas import get_tool_definitions

        # Raw registry view, before Tool Search rewrites the list. The fork's tool lived in ``file``.
        raw = get_tool_definitions(
            enabled_toolsets=["file"], quiet_mode=True, skip_tool_search_assembly=True
        )
        assert PLUGIN in {d["function"]["name"] for d in raw}

    def test_plugins_disabled_keeps_it_unloaded(self, hermes_home, repo):
        manager = _discover(hermes_home, {"plugins": {"disabled": [PLUGIN]}})
        [row] = [p for p in manager.list_plugins() if p["name"] == PLUGIN]
        assert row["enabled"] is False, row
        assert "Unknown tool" in _call({"path": str(repo)})["error"]


class TestModelReach:
    def test_model_finds_and_runs_the_tool_through_tool_search(self, repo_map_on, repo):
        # Plugin tools are not core, so Tool Search defers them behind its bridge by default: the model
        # searches by name, then runs the tool via tool_call.
        _write(repo, "m.py", "def found():\n    pass\n")
        searched = _call({"queries": [PLUGIN]}, name="tool_search")
        matches = [m for group in searched["results"] for m in group["matches"]]
        assert PLUGIN in matches, searched

        call = {"calls": [{"name": PLUGIN, "arguments": {"path": str(repo)}}]}
        ran = _call(call, name="tool_call")
        assert {s["name"] for s in ran["symbols"]} == {"found"}


class TestSymbols:
    def test_symbols_carry_kind_file_and_line(self, repo_map_on, repo):
        _write(repo, "mod.py", (
            "def top_level_fn():\n"
            "    pass\n"
            "\n"
            "class Widget:\n"
            "    def method_a(self):\n"
            "        pass\n"
            "\n"
            "    def method_b(self):\n"
            "        pass\n"
            "\n"
            "async def fetch():\n"
            "    pass\n"
        ))
        by_name = {s["name"]: s for s in _call({"path": str(repo)})["symbols"]}

        def where(name):
            return by_name[name]["kind"], by_name[name]["line"]

        assert where("top_level_fn") == ("function", 1)
        assert where("Widget") == ("class", 4)
        assert where("Widget.method_a") == ("method", 5)
        assert where("Widget.method_b") == ("method", 8)
        assert where("fetch") == ("function", 11)
        assert by_name["fetch"]["file"] == "mod.py"

    def test_hot_symbol_ranks_before_cold_one(self, repo_map_on, repo):
        # ``hot`` is called three times across the tree; ``cold`` is never used.
        files = {
            "pkg/core.py": "def hot():\n    return 1\n\ndef cold():\n    return 0\n",
            "pkg/a.py": "from pkg.core import hot\n\ndef a():\n    return hot() + hot()\n",
            "pkg/b.py": "from pkg.core import hot\n\ndef b():\n    return hot()\n",
        }
        for rel, src in files.items():
            _write(repo, rel, src)
        symbols = _call({"path": str(repo)})["symbols"]
        names = [s["name"] for s in symbols]

        assert names.index("hot") < names.index("cold")
        hot = next(s for s in symbols if s["name"] == "hot")
        assert hot["ref_count"] == 3

    def test_max_symbols_caps_output_and_reports_truncation(self, repo_map_on, repo):
        source = "".join(f"def fn_{i}():\n    pass\n\n" for i in range(50))
        _write(repo, "many.py", source)
        full = _call({"path": str(repo), "max_symbols": 1000})
        capped = _call({"path": str(repo), "max_symbols": 10})

        assert len(full["symbols"]) == 50 and full["truncated"] is False
        assert len(capped["symbols"]) == 10 and capped["truncated"] is True
        assert capped["total_symbols"] == 50

    def test_unusable_arguments_fall_back_to_the_defaults(self, repo_map_on, repo, monkeypatch):
        _write(repo, "here.py", "def here():\n    pass\n")
        monkeypatch.chdir(repo)
        for args in ({"path": "", "max_symbols": 0}, {"max_symbols": "many"}, {"unknown": 1}):
            result = _call(args)
            assert {s["name"] for s in result["symbols"]} == {"here"}, (args, result)

    def test_non_python_and_unparseable_files_are_skipped(self, repo_map_on, repo):
        _write(repo, "good.py", "def good():\n    pass\n")
        _write(repo, "bad.py", "def bad(:\n    pass\n")
        _write(repo, "notes.txt", "def fake():\n    pass\n")
        _write(repo, "data.json", '{"def": "x"}')
        result = _call({"path": str(repo)})

        assert {s["name"] for s in result["symbols"]} == {"good"}
        # Both .py files are scanned; only good.py yields symbols.
        assert result["files_scanned"] == 2

    def test_excluded_dirs_are_not_scanned(self, repo_map_on, repo):
        _write(repo, "app.py", "def app():\n    pass\n")
        excluded = {
            ".git/hooks/x.py": "gitfn",
            "venv/lib/v.py": "venvfn",
            ".venv/lib/v2.py": "dotvenvfn",
            "node_modules/m.py": "nmfn",
            "__pycache__/c.py": "pycfn",
            "pkg.egg-info/e.py": "eggfn",
        }
        for rel, fn in excluded.items():
            _write(repo, rel, f"def {fn}():\n    pass\n")
        names = {s["name"] for s in _call({"path": str(repo)})["symbols"]}

        assert "app" in names
        assert names.isdisjoint(excluded.values())

    def test_defaults_to_the_current_directory(self, repo_map_on, repo, monkeypatch):
        _write(repo, "here.py", "def here():\n    pass\n")
        monkeypatch.chdir(repo)
        result = _call({})

        assert result["root"] == str(repo.resolve())
        assert {s["name"] for s in result["symbols"]} == {"here"}


class TestPathErrors:
    def test_missing_path_is_an_error_result(self, repo_map_on, tmp_path):
        result = _call({"path": str(tmp_path / "does_not_exist")})
        assert "does not exist" in result["error"]

    def test_file_path_is_an_error_result(self, repo_map_on, repo):
        f = _write(repo, "one.py", "x = 1\n")
        assert "not a directory" in _call({"path": str(f)})["error"]
