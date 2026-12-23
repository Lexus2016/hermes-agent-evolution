"""What ``hermes update`` applies for the evolution layer, run for real against temp Hermes homes.

The Turbo-Quant Memory install and every GitHub call are boundaries replaced everywhere; PM's
publication of a plugin selection is too, except in the test that exercises it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from cron.jobs import create_job, load_jobs, pause_job, remove_job, use_cron_store
from hermes_cli import evolution_layer_update as layer
from hermes_cli.config import load_config, save_config
from tests.pm.test_worker import _current_environment

pytest_plugins = ("tests.pm.test_worker",)

REPO_ROOT = Path(__file__).resolve().parents[2]

_CONFIG = "# owner note\nmodel:\n  default: probe-model\nplugins:\n  enabled: [disk-cleanup]\n"


def _make_home(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    return home


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = _make_home(tmp_path / "hermes-home")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_NO_TQMEMORY", "1")
    # No gh and no token: the registrar classifies GitHub as unwritable without any network call.
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    for name in ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PRIVATE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return root


@pytest.fixture(autouse=True)
def _commit_plugin_selection_without_building_an_environment(request, monkeypatch):
    if "pm_publishes" in request.node.name:
        return  # that test runs PM's real publication

    def admit(enabled, disabled, **_kwargs):
        cfg = load_config()
        cfg["plugins"] = {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        save_config(cfg)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)


def _plugins(home: Path) -> tuple[set, set]:
    import hermes_yaml as yaml

    section = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")).get("plugins") or {}
    return set(section.get("enabled") or []), set(section.get("disabled") or [])


def _jobs(home: Path) -> dict[str, dict]:
    with use_cron_store(home):
        return {job["name"]: job for job in load_jobs()}


def test_plugins_enabled_in_every_profile_and_no_jobs_without_opt_in(home):
    sibling = _make_home(home / "profiles" / "work")

    layer.apply_layer_update(REPO_ROOT)

    for profile in (home, sibling):
        assert {"audit_trail", "repo_map", "disk-cleanup"} <= _plugins(profile)[0]
        assert "probe-model" in (profile / "config.yaml").read_text(encoding="utf-8")
        assert _jobs(profile) == {}
        assert not (profile / "scripts").exists()


def test_pm_publishes_the_layer_plugins_for_every_profile(request, tmp_path, monkeypatch):
    request.getfixturevalue("client")  # before ``home``: PM's worker needs the real uv on PATH
    home = request.getfixturevalue("home")
    _current_environment(tmp_path, monkeypatch, [])
    sibling = _make_home(home / "profiles" / "work")

    layer.enable_layer_plugins()

    for profile in (home, sibling):
        assert _plugins(profile)[0] == {"audit_trail", "repo_map", "disk-cleanup"}
        text = (profile / "config.yaml").read_text(encoding="utf-8")
        assert "# owner note" in text and "probe-model" in text
    written = [(profile / "config.yaml").read_bytes() for profile in (home, sibling)]
    layer.enable_layer_plugins()
    assert [(profile / "config.yaml").read_bytes() for profile in (home, sibling)] == written


def test_a_later_disable_or_removal_is_never_overridden(home):
    layer.apply_layer_update(REPO_ROOT)
    cfg = load_config()
    cfg["plugins"] = {"enabled": ["disk-cleanup"], "disabled": ["audit_trail"]}  # repo_map removed by hand
    save_config(cfg)

    layer.apply_layer_update(REPO_ROOT)

    assert _plugins(home) == ({"disk-cleanup"}, {"audit_trail"})


def test_a_disable_made_before_the_first_run_wins(home):
    (home / "config.yaml").write_text("plugins:\n  enabled: []\n  disabled: [repo_map]\n", encoding="utf-8")

    layer.apply_layer_update(REPO_ROOT)

    assert _plugins(home) == ({"audit_trail"}, {"repo_map"})


def test_opted_in_profile_is_reconciled_by_the_real_registrar(home):
    sibling = _make_home(home / "profiles" / "work")
    with use_cron_store(sibling):
        create_job(prompt="sync", schedule="0 8 * * 0", name="evolution-upstream-sync")

    layer.apply_layer_update(REPO_ROOT)

    jobs = _jobs(sibling)
    assert jobs["evolution-upstream-sync"]["enabled"] is False
    assert "evolution-watchdog" in jobs
    assert jobs["evolution-watchdog"]["enabled"] is True
    assert (sibling / "scripts" / "evolution_watchdog.py").is_file()
    assert _jobs(home) == {}


def test_a_profile_with_cron_jobs_gets_only_the_autopause_job(home):
    sibling = _make_home(home / "profiles" / "work")
    with use_cron_store(sibling):
        create_job(prompt="digest", schedule="0 8 * * *", name="daily-digest")

    layer.apply_layer_update(REPO_ROOT)
    layer.apply_layer_update(REPO_ROOT)  # the job itself must not read as a pipeline opt-in

    assert set(_jobs(sibling)) == {"daily-digest", layer.AUTOPAUSE_JOB}
    job = _jobs(sibling)[layer.AUTOPAUSE_JOB]
    assert job["no_agent"] is True and job["enabled"] is True
    assert [path.name for path in (sibling / "scripts").iterdir()] == [job["script"]]
    assert _jobs(home) == {}


@pytest.mark.parametrize("opted_in", [False, True])
def test_a_paused_or_removed_autopause_job_stays_that_way(home, opted_in):
    with use_cron_store(home):
        create_job(prompt="digest", schedule="0 8 * * *", name="daily-digest")
        if opted_in:
            create_job(prompt="sync", schedule="0 8 * * 0", name="evolution-upstream-sync")
    layer.apply_layer_update(REPO_ROOT)

    with use_cron_store(home):
        pause_job(layer.AUTOPAUSE_JOB, reason="owner")
    layer.apply_layer_update(REPO_ROOT)
    assert _jobs(home)[layer.AUTOPAUSE_JOB]["enabled"] is False

    with use_cron_store(home):
        remove_job(layer.AUTOPAUSE_JOB)
    layer.apply_layer_update(REPO_ROOT)
    assert layer.AUTOPAUSE_JOB not in _jobs(home)


def test_a_failing_step_prints_one_line_and_the_rest_still_runs(home, monkeypatch, capsys):
    def refuse(*_args, **_kwargs):
        raise RuntimeError("resolver offline\nsecond line")

    ran = []
    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", refuse)
    monkeypatch.setattr(layer, "reconcile_evolution_cron", ran.append)

    layer.apply_layer_update(REPO_ROOT)

    out = capsys.readouterr().out
    assert "enabling plugins for active profile failed: resolver offline" in out
    assert "second line" not in out
    assert ran == [REPO_ROOT]
    assert not (home / layer.PLUGIN_MARKER).exists()  # retried by the next update


def test_a_checkout_without_the_layer_is_left_alone(home, tmp_path):
    before = (home / "config.yaml").read_bytes()

    layer.apply_layer_update(tmp_path / "plain-checkout")

    assert (home / "config.yaml").read_bytes() == before


def test_tqmemory_registration_keeps_the_config(home):
    from hermes_cli.tqmemory_setup import _register_in_config_file

    config = home / "config.yaml"

    assert _register_in_config_file(config, "/opt/turbo-memory-mcp") is True
    assert _register_in_config_file(config, "/opt/turbo-memory-mcp") is False
    text = config.read_text(encoding="utf-8")
    assert "# owner note" in text and "probe-model" in text and "tqmemory" in text


def _registrar():
    path = REPO_ROOT / "scripts" / "register_evolution_cron.py"
    spec = importlib.util.spec_from_file_location("register_evolution_cron_lookup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", ["bin/python", "Scripts/python.exe"])
def test_registrar_uses_the_selected_environment(tmp_path, monkeypatch, relative):
    python = tmp_path / "generation" / relative
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    python.chmod(0o755)
    monkeypatch.setattr("hermes_cli.runtime_paths.selected_venv", lambda _root: tmp_path / "generation")

    assert _registrar()._find_venv_python(tmp_path) == str(python)


def test_registrar_does_not_fall_back_when_the_selection_is_broken(tmp_path, monkeypatch):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    python.chmod(0o755)

    def broken(_root):
        raise RuntimeError("dependency environment is missing")

    monkeypatch.setattr("hermes_cli.runtime_paths.selected_venv", broken)

    assert _registrar()._find_venv_python(tmp_path) is None
