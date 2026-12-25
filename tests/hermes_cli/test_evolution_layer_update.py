"""What ``hermes update`` applies for the evolution layer, run for real against temp Hermes homes.

The Turbo-Quant Memory install and every GitHub call are boundaries replaced everywhere.
"""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path
import sqlite3

import pytest

from cron.jobs import create_job, load_jobs, pause_job, remove_job, use_cron_store
from hermes_cli import evolution_layer_update as layer
from hermes_cli import main as cli
from hermes_cli import source_completion, source_stamp, update_cmd, update_cmd_config, update_completion
from hermes_cli import update_launch_files, venv_sync
from hermes_cli import backup_atomic
from hermes_cli.backup import create_quick_snapshot, list_quick_snapshots
from hermes_cli.update_finish import finish_update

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


def _jobs(home: Path) -> dict[str, dict]:
    with use_cron_store(home):
        return {job["name"]: job for job in load_jobs()}


def test_no_jobs_and_no_config_change_without_opt_in(home):
    sibling = _make_home(home / "profiles" / "work")

    layer.apply_layer_update(REPO_ROOT)

    for profile in (home, sibling):
        assert (profile / "config.yaml").read_text(encoding="utf-8") == _CONFIG
        assert _jobs(profile) == {}
        assert not (profile / "scripts").exists()


def _kept(home: Path) -> list[Path]:
    root = home / layer.BACKUP_DIR
    return sorted(root.iterdir()) if root.is_dir() else []


def _set_state(home: Path, config: int, schema: int) -> None:
    """A fork client runs 56/34; the layer release migrates to 61/35."""
    (home / "config.yaml").write_text(
        f"_config_version: {config}\nupdates:\n  pre_update_backup: false\n{_CONFIG}", encoding="utf-8")
    with contextlib.closing(sqlite3.connect(home / "state.db")) as db, db:
        db.execute("PRAGMA journal_mode=WAL")  # as the real store: the check opens it read-only
        db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        db.execute("DELETE FROM schema_version")
        db.execute("INSERT INTO schema_version VALUES (?)", (schema,))


def _versions(root: Path) -> tuple[int, int]:
    stamp = (root / "config.yaml").read_text(encoding="utf-8").splitlines()[0].partition(":")[2]
    with contextlib.closing(sqlite3.connect(root / "state.db")) as db:
        return int(stamp), db.execute("SELECT version FROM schema_version").fetchone()[0]


@pytest.fixture
def profiles(home):
    """A fork client with two profiles and pre-update backups off."""
    both = (home, _make_home(home / "profiles" / "work"))
    for profile in both:
        _set_state(profile, 56, 34)
    return both


@pytest.fixture
def checkout(tmp_path):
    """A layer checkout that the update's stamp and marker writes may touch."""
    root = tmp_path / "checkout"
    (root / "cron" / "evolution").mkdir(parents=True)
    return root


def _current_updater(checkout, monkeypatch, migrate):
    """``update_completion``: *migrate* stands for the gateway resumed before the build."""
    monkeypatch.setattr(cli, "PROJECT_ROOT", cli.PROJECT_ROOT)
    monkeypatch.setattr(update_cmd_config, "_LAST_SIBLING_SNAPSHOTS", {})
    monkeypatch.setattr(update_cmd, "_sweep_bytecode_after_update", lambda _branch: None)
    monkeypatch.setattr(update_launch_files, "refresh_launch_files", migrate)
    monkeypatch.setattr(venv_sync, "clear_completion", lambda _root: None)

    def tail(_root, *, after_dependencies, **_kwargs):
        after_dependencies()
        return True

    monkeypatch.setattr(source_completion, "complete_source_checkout", tail)
    assert update_completion._complete_selected({
        "source": str(checkout), "branch": "main", "sibling_snapshots": {}, "plan": None,
        "desktop": False, "assume_yes": True, "gateway_mode": False, "snapshot_id": None,
        "pre_update_version": None, "windows_resume": None, "no_gateway_restart": True,
    })


def _historical_updater(checkout, monkeypatch, migrate):
    """``update_finish``, reached from a pre-PM updater: maintenance migrates."""
    monkeypatch.setattr(update_cmd, "_run_post_update_maintenance", lambda **_kwargs: migrate() or True)
    monkeypatch.setattr(update_cmd, "_restart_gateway_fleet_after_update", lambda *_args: None)
    monkeypatch.setattr(update_cmd, "_resume_windows_gateways_and_merge_outcome", lambda *_args: None)
    monkeypatch.setattr(update_cmd, "_verify_fleet_after_update", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(source_stamp, "write_source_stamp", lambda _root: None)
    monkeypatch.setattr(update_launch_files, "refresh_launch_files", lambda: None)
    monkeypatch.setattr(venv_sync, "clear_completion", lambda _root: None)
    finish_update(root=checkout, assume_yes=True, gateway_mode=False, pre_update_snapshot_id=None,
                  had_desktop_app_before_update=False, pre_update_version=None, plan=None,
                  windows_resume=None)


@pytest.mark.parametrize("update", [_current_updater, _historical_updater])
def test_both_updaters_copy_the_state_before_it_is_migrated(profiles, checkout, monkeypatch, capsys, update):
    def migrate():
        for profile in profiles:
            _set_state(profile, 61, 35)

    update(checkout, monkeypatch, migrate)

    assert capsys.readouterr().out.count("saved the pre-layer state") == len(profiles)
    for profile in profiles:
        assert _versions(profile) == (61, 35)
        [copy] = _kept(profile)
        assert _versions(copy) == (56, 34)
        assert (copy / "manifest.json").is_file()


def test_the_copy_is_taken_once_and_costs_no_other_snapshot(profiles):
    home = profiles[0]
    stale = create_quick_snapshot(label="pre-update")  # from before backups were turned off
    (home / ".env").write_text("CURRENT=1\n", encoding="utf-8")
    manual = create_quick_snapshot(label="manual")

    layer.take_pre_layer_copy(REPO_ROOT)
    [copy] = _kept(home)
    (home / ".env").write_text("LATER=1\n", encoding="utf-8")
    layer.take_pre_layer_copy(REPO_ROOT)  # still unmigrated: the first copy stays the only one

    assert _kept(home) == [copy]
    assert (copy / ".env").read_text(encoding="utf-8") == "CURRENT=1\n"
    assert [meta["id"] for meta in list_quick_snapshots()] == sorted([stale, manual], reverse=True)


@pytest.mark.parametrize("state", [(61, 35), (61, 34), (56, 35)])
def test_a_migrated_state_is_never_taken_as_the_pre_layer_copy(home, monkeypatch, capsys, state):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    # A later release knows higher versions; that must not make this state look old again.
    monkeypatch.setitem(DEFAULT_CONFIG, "_config_version", 99)
    _set_state(home, *state)
    create_quick_snapshot(label="pre-update")  # what the NEXT update finds: already migrated

    layer.apply_layer_update(REPO_ROOT)
    layer.apply_layer_update(REPO_ROOT)

    assert _kept(home) == []
    assert capsys.readouterr().out.count("already migrated") == 1


def test_a_tail_no_hook_preceded_keeps_the_unmigrated_pre_update_snapshot(home):
    _set_state(home, 56, 34)
    snapshot = create_quick_snapshot(label="pre-update")
    _set_state(home, 61, 35)

    layer.apply_layer_update(REPO_ROOT)

    assert [path.name for path in _kept(home)] == [snapshot]
    assert _versions(_kept(home)[0]) == (56, 34)


def test_a_copy_that_could_not_be_moved_is_still_kept_after_the_migration(home, monkeypatch):
    publish = backup_atomic.publish_private_tree

    def cross_device(source: Path, target: Path) -> None:
        if target.parent.name == layer.BACKUP_DIR and source.parent.name == "state-snapshots":
            raise OSError("cross-device link")
        publish(source, target)

    _set_state(home, 56, 34)
    monkeypatch.setattr(backup_atomic, "publish_private_tree", cross_device)
    layer.take_pre_layer_copy(REPO_ROOT)
    assert _kept(home) == []
    _set_state(home, 61, 35)

    layer.apply_layer_update(REPO_ROOT)

    [copy] = _kept(home)
    assert _versions(copy) == (56, 34)


def test_a_database_over_the_cap_is_named_as_missing_from_the_copy(home, monkeypatch, capsys):
    from hermes_cli import update_cmd_maint

    _set_state(home, 56, 34)
    monkeypatch.setattr(update_cmd_maint, "_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE", 1024)

    layer.take_pre_layer_copy(REPO_ROOT)

    assert "without state.db" in capsys.readouterr().out
    assert (_kept(home)[0] / "config.yaml").is_file()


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
        raise OSError("disk full\nsecond line")

    _set_state(home, 56, 34)
    ran = []
    monkeypatch.setattr(backup_atomic, "publish_private_tree", refuse)
    monkeypatch.setattr(layer, "reconcile_evolution_cron", ran.append)

    layer.apply_layer_update(REPO_ROOT)

    out = capsys.readouterr().out
    assert "pre-layer backup for active profile failed: disk full" in out
    assert "second line" not in out
    assert ran == [REPO_ROOT]
    assert not (home / layer.BACKUP_MARKER).exists()  # retried by the next update
    assert _kept(home) == []


def test_a_checkout_without_the_layer_is_left_alone(home, tmp_path):
    before = (home / "config.yaml").read_bytes()

    layer.take_pre_layer_copy(tmp_path / "plain-checkout")
    layer.apply_layer_update(tmp_path / "plain-checkout")

    assert (home / "config.yaml").read_bytes() == before
    assert _kept(home) == []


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
    monkeypatch.setattr("pm.environments.selected_venv", lambda _root: tmp_path / "generation")

    assert _registrar()._find_venv_python(tmp_path) == str(python)


def test_registrar_does_not_fall_back_when_the_selection_is_broken(tmp_path, monkeypatch):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    python.chmod(0o755)

    def broken(_root):
        raise RuntimeError("dependency environment is missing")

    monkeypatch.setattr("pm.environments.selected_venv", broken)

    assert _registrar()._find_venv_python(tmp_path) is None


def test_autopause_job_name_does_not_opt_an_older_checkout_into_the_pipeline():
    """The old fork treats every ``evolution-*`` job as consent; after a rollback that must not fire."""
    from hermes_cli.evolution_layer_update import AUTOPAUSE_JOB

    assert not AUTOPAUSE_JOB.startswith("evolution-")
    definition = Path(__file__).resolve().parents[2] / "cron" / "evolution" / "cron-autopause.yaml"
    assert f"name: {AUTOPAUSE_JOB}\n" in definition.read_text(encoding="utf-8")


def test_a_boot_that_migrates_first_still_keeps_the_pre_layer_state(home, monkeypatch):
    """A gateway restarted between the checkout move and `hermes update` runs the boot migration."""
    from hermes_cli import boot_bootstrap, post_update

    _set_state(home, 56, 34)
    # The fixture's PATH has no git to read the revision with.
    monkeypatch.setattr(boot_bootstrap, "current_install_identity", lambda _root: "a" * 40)
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS", (("migrate_config", lambda: _set_state(home, 61, 35)),))

    boot_bootstrap.run_boot_bootstrap(REPO_ROOT)

    assert "_config_version: 61" in (home / "config.yaml").read_text(encoding="utf-8")
    [copy] = _kept(home)
    assert "_config_version: 56" in (copy / "config.yaml").read_text(encoding="utf-8")
    with contextlib.closing(sqlite3.connect(copy / "state.db")) as db:
        assert db.execute("SELECT version FROM schema_version").fetchone() == (34,)


@pytest.mark.parametrize("config_version, schema", [(56, None), (61, 35)])
def test_a_boot_with_nothing_to_protect_writes_and_prints_nothing(home, capsys, config_version, schema):
    """Daemons and the dashboard boot too: a home without pre-layer data is left alone."""
    from hermes_cli.evolution_layer_update import take_pre_layer_copy_at_boot

    _set_state(home, config_version, schema or 34)
    if schema is None:
        (home / "state.db").unlink()

    take_pre_layer_copy_at_boot(REPO_ROOT)

    assert not (home / "pre-layer-backup").exists()
    assert capsys.readouterr() == ("", "")
