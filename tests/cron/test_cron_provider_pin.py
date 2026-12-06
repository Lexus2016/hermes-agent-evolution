"""Provider-drift fail-closed guard for cron jobs (#44585), plus the pinned lock.

An unpinned job snapshots the provider/model resolution at creation. run_job
fails closed when the currently resolved provider or model differs from that
snapshot, so a later global default cannot spend money on a job the user did
not re-pin. ``pinned=True`` is a separate lock: it stores the current main
provider and model as an ordinary per-job pin. Legacy snapshot records still
fail closed on drift; they do not silently follow a new main model.

These tests exercise run_job (real imports, mocked AIAgent and
resolve_runtime_provider against a temp HERMES_HOME), create_job snapshot
capture, resnapshot, and the pinned-lock helpers.
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

import pytest

# Ensure project root is importable.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron.scheduler import _summarize_cron_failure_for_delivery


def _run_owned_job(job, tmp_path, db=None):
    """Exercise the production owner bridge with an isolated canonical store."""
    from gateway.session_contract import SessionRef
    from gateway.session_cron import current_execution, execute

    ref = SessionRef("test-profile", "cron-owner-session")
    admission_id = "cron-owner-admission"
    request_id = "cron-owner-request"
    store = storage_handle(tmp_path)
    seed_session(store, ref.session_id, "cron")
    authority = SimpleNamespace(
        persistence=store,
        sessions={ref.session_id: SimpleNamespace(source=SimpleNamespace(user_id="cron-owner"))},
        pending_results={},
    )
    row = {
        "admission_id": admission_id, "request_id": request_id,
        "principal_id": "cron-owner", "owner_epoch": 1, "generation": 1, "payload": {"text": ""},
    }
    policy = SimpleNamespace(request_json=json.dumps({
        "cron_job": job, "extra_prompt": None, "request_id": request_id,
    }))

    async def run():
        previous = current_execution()
        try:
            await execute(authority, ref, row, policy)
        except RuntimeError as exc:
            saved = authority.pending_results.get(admission_id)
            if saved is None:
                raise
            assert str(exc) == saved["result"]["cron_result"][3]
        assert current_execution() is previous
        assert authority._cron_cancellations == {}
        return tuple(authority.pending_results[admission_id]["result"]["cron_result"])

    return asyncio.run(run())


def _base_job(**overrides):
    job = {
        "id": "pin-test",
        "name": "pin test",
        "prompt": "hello",
        "model": None,
        "provider": None,
        "base_url": None,
    }
    job.update(overrides)
    return job


def _run_with_current_provider(job, current_provider, tmp_path):
    """Drive the production owner bridge with resolve_runtime_provider pinned to
    ``current_provider``.

    Returns (success, output, final_response, error, agent_constructed).
    """
    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch(
             "hermes_cli.runtime_provider.resolve_runtime_provider",
             return_value={
                 "api_key": "test-key",
                 "base_url": "https://example.invalid/v1",
                 "provider": current_provider,
                 "api_mode": "chat_completions",
             },
         ), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        mock_agent.run_conversation.return_value = {"final_response": "ok"}
        mock_agent_cls.return_value = mock_agent

        success, output, final_response, error = _run_owned_job(job, tmp_path)
        agent_constructed = mock_agent_cls.called

    return success, output, final_response, error, agent_constructed


class TestProviderDriftGuard:
    def test_a_unpinned_snapshot_matches_runs_normally(self, tmp_path):
        """(a) Unpinned job whose snapshot == current provider → runs normally."""
        job = _base_job(provider_snapshot="openrouter")
        success, _output, final_response, error, agent_constructed = \
            _run_with_current_provider(job, "openrouter", tmp_path)

        assert success is True
        assert error is None
        assert final_response == "ok"
        assert agent_constructed is True

    def test_b_unpinned_snapshot_differs_fails_closed(self, tmp_path):
        """(b) Unpinned job whose snapshot != current provider → fail closed.

        The paid call must NOT be made (AIAgent never constructed), the raw
        error must name both providers, and the delivered summary must tell the
        user to pin.
        """
        job = _base_job(provider_snapshot="openrouter")
        success, output, _final_response, error, agent_constructed = \
            _run_with_current_provider(job, "nous", tmp_path)

        # Fail closed: no agent constructed, no inference call.
        assert agent_constructed is False
        assert success is False
        assert error is not None

        # Loud + actionable: names both providers, mentions spend + pinning.
        blob = f"{error}\n{output}".lower()
        assert "openrouter" in blob
        assert "nous" in blob
        assert "spend" in blob
        assert "hermes cron edit pin-test --provider <provider> --model <model>" in blob
        assert "cronjob action=update" not in blob
        assert "44585" in blob

        delivered = _summarize_cron_failure_for_delivery(job, error).lower()
        assert "host running hermes" in delivered
        assert "hermes cron edit pin-test --provider <provider> --model <model>" in delivered
        assert "cronjob action=update" not in delivered

    def test_c_no_snapshot_runs_backcompat(self, tmp_path):
        """(c) Pre-existing job with NO provider_snapshot → runs (back-compat).

        Even though the current provider differs from anything, a job without a
        snapshot must behave exactly as before this fix: the guard never engages.
        """
        # A job dict that predates the field entirely (key absent, not None).
        job = _base_job()
        job.pop("provider_snapshot", None)
        success, _output, _final_response, error, agent_constructed = \
            _run_with_current_provider(job, "nous", tmp_path)

        assert success is True
        assert error is None
        assert agent_constructed is True

    def test_c2_snapshot_none_runs_backcompat(self, tmp_path):
        """(c') Job with provider_snapshot explicitly None → runs (back-compat)."""
        job = _base_job(provider_snapshot=None)
        success, _output, _final_response, error, agent_constructed = \
            _run_with_current_provider(job, "nous", tmp_path)

        assert success is True
        assert error is None
        assert agent_constructed is True

    def test_missing_model_guides_to_user_owned_cli(self, tmp_path, monkeypatch):
        """A missing-model failure cannot advertise agent-owned pinning."""
        monkeypatch.delenv("HERMES_MODEL", raising=False)
        success, _output, _final_response, error, agent_constructed = \
            _run_with_current_provider(_base_job(), "openrouter", tmp_path)

        assert success is False
        assert agent_constructed is False
        assert error is not None
        assert "hermes cron edit pin-test --model <name>" in error
        assert "cronjob action=update" not in error

    def test_d_explicitly_pinned_runs_regardless_of_drift(self, tmp_path):
        """(d) Explicitly-pinned job (job["provider"] set) → runs regardless.

        A pinned job does not follow global state, so even a snapshot/current
        mismatch must not skip it. (Snapshot would normally be None for pinned
        jobs, but we set a mismatching one to prove the pin wins.)
        """
        job = _base_job(provider="openrouter", provider_snapshot="anthropic")
        # Current resolution differs from the (stale) snapshot, but the job is
        # pinned, so the guard must not engage.
        success, _output, _final_response, error, agent_constructed = \
            _run_with_current_provider(job, "nous", tmp_path)

        assert success is True
        assert error is None
        assert agent_constructed is True


class TestCreateJobSnapshot:
    """create_job captures provider_snapshot for unpinned agent jobs only."""

    @staticmethod
    def _isolate_storage(monkeypatch):
        """Patch cron.jobs storage so create_job never touches the real store."""
        import contextlib
        from cron import jobs

        @contextlib.contextmanager
        def _noop_lock():
            yield

        monkeypatch.setattr(jobs, "_jobs_lock", _noop_lock, raising=True)
        monkeypatch.setattr(jobs, "load_jobs", list, raising=True)
        monkeypatch.setattr(jobs, "save_jobs", lambda j: None, raising=True)
        return jobs

    def test_unpinned_job_captures_snapshot(self, monkeypatch):
        jobs = self._isolate_storage(monkeypatch)

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={"provider": "openrouter"},
        ):
            job = jobs.create_job(prompt="do a thing", schedule="every 1 hour")

        assert job["provider"] is None
        assert job["provider_snapshot"] == "openrouter"

    def test_pinned_job_skips_snapshot(self, monkeypatch):
        jobs = self._isolate_storage(monkeypatch)

        resolver = MagicMock(return_value={"provider": "openrouter"})
        with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolver):
            job = jobs.create_job(
                prompt="do a thing", schedule="every 1 hour", provider="nous"
            )

        # Explicit provider → pinned → no snapshot needed, and resolution skipped.
        assert job["provider"] == "nous"
        assert job["provider_snapshot"] is None
        resolver.assert_not_called()

    def test_snapshot_resolution_error_fails_open_to_none(self, monkeypatch):
        """If resolution raises at creation, snapshot is None — creation never breaks."""
        jobs = self._isolate_storage(monkeypatch)

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=RuntimeError("no creds"),
        ):
            job = jobs.create_job(prompt="do a thing", schedule="every 1 hour")

        assert job["provider_snapshot"] is None



class TestPinnedLocksTheMainModel:
    """``pinned`` is a lock on the main model at the time it is set, stored as a plain pin."""

    @staticmethod
    def _store(monkeypatch, tmp_path, main_model="main-model", main_provider="openrouter"):
        from cron import jobs
        (tmp_path / "config.yaml").write_text(f"model:\n  default: {main_model}\n")
        monkeypatch.setattr(jobs, "get_hermes_home", lambda: tmp_path, raising=True)
        # The v0.23.1 split moved the main-model pin into cron.jobs_model_pin, which
        # imported get_hermes_home from hermes_constants at module load.
        from cron import jobs_model_pin
        monkeypatch.setattr(jobs_model_pin, "get_hermes_home", lambda: tmp_path, raising=True)
        state = {"jobs": []}
        monkeypatch.setattr(jobs, "load_jobs", lambda: list(state["jobs"]), raising=True)
        monkeypatch.setattr(jobs, "save_jobs", lambda j: state.__setitem__("jobs", list(j)), raising=True)
        monkeypatch.setattr(jobs, "resolve_job_ref", lambda ref: next(
            (j for j in state["jobs"] if j["id"] == ref), None), raising=True)
        resolver = MagicMock(return_value={"provider": main_provider})
        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolver)
        return jobs, resolver

    def test_pinned_true_locks_then_pinned_false_releases(self, monkeypatch, tmp_path):
        jobs, _ = self._store(monkeypatch, tmp_path)

        from cron.job_args import _format_job

        unpinned = jobs.create_job(prompt="do a thing", schedule="every 1 hour")
        assert (unpinned["model"], unpinned["provider"]) == (None, None)
        assert _format_job(unpinned)["pinned"] is False

        locked = jobs.update_job(unpinned["id"], {"pinned": True})
        assert (locked["model"], locked["provider"]) == ("main-model", "openrouter")
        assert _format_job(locked)["pinned"] is True
        assert "pinned" not in jobs.load_jobs()[0]  # derived, never stored

        # The main model moves on; the locked job does not.
        (tmp_path / "config.yaml").write_text("model:\n  default: newer-model\n")
        assert jobs.update_job(locked["id"], {"name": "renamed"})["model"] == "main-model"

        released = jobs.update_job(locked["id"], {"pinned": False})
        assert (released["model"], released["provider"]) == (None, None)

    def test_pinned_never_overrides_an_explicit_model(self, monkeypatch, tmp_path):
        jobs, resolver = self._store(monkeypatch, tmp_path)

        job = jobs.create_job(prompt="do a thing", schedule="every 1 hour", model="my-model",
                              provider="nous", pinned=True)
        assert (job["model"], job["provider"]) == ("my-model", "nous")
        resolver.assert_not_called()

        still = jobs.update_job(job["id"], {"pinned": True, "model": "other-model"})
        assert still["model"] == "other-model"


def _run_with_current_provider_and_model(
    job,
    current_provider,
    current_model,
    tmp_path,
    *,
    model_drift_guard=None,
    cron_model=None,
    cron_model_provider=None,
):
    """Drive the production owner bridge with resolved provider pinned and
    config.yaml model.default set to ``current_model`` (the unpinned-model
    fire-time source)."""
    config_yaml = f"model:\n  default: {current_model}\n"
    cron_lines = []
    if model_drift_guard is not None:
        cron_lines.append(f"  model_drift_guard: {str(model_drift_guard).lower()}")
    if cron_model is not None:
        cron_lines.append(f"  model: {cron_model}")
    if cron_model_provider is not None:
        cron_lines.append(f"  model_provider: {cron_model_provider}")
    if cron_lines:
        config_yaml += "cron:\n" + "\n".join(cron_lines) + "\n"
    (tmp_path / "config.yaml").write_text(config_yaml)
    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch(
             "hermes_cli.runtime_provider.resolve_runtime_provider",
             return_value={
                 "api_key": "test-key",
                 "base_url": "https://example.invalid/v1",
                 "provider": current_provider,
                 "api_mode": "chat_completions",
             },
         ), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        mock_agent.run_conversation.return_value = {"final_response": "ok"}
        mock_agent_cls.return_value = mock_agent
        success, output, final_response, error = _run_owned_job(job, tmp_path)
        agent_constructed = mock_agent_cls.called
    return success, output, final_response, error, agent_constructed


class TestModelDriftGuard:
    """#44585 C1: model drift on the SAME provider must also fail closed —
    the incident named a model (claude-fable-5), and an unpinned job reads
    config.yaml model.default fresh every tick independently of provider."""

    def test_model_drift_same_provider_fails_closed(self, tmp_path):
        # Provider unchanged (openrouter==openrouter), but the global default
        # MODEL swapped to a premium model since creation → must fail closed.
        job = _base_job(
            provider_snapshot="openrouter",
            model_snapshot="llama-3.3-70b-instruct:free",
        )
        success, output, _final_response, error, agent_constructed = \
            _run_with_current_provider_and_model(
                job, "openrouter", "claude-fable-5", tmp_path
            )
        assert agent_constructed is False, "paid call must not be made on model drift"
        assert success is False
        blob = f"{error}\n{output}".lower()
        assert "claude-fable-5" in blob
        assert "llama-3.3-70b-instruct:free" in blob
        assert "44585" in blob


    def test_finite_oneshot_model_drift_explains_that_recreation_is_required(self, tmp_path):
        """A spent one-shot cannot be repaired in place after the guard fires."""
        job = _base_job(
            provider_snapshot="openrouter",
            model_snapshot="old-model",
            schedule={"kind": "once", "run_at": "2030-01-01T00:00:00Z"},
            repeat={"times": 1, "completed": 1},
        )
        success, _output, _final_response, error, agent_constructed = \
            _run_with_current_provider_and_model(
                job, "openrouter", "new-model", tmp_path
            )

        assert success is False
        assert agent_constructed is False
        assert error is not None
        assert "create a new one-shot job" in error.lower()
        assert "cronjob action=update" not in error.lower()

        delivered = _summarize_cron_failure_for_delivery(job, error).lower()
        assert "create a new one-shot job" in delivered
        assert "cronjob action=update" not in delivered

    def test_no_model_snapshot_backcompat(self, tmp_path):
        # Pre-existing job without model_snapshot → no model-drift skip.
        job = _base_job(provider_snapshot="openrouter")  # no model_snapshot key set to a value
        success, _output, _final_response, _error, agent_constructed = \
            _run_with_current_provider_and_model(
                job, "openrouter", "claude-fable-5", tmp_path
            )
        assert agent_constructed is True
        assert success is True

    def test_explicit_opt_out_allows_provider_and_model_drift(self, tmp_path):
        """The opt-out lets large unpinned fleets track changing defaults."""
        job = _base_job(
            provider_snapshot="old-provider",
            model_snapshot="old-model",
        )
        success, _output, final_response, error, agent_constructed = \
            _run_with_current_provider_and_model(
                job,
                "new-provider",
                "new-model",
                tmp_path,
                model_drift_guard=False,
            )

        assert agent_constructed is True
        assert success is True
        assert final_response == "ok"
        assert error is None


class TestCronFleetDefaultModel:
    """cron.model / cron.model_provider — an explicit cron-fleet default is
    NOT drift: unpinned jobs run on it and the #44585 guard stays quiet for
    the covered axis."""

    def test_cron_model_skips_model_drift_guard_and_is_used(self, tmp_path):
        # Snapshot says old free model, global default swapped to a premium
        # model — but cron.model is set, so the job deliberately follows it.
        job = _base_job(
            provider_snapshot="openrouter",
            model_snapshot="llama-3.3-70b-instruct:free",
        )
        success, _output, final_response, _error, agent_constructed = \
            _run_with_current_provider_and_model(
                job,
                "openrouter",
                "claude-fable-5",
                tmp_path,
                cron_model="qwen-2.5-7b:free",
            )
        assert agent_constructed is True
        assert success is True
        assert final_response == "ok"


    def test_per_job_pin_still_beats_cron_model(self, tmp_path):
        job = _base_job(
            provider_snapshot="openrouter",
            model_snapshot="old-model",
            model="my-pinned-model",
        )
        success, _output, _final_response, _error, agent_constructed = \
            _run_with_current_provider_and_model(
                job,
                "openrouter",
                "claude-fable-5",
                tmp_path,
                cron_model="qwen-2.5-7b:free",
            )
        assert agent_constructed is True
        assert success is True


class TestRuntimeResolutionTargetModel:
    """run_job must resolve the primary provider against the model the job
    will actually run (per-job pin > cron.model > env > config default / main
    agent model), so providers with model-specific api_mode routing pick the
    mode for that model instead of the stale persisted default."""

    def test_primary_resolution_passes_effective_model(self, tmp_path):
        job = _base_job(model="my-pinned-model", provider="openrouter")
        captured = {}

        def _capture(**kwargs):
            captured.update(kwargs)
            return {
                "api_key": "test-key",
                "base_url": "https://example.invalid/v1",
                "provider": "openrouter",
                "api_mode": "chat_completions",
            }

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch(
                 "hermes_cli.runtime_provider.resolve_runtime_provider",
                 side_effect=_capture,
             ), \
             patch("run_agent.AIAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent
            _run_owned_job(job, tmp_path)

        assert captured.get("target_model") == "my-pinned-model"
        assert captured.get("requested") == "openrouter"


class TestResnapshot:
    """resnapshot_job / resnapshot_all_unpinned — 'adopt the current global
    default without pinning' (#44585 companion). These refresh an unpinned
    job's snapshot(s) to the CURRENT global resolution while leaving the job
    unpinned, so it keeps tracking future global changes."""

    @staticmethod
    def _install_store(monkeypatch, initial_jobs):
        """Install an in-memory cron job store backed by a real list so
        resnapshot functions can load/save against it."""
        import contextlib
        from cron import jobs

        store = [dict(j) for j in initial_jobs]  # deep-ish copy per job

        @contextlib.contextmanager
        def _lock():
            yield

        monkeypatch.setattr(jobs, "_jobs_lock", _lock, raising=True)
        monkeypatch.setattr(jobs, "load_jobs", lambda: [dict(j) for j in store], raising=True)

        def _save(job_list):
            store[:] = [dict(j) for j in job_list]

        monkeypatch.setattr(jobs, "save_jobs", _save, raising=True)
        return jobs, store

    def _make_job(self, job_id, **overrides):
        job = {
            "id": job_id,
            "name": f"job {job_id}",
            "prompt": "do a thing",
            "model": None,
            "provider": None,
            "model_snapshot": "old-model",
            "provider_snapshot": "old-provider",
            "base_url": None,
            "no_agent": False,
        }
        job.update(overrides)
        return job

    def test_resnapshot_unpinned_refreshes_to_current(self, monkeypatch, tmp_path):
        jobs_mod, store = self._install_store(
            monkeypatch, [self._make_job("j1", model_snapshot="old-model")]
        )
        (tmp_path / "config.yaml").write_text("model:\n  default: new-model\n")
        monkeypatch.setattr("cron.jobs.get_hermes_home", lambda: tmp_path, raising=True)
        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={"provider": "openrouter"},
        ):
            updated = jobs_mod.resnapshot_job("j1")

        assert updated is not None
        assert updated["model"] is None, "job must stay unpinned"
        assert updated["model_snapshot"] == "new-model"
        assert updated["provider_snapshot"] == "openrouter"
        # Persisted too.
        assert store[0]["model_snapshot"] == "new-model"
        assert store[0]["provider_snapshot"] == "openrouter"

    def test_resnapshot_pinned_job_keeps_none_snapshot(self, monkeypatch, tmp_path):
        # A fully-pinned job already carries None snapshots; resnapping must not
        # clobber them into a global default.
        jobs_mod, _store = self._install_store(
            monkeypatch,
            [
                self._make_job(
                    "j1",
                    model="my-pinned-model",
                    provider="openrouter",
                    model_snapshot=None,
                    provider_snapshot=None,
                )
            ],
        )
        (tmp_path / "config.yaml").write_text("model:\n  default: new-model\n")
        monkeypatch.setattr("cron.jobs.get_hermes_home", lambda: tmp_path, raising=True)
        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={"provider": "openrouter"},
        ):
            updated = jobs_mod.resnapshot_job("j1")

        # Pinned axes stay pinned: model unchanged, snapshots still None.
        assert updated["model"] == "my-pinned-model"
        assert updated["model_snapshot"] is None
        assert updated["provider_snapshot"] is None

    def test_resnapshot_missing_job_returns_none(self, monkeypatch, tmp_path):
        jobs_mod, _store = self._install_store(monkeypatch, [])
        assert jobs_mod.resnapshot_job("nope") is None

    def test_resnapshot_all_skips_no_agent_and_fully_pinned(self, monkeypatch, tmp_path):
        jobs_mod, store = self._install_store(
            monkeypatch,
            [
                # unpinned, model-only → should be refreshed (provider axis too)
                self._make_job("j1", model_snapshot="old", provider_snapshot="old"),
                # no_agent → skipped entirely
                self._make_job("j2", no_agent=True, model_snapshot="old", provider_snapshot="old"),
                # fully pinned → skipped (nothing unpinned)
                self._make_job(
                    "j3",
                    model="pm", provider="pp",
                    model_snapshot=None, provider_snapshot=None,
                ),
            ],
        )
        (tmp_path / "config.yaml").write_text("model:\n  default: new-model\n")
        monkeypatch.setattr("cron.jobs.get_hermes_home", lambda: tmp_path, raising=True)
        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            return_value={"provider": "openrouter"},
        ):
            updated = jobs_mod.resnapshot_all_unpinned()

        ids = [j["id"] for j in updated]
        assert ids == ["j1"], "only the unpinned agent job is refreshed"
        by_id = {j["id"]: j for j in store}
        assert by_id["j1"]["model_snapshot"] == "new-model"
        assert by_id["j1"]["provider_snapshot"] == "openrouter"
        # no_agent job keeps its (irrelevant) old snapshot untouched.
        assert by_id["j2"]["model_snapshot"] == "old"
        # pinned job keeps None.
        assert by_id["j3"]["model_snapshot"] is None

class TestPinnedCustomRouteReplays:
    """A pin taken on a route that resolves to the bare ``custom`` class must replay that route
    at fire time (#109765, #158383): the real job store and resolver, under the test HERMES_HOME."""

    URL = "http://127.0.0.1:18434/v1"

    @staticmethod
    def _pin_and_resolve(monkeypatch, cfg):
        import os
        from cron import jobs
        from cron.scheduler import _load_cron_job_config, _resolve_job_runtime

        for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "HERMES_INFERENCE_PROVIDER"):
            monkeypatch.delenv(name, raising=False)
        (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(json.dumps(cfg))
        job = jobs.create_job(prompt="ping", schedule="every 1 hour", pinned=True)
        saved = next(j for j in jobs.load_jobs() if j["id"] == job["id"])
        runtime, _model = _resolve_job_runtime(saved, saved["id"], _load_cron_job_config(saved, saved["id"], ""))
        return saved["provider"], runtime

    def test_named_custom_entry_pin_replays_its_endpoint_and_key(self, monkeypatch):
        """Two entries share one URL with different keys: the pin keeps the selected one."""
        provider, runtime = self._pin_and_resolve(monkeypatch, {
            "model": {"default": "local-model", "provider": "custom:omniroute"},
            "custom_providers": [{"name": "other", "base_url": self.URL, "api_key": "other-key"},
                                 {"name": "omniroute", "base_url": self.URL, "api_key": "entry-key"}],
        })
        assert provider == "custom:omniroute"
        assert (runtime["base_url"], runtime["api_key"]) == (self.URL, "entry-key")

    def test_llamacpp_runtime_pin_replays_the_runtime_key(self, monkeypatch):
        """A llama-server Hermes did not start (no managed state): no entry names the endpoint,
        so only the requested ``llamacpp`` name replays the runtime's key, not the config route's."""
        monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                            lambda **_kw: {"base_url": self.URL, "api_key": "runtime-key"})
        provider, runtime = self._pin_and_resolve(monkeypatch, {
            "model": {"default": "local-model", "provider": "llamacpp", "base_url": self.URL},
        })
        assert provider == "llamacpp"
        assert (runtime["base_url"], runtime["api_key"]) == (self.URL, "runtime-key")

    def test_llamacpp_runtime_pin_ignores_a_named_entry_on_the_same_url(self, monkeypatch):
        """The live route is llamacpp; a ``custom_providers`` entry that happens to share the URL
        is a different credential recipient, so the pin must not become ``custom:<entry>``."""
        monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                            lambda **_kw: {"base_url": self.URL, "api_key": "runtime-key"})
        provider, runtime = self._pin_and_resolve(monkeypatch, {
            "model": {"default": "local-model", "provider": "llamacpp", "base_url": self.URL},
            "custom_providers": [{"name": "other", "base_url": self.URL, "api_key": "other-key"}],
        })
        assert provider == "llamacpp"
        assert (runtime["base_url"], runtime["api_key"]) == (self.URL, "runtime-key")
