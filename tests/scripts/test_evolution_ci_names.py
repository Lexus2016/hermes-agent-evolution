"""The CI names evolution_admission.py relies on are the names .github/workflows produces.

The names are expanded from the real workflow YAML (caller job / called job, static matrix) and fed
to the real gate, so an upstream rename of a workflow, job or step fails here instead of leaving
admission waiting for a check no run produces.
"""

import copy
import json
import re
import sys
from datetime import datetime, UTC
from pathlib import Path

import pytest
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import evolution_admission as ea

SLUG, HEAD, BASE, NOW = "owner/repo", "a" * 40, "b" * 40, datetime(2026, 10, 15, tzinfo=UTC)
# One changed file per admission class, so every gate is required at once.
EVERY_CLASS = [{"path": p} for p in ("skills/x/SKILL.md", "tools/x.py", "plugins/x.py", "agent/x.py")]


def _workflows():
    yaml = YAML(typ="safe", pure=True)
    return {p.name: yaml.load(p.read_text(encoding="utf-8"))
            for p in (ROOT / ".github/workflows").glob("*.y*ml")}


def _expand(job_id, job):
    """The check names one job reports: ``name`` with each static one-axis matrix value filled in."""
    name = job.get("name", job_id)
    for key, values in ((job.get("strategy") or {}).get("matrix") or {}).items() if "matrix." in name else ():
        token = "${{ matrix." + key + " }}"
        if token in name and isinstance(values, list):
            return [name.replace(token, str(value)) for value in values]
    return [name]


def _check_names(workflows):
    """``{check name: [step names]}`` of every job reachable from ci.yaml."""
    checks = {}
    for job_id, job in workflows["ci.yaml"]["jobs"].items():
        if "uses" not in job:
            checks.update({n: [s.get("name") for s in job["steps"]] for n in _expand(job_id, job)})
            continue
        called = workflows[Path(job["uses"]).name]["jobs"]
        for called_id, inner in called.items():
            for name in _expand(called_id, inner):
                checks[f"{job.get('name', job_id)} / {name}"] = [s.get("name") for s in inner.get("steps", [])]
    return checks


def _jobs(checks):
    return [{"name": name, "head_sha": HEAD, "run_id": 7, "status": "completed", "conclusion": "success",
             "steps": [{"name": s, "status": "completed", "conclusion": "success"} for s in steps]}
            for name, steps in checks.items()]


def _admit(jobs):
    run = {"id": 7, "run_attempt": 1, "head_sha": HEAD, "path": ".github/workflows/ci.yaml",
           "event": "pull_request", "status": "completed", "conclusion": "success",
           "updated_at": NOW.isoformat(), "repository": {"full_name": SLUG},
           "pull_requests": [{"head": {"sha": HEAD}, "base": {"sha": BASE}}]}

    def runner(cmd):
        if "/compare/" in cmd[-1]:
            return 0, json.dumps([{"files": [{"filename": "tools/x.py", "status": "modified"}]}]), ""
        return 0, json.dumps([{"jobs": jobs} if "/jobs?" in cmd[-1] else {"workflow_runs": [run]}]), ""

    return ea.verify_receipt(EVERY_CLASS, HEAD, SLUG, runner, now=NOW)


def _job(jobs, pattern):
    return next(j for j in jobs if re.fullmatch(pattern, j["name"]))


SLICE = r"Python tests / Run tests \(\d+/\d+\)"
REQUIRED = sorted({gate for gates in ea.CLASS_GATES.values() for gate in gates})


def test_a_run_of_the_real_workflows_is_admitted():
    """Names only: ``if:`` is ignored, so every job here has run. A real pull_request run has no e2e
    jobs (ci.yaml forces the e2e lanes off), which the next test pins."""
    record, errors = _admit(_jobs(_check_names(_workflows())))
    assert errors == []
    slices = _workflows()["tests.yml"]["jobs"]["test"]["strategy"]["matrix"]["slice"]
    assert record["test_slices"] == len(slices)


def test_a_pull_request_run_with_e2e_skipped_is_not_admitted():
    jobs = [j for j in _jobs(_check_names(_workflows())) if not j["name"].startswith("Python tests / e2e (")]
    jobs.append({"name": "Python tests / e2e (${{ matrix.slice }}/5)", "head_sha": HEAD, "run_id": 7,
                 "status": "completed", "conclusion": "skipped", "steps": []})
    assert "Python tests / e2e (1/5)" in _admit(jobs)[1][0]


def test_every_e2e_slice_of_the_matrix_is_required():
    slices = _workflows()["tests.yml"]["jobs"]["e2e"]["strategy"]["matrix"]["slice"]
    assert slices == list(range(1, ea.E2E_SLICES + 1))


@pytest.mark.parametrize("name,step", REQUIRED)
def test_each_required_step_is_enforced(name, step):
    jobs = _jobs(_check_names(_workflows()))
    target = next(s for s in _job(jobs, re.escape(name))["steps"] if s["name"] == step)
    target["conclusion"] = "skipped"
    assert _admit(jobs)[1]


@pytest.mark.parametrize("breakage", ["missing", "failure", "skipped", "cancelled", "no-step", "unexpanded"])
def test_one_bad_test_slice_blocks(breakage):
    jobs = _jobs(_check_names(_workflows()))
    target = _job(jobs, SLICE)
    if breakage == "missing":
        jobs.remove(target)
    elif breakage == "no-step":
        target["steps"] = [s for s in target["steps"] if s["name"] != ea.TEST_SLICE_STEP]
    elif breakage == "unexpanded":
        jobs = [j for j in jobs if not re.fullmatch(SLICE, j["name"])]
        jobs.append({**target, "name": "Python tests / Run tests (${{ matrix.slice }}/8)", "conclusion": "skipped"})
    else:
        target["conclusion"] = breakage
    assert _admit(jobs)[1]


@pytest.mark.parametrize("path", [
    ("ci.yaml", "lint"), ("ci.yaml", "tests"), ("ci.yaml", "all-checks-pass"),
    ("lint.yml", "lint"), ("tests.yml", "test"), ("tests.yml", "e2e"),
])
def test_an_upstream_job_rename_is_noticed(path):
    workflows = copy.deepcopy(_workflows())
    job = workflows[path[0]]["jobs"][path[1]]
    job["name"] = "Renamed " + job["name"]
    assert _admit(_jobs(_check_names(workflows)))[1]


def test_the_static_guard_step_still_runs_the_footgun_check():
    step = ea.FOOTGUNS[1]
    steps = _workflows()["lint.yml"]["jobs"]["lint"]["steps"]
    assert "footguns" in next(s for s in steps if s.get("name") == step)["run"]


def test_the_evaluator_isolation_check_blocks_the_lint_job():
    """#1807: no CLASS_GATES entry names it, so it is required only by failing the lint job."""
    steps = _workflows()["lint.yml"]["jobs"]["lint"]["steps"]
    step = next((s for s in steps if "evolution_isolation_check.py" in s.get("run", "")), None)
    assert step, "lint.yml no longer runs the isolation check"
    assert not step.get("continue-on-error") and "||" not in step["run"]
    assert "inputs.python" not in step["if"]


def test_workflow_files_named_by_the_pipeline_exist():
    sources = [*ROOT.glob("scripts/evolution*"), *ROOT.glob("skills/evolution/**/*.md")]
    # Either a workflows/ path or one of the three gating files by bare name.
    pattern = r"(?:\.github/|actions/)workflows/([\w.-]+\.ya?ml)|(?<![\w./-])((?:ci|tests|lint)\.ya?ml)\b"
    named = {a or b for path in sources if path.is_file()
             for a, b in re.findall(pattern, path.read_text(encoding="utf-8"))}
    assert named, "the pipeline names at least ci.yaml"
    assert not {n for n in named if not (ROOT / ".github/workflows" / n).is_file()}
