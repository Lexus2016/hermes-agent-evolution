"""Grader version stamp and same-version trend (#3626, slice 1: steps 1-3)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evolution_rubric_judge import format_summary, rubric_version, summarize_scorecards


def _cards(versions, pcts):
    return [
        {"grader": "strict", "cycle_date": f"2026-12-{10 + i:02d}", "rubric_version": v, "overall_percentage": p}
        for i, (v, p) in enumerate(zip(versions, pcts))
    ]


def test_rubric_version_is_stable_and_tracks_rubric_and_overrides():
    shipped = rubric_version(None)
    assert len(shipped) == 8 and rubric_version({}) == shipped
    a = {"rubric": "Be  strict.\n- Research: 2", "max_overrides": {"research": 5}}
    assert rubric_version(a) == rubric_version(
        {"rubric": "Be strict.\n- Research: 2", "max_overrides": {"research": 5}}
    )
    assert rubric_version(a) != shipped
    assert rubric_version(a) != rubric_version({**a, "max_overrides": {"research": 6}})
    assert rubric_version(a) != rubric_version({**a, "rubric": "Be lenient.\n- Research: 2"})


def test_same_version_window_keeps_the_existing_trend():
    s = summarize_scorecards(_cards(["abc"] * 6, [50, 52, 54, 70, 72, 74]))
    assert s["trend"] == "improving" and s["rubric_versions"] == ["abc"]
    assert s["version_changed_at"] is None
    # Legacy cards without a version are compared with each other exactly as before.
    legacy = [{k: v for k, v in c.items() if k != "rubric_version"} for c in _cards([None] * 6, [50] * 6)]
    assert summarize_scorecards(legacy)["trend"] == "flat"


def test_rubric_change_is_a_new_measurement_not_a_trend():
    cards = _cards(["old"] * 3 + ["new"] * 3, [40, 42, 44, 60, 62, 64])
    s = summarize_scorecards(cards)
    assert s["trend"] == "new-measurement"
    assert s["rubric_versions"] == ["old", "new"] and s["version_changed_at"] == "2026-12-13"
    # A legacy (unstamped) card next to stamped ones is an unknown grader, not the same one.
    mixed = [{k: v for k, v in cards[0].items() if k != "rubric_version"}] + cards[1:]
    assert summarize_scorecards(mixed)["trend"] == "new-measurement"
    # Headline numbers over the window and the summary prefix are unchanged.
    assert s["cycles"] == 6 and s["avg_overall_pct"] == 52.0
    assert format_summary(s).startswith("[rubric-judge] last 6 cycles: avg=52.0%") and "trend=new-measurement" in format_summary(s)


def test_trend_guards_on_cards_that_carry_a_percentage():
    # Four strict cards of one version, but only one carries overall_percentage: the halves must
    # not be divided by an empty slice, and a single measurement is not a trend.
    cards = _cards(["abc"] * 4, [50, None, None, None])
    s = summarize_scorecards(cards)
    assert s["trend"] == "n/a" and s["cycles"] == 4 and s["avg_overall_pct"] == 50.0
