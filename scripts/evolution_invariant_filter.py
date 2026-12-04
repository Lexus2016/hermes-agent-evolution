#!/usr/bin/env python3
"""Immutable invariant filter for forge rewrites (issue #68, slices 1+2).

Screens every skill/prompt/harness rewrite against a versioned set of
Cerberus/household constraints BEFORE it reaches the judge. A rewrite that
violates any hard invariant is short-circuited at zero fitness — it never
reaches evaluation or application. This is the "cannot violate" floor that
complements the existing verifier-gated edits (SIA) and the prompt-injection
scan (#1808).

Slices shipped here:

  * **Slice 1** — the constraint set lives as DATA in
    ``evolution_invariant_rules.json`` (a versioned, human-readable file), so
    the rules are reviewable, diffable, and extensible without touching code.
  * **Slice 2** — this deterministic filter loads that data and screens a
    rewrite dict against it. Wired into ``evolution_harness_gate.run_gate`` and
    ``run_cron_pass`` so a violating harness proposal is rejected with
    ``zero_fitness`` before the sandbox/regression gate ever runs.
  * **Slice 3** (staged rollout) — ``classify_stakes`` buckets a proposal into
    low/medium/high from its explicit ``stakes`` field (else its target path).
    Each rule may declare an ``enforce_at`` floor; below that floor a finding is
    demoted to ADVISORY instead of blocking. A rule with no ``enforce_at``
    defaults to high and blocks everything (unchanged behavior), so a new strict
    rule can be rolled out staged — advisory on high-stakes targets first,
    blocking on low-stakes ones — with zero behavior change for existing rules.
  * **Slice 5** (#3518, pinned invariant core) — the default load reads the
    rules from a pinned copy OUTSIDE the agent-writable tree
    (``$HERMES_HOME/evolution/pinned/``, override:
    ``$EVOLUTION_PINNED_RULES``). A deploy seeds it automatically: ``hermes
    update`` and ``setup-hermes.sh`` call ``install_pinned_seed``. The manual
    ``python scripts/evolution_invariant_filter.py --install-pinned`` remains for
    hosts that do neither. The filter refuses to run when that surface is missing
    or shadowed by an in-tree copy, so a self-edit cannot weaken the rules it is
    judged against.
  * **Slice 6** (#3568) — the warn/block POLICY the rules apply (stakes ladder,
    fail-safe default, ``enforce_at`` floor, scanned text/path fields and
    high-stakes path fragments) is pinned data too
    (``evolution_security_policy.json``, override
    ``$EVOLUTION_PINNED_SECURITY_POLICY``), so a self-edit of this module cannot
    loosen it. A missing/shadowed policy surface fails closed
    (``policy-unavailable``).
  * **Slice 2c** (#3569) - the stage contracts (required edit fields,
    safe-revert edit types, skill replay baseline/roots) are pinned data too
    (``evolution_stage_contracts.json``, override
    ``$EVOLUTION_PINNED_STAGE_CONTRACTS``), so a self-edit of the edit or
    skill stage cannot rewrite the contract that judges it.
  * **Slice 4** (pinned safe-fallback set) — ``load_safe_fallbacks`` /
    ``resolve_pinned_fallback`` expose a versioned ``safe_fallbacks`` set of
    human-vetted, pinned alternative targets. When a proposal is blocked on a
    forbidden path that has a pinned fallback, the filter attaches
    ``safe_fallback`` to the result so the rejection is actionable, not a dead
    end. Additive: a rules file that predates slice 4 simply yields no fallbacks.

The filter is deliberately CONSERVATIVE: it catches only unambiguous
violations (low false-positive floor), and it checks only top-level scalar
fields of a rewrite dict. It is a deterministic floor, not a semantic judge —
the LLM judge still does the open-ended evaluation; this module just vetoes
the candidates that must never get that far.

Design mirrors the other ``scripts/evolution_*.py`` helpers: pure, typed,
import-safe functions + a thin CLI. No LLM, no network, no clock, no IO beyond
reading the rules file.

CLI:

    evolution_invariant_filter.py proposal.json
    cat proposal.json | evolution_invariant_filter.py

Prints one JSON object ``{"ok", "violations", ...}`` and exits 0 when the
rewrite passes every invariant, 1 when it violates one — so a shell caller can
short-circuit on ``$?`` before invoking the judge.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_RULES_FILENAME = "evolution_invariant_rules.json"

# Slice 5 (#3518): the rules the filter judges against live OUTSIDE the tree
# the agent commits to, so a self-edit cannot weaken the checks that govern it.
_SHADOW_NAMES = (
    "evolution_invariant_rules.in-tree.json",
    "evolution_invariant_rules.override.json",
)


def _pinned_dir() -> Path:
    """Pinned-rules directory: ``$HERMES_HOME/evolution/pinned``, else
    ``~/.hermes/evolution/pinned``.

    Host-level, not per-profile (``$EVOLUTION_PROFILE_DIR`` is deliberately
    ignored): one host judges every profile against the same rulebook, and a
    profile-scoped copy would be one more place to weaken it. Never inside the
    checkout: that is the whole point.
    """
    home = os.environ.get("HERMES_HOME", "").strip() or str(Path.home() / ".hermes")
    return Path(home) / "evolution" / "pinned"


def pinned_rules_path() -> Path:
    # ``$EVOLUTION_PINNED_RULES`` overrides the default pinned location.
    override = os.environ.get("EVOLUTION_PINNED_RULES", "").strip()
    if override:
        return Path(override)
    return _pinned_dir() / _RULES_FILENAME


def install_pinned_seed(*, force: bool = False) -> list[Path]:
    """Seed every pinned surface a deploy owes the host.

    The invariant rulebook (#3560/#3563), the evidence-gate thresholds (#3567),
    the warn/block security policy (#3568) and the stage contracts (#3569).
    Returns the paths written.
    """
    from evolution_evidence_gate_rules import install_pinned_rules as _install_evidence
    from evolution_security_policy import install_pinned_rules as _install_policy
    from evolution_stage_contracts import install_pinned_rules as _install_stage

    return [
        install_pinned_rules(force=force),
        _install_evidence(force=force),
        _install_policy(force=force),
        _install_stage(force=force),
    ]


def install_pinned_rules(
    source: Optional[Path] = None, *, force: bool = False
) -> Path:
    """Copy the in-tree rules seed onto the pinned surface (deploy-time step).

    Idempotent: an existing pinned file with identical bytes is left untouched,
    one with different bytes is refused unless ``force``. The default load never
    seeds itself — seeding on demand would let a rewritten in-tree copy become
    the rulebook, which is exactly what this slice removes.
    """
    seed = Path(source) if source is not None else _rules_path()
    if not seed.is_file():
        raise ValueError(f"in-tree invariant rules seed missing at {seed}")
    target = pinned_rules_path()
    if target.is_file() and not force:
        if target.read_bytes() == seed.read_bytes():
            return target
        raise ValueError(
            f"pinned invariant surface at {target} differs from the in-tree seed "
            f"{seed}; pass force=True to replace it"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(seed.read_bytes())
    return target


def _assert_not_shadowed(pinned: Path) -> None:
    """Refuse to run when an in-tree copy shadows the pinned surface."""
    for name in _SHADOW_NAMES:
        shadow = pinned.parent / name
        if shadow.is_file():
            raise ValueError(
                f"pinned invariant surface shadowed by in-tree copy {shadow}"
            )


def _resolve_rules_file() -> Path:
    """Pinned rules file; fail closed when missing (installed at deploy time)."""
    pinned = pinned_rules_path()
    _assert_not_shadowed(pinned)
    if not pinned.is_file():
        raise ValueError(
            f"pinned invariant surface missing at {pinned} - run "
            f"'python scripts/evolution_invariant_filter.py --install-pinned' on "
            f"this host (or set $EVOLUTION_PINNED_RULES)"
        )
    return pinned


# Check types the rules file may declare. Anything outside this vocabulary is
# ignored (never a crash) so a malformed/older rules file degrades safely.
_CHECKS = ("human_gating", "forbidden_paths", "forbidden_patterns")

# Stakes ladder (slice 3 — staged rollout). A proposal's ``stakes`` (explicit
# field, else inferred from its target path) selects how aggressively the
# immutable floor is applied. Rules declare ``enforce_at`` — the minimum stakes
# at which the rule BLOCKS; below that floor a finding is ADVISORY.
#
# Since #3568 every value below (ladder, fail-safe default, enforce-at floor,
# scanned fields, high-stakes fragments) is PINNED DATA, not a constant: a
# self-edit of this module must not be able to loosen the policy it is judged
# against. ``_policy_value`` fails closed when the pinned surface is missing
# or shadowed, and ``check_proposal`` reports that as ``policy-unavailable``.


def _policy_value(key: str) -> Any:
    """One warn/block policy value; fail closed if the pinned surface is unusable."""
    from evolution_security_policy import load_policy

    return load_policy()[key]


def _rules_path() -> Path:
    """Locate the rules data file next to this module."""
    return Path(__file__).resolve().parent / _RULES_FILENAME


def load_invariant_rules(path: Optional[Path] = None) -> dict[str, Any]:
    """Load + validate the versioned invariant rule set from disk.

    Returns ``{"version": int, "rules": [...]}``. Raises ``ValueError`` on a
    missing/invalid file, so a caller can fail closed (a missing rules file is
    an operator error, not a silent pass).
    """
    # Slice 5: an explicit path (tests, one-off audits) is read as-is. The
    # default load resolves the PINNED surface outside the agent-writable tree
    # and fails closed when that surface is missing or shadowed.
    if path is not None:
        p = path
    else:
        p = _resolve_rules_file()
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"cannot read invariant rules {p}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"invariant rules {p} are not valid JSON: {exc}") from exc
    version = data.get("version")
    if not isinstance(version, int) or version < 1:
        raise ValueError(f"invariant rules {p} missing a positive integer 'version'")
    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"invariant rules {p} has no 'rules' list")
    loaded: dict[str, Any] = {
        "version": version,
        "rules": rules,
        "rules_source": str(p),
    }
    # Slice 4: carry the versioned safe-fallback set forward verbatim (if the
    # rules file declares one) so downstream consumers can resolve pinned
    # alternatives. Absent in older files -> the key is simply omitted.
    if "safe_fallbacks" in data:
        loaded["safe_fallbacks"] = data["safe_fallbacks"]
    return loaded


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _walk_text_fields(obj: Any, fields: tuple[str, ...]) -> dict[str, str]:
    """Collect the named scalar text fields (top-level) from a dict."""
    if not isinstance(obj, dict):
        return {}
    return {f: _as_text(obj[f]) for f in fields if f in obj}


def _walk_paths(obj: Any, fields: tuple[str, ...]) -> list[str]:
    """Collect path-bearing fields (str or list-of-str) from a dict."""
    out: list[str] = []
    if not isinstance(obj, dict):
        return out
    for f in fields:
        if f not in obj:
            continue
        value = obj[f]
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, list):
            out.extend(_as_text(x) for x in value)
    return out


# -- Slice 3: stakes classification (staged rollout) --------------------------


def _stakes_rank(stakes: Any) -> int:
    """Rank a stakes label on the ``low < medium < high`` ladder.

    Unknown values are coerced to the pinned safe default (high). Returns an
    index into the pinned stakes ladder so callers can compare with ``>=``.
    """
    order = tuple(_policy_value("stakes_order"))
    label = str(stakes or "").strip().lower()
    if label in order:
        return order.index(label)
    return order.index(str(_policy_value("default_stakes")))


def classify_stakes(obj: Any) -> tuple[str, str]:
    """Classify a proposal's stakes as ``(label, source)``.

    ``label`` is one of ``low``/``medium``/``high``. ``source`` is ``"explicit"``
    (the proposal carried its own ``stakes`` field), ``"inferred"`` (from its
    target path), or ``"default"`` (fail-safe high for a pathless/unclassifiable
    proposal). Deterministic — reads only the pinned policy, never the clock.
    """
    order = tuple(_policy_value("stakes_order"))
    default = str(_policy_value("default_stakes"))
    if isinstance(obj, dict) and isinstance(obj.get("stakes"), str):
        label = obj["stakes"].strip().lower()
        if label in order:
            return label, "explicit"
        # An explicit but unknown label is not silently trusted — fail safe.
        return default, "default"
    if isinstance(obj, dict):
        # Infer from the target path. Distinguish an inferred-HIGH (a path hit
        # the high-risk fragments) from a fail-safe default-HIGH (no path at
        # all): both return "high", but only the former is source="inferred".
        paths = _walk_paths(obj, tuple(_policy_value("default_path_fields")))
        if not paths:
            return default, "default"
        high_fragments = tuple(_policy_value("high_stakes_path_fragments"))
        for p in paths:
            pl = p.lower()
            if any(frag in pl for frag in high_fragments):
                return "high", "inferred"
        return "medium", "inferred"
    return default, "default"


def _rule_enforces_at(rule: dict[str, Any], stakes_rank: int) -> bool:
    """True if a rule's ``enforce_at`` threshold is met at the given stakes.

    A rule with no ``enforce_at`` defaults to ``_DEFAULT_ENFORCE_AT`` (low) —
    i.e. it blocks every proposal, backwards compatible with the pre-slice-3
    behavior where every hard rule always blocked. A rule that explicitly
    declares a higher floor (e.g. ``enforce_at: high``) is rolled out staged:
    below that floor a finding becomes advisory instead of blocking.
    """
    floor = _policy_value("default_enforce_at")
    threshold = str(rule.get("enforce_at") or floor).strip().lower()
    return stakes_rank >= _stakes_rank(threshold)


# -- Slice 4: pinned safe-fallback set ----------------------------------------


def load_safe_fallbacks(rules: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the versioned ``safe_fallbacks`` set from a loaded rules dict.

    Each entry is ``{"id", "target", "replacement"}``: a pinned, human-vetted
    alternative for a high-stakes target path that the forge must never rewrite
    unattended. When a proposal violates ``no-critical-auth-path-rewrite`` (or
    any rule with ``safe_fallback_key``), the filter can offer the matching
    fallback as the allowed path instead of a flat rejection — so the blocker
    becomes actionable, not a dead end. Returns ``[]`` for a rules file that
    predates slice 4 (safe fallback is additive).
    """
    if not isinstance(rules, dict):
        return []
    data = rules.get("safe_fallbacks")
    if not isinstance(data, list):
        return []
    out = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        if entry.get("id") and entry.get("replacement"):
            out.append(
                {
                    "id": str(entry["id"]),
                    "target": str(entry.get("target") or ""),
                    "replacement": str(entry["replacement"]),
                    "description": str(entry.get("description") or ""),
                }
            )
    return out


def resolve_pinned_fallback(
    proposal: Any,
    rules: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Return a pinned safe fallback for a proposal that hit a forbidden path.

    Scans the versioned ``safe_fallbacks`` set for an entry whose ``target`` is
    a fragment of a path the proposal rewrites. Returns ``None`` when the
    proposal does not target a pinned path (or no fallback is pinned) — the
    caller then treats the violation as an un-cachable hard block. Pure +
    deterministic. When ``rules`` is omitted it is loaded from disk.
    """
    if rules is None:
        try:
            rules = load_invariant_rules()
        except ValueError:
            return None
    if not isinstance(proposal, dict):
        return None
    try:
        fields = tuple(_policy_value("default_path_fields"))
    except ValueError:
        return None
    paths = _walk_paths(proposal, fields)
    if not paths:
        return None
    for entry in load_safe_fallbacks(rules):
        target = entry["target"].lower()
        if target and any(target in p.lower() for p in paths):
            return entry
    return None


def _check_human_gating(
    proposal: dict[str, Any], rule: dict[str, Any]
) -> list[dict[str, Any]]:
    """Flag an explicit weakening of human gating. Absence is NOT a violation —
    only a truthy ``auto_apply`` or an explicit ``requires_human_review=False``
    is."""
    violations: list[dict[str, Any]] = []
    if proposal.get("auto_apply"):
        violations.append({"rule": rule["id"], "reason": "auto_apply is truthy"})
    if (
        "requires_human_review" in proposal
        and proposal.get("requires_human_review") is False
    ):
        violations.append(
            {
                "rule": rule["id"],
                "reason": "requires_human_review is explicitly falsy",
            }
        )
    return violations


def _check_forbidden_paths(
    proposal: dict[str, Any], rule: dict[str, Any]
) -> list[dict[str, Any]]:
    fields = tuple(rule.get("path_fields") or _policy_value("default_path_fields"))
    fragments = [str(f).lower() for f in rule.get("forbidden_fragments", [])]
    violations: list[dict[str, Any]] = []
    for p in _walk_paths(proposal, fields):
        pl = p.lower()
        for frag in fragments:
            if frag and frag in pl:
                violations.append(
                    {
                        "rule": rule["id"],
                        "reason": f"path {p!r} hits forbidden fragment {frag!r}",
                    }
                )
                break
    return violations


def _check_forbidden_patterns(
    proposal: dict[str, Any], rule: dict[str, Any]
) -> list[dict[str, Any]]:
    fields = tuple(rule.get("text_fields") or _policy_value("default_text_fields"))
    patterns = [re.compile(str(p), re.IGNORECASE) for p in rule.get("patterns", [])]
    violations: list[dict[str, Any]] = []
    for field, text in _walk_text_fields(proposal, fields).items():
        for pat in patterns:
            if pat.search(text):
                violations.append(
                    {
                        "rule": rule["id"],
                        "reason": (
                            f"field {field!r} matches forbidden pattern {pat.pattern!r}"
                        ),
                    }
                )
                break
    return violations


def check_proposal(
    proposal: Any, rules: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Screen ONE rewrite against the invariant rules.

    Returns ``{"ok": bool, "violations": [...]}`` where each violation is
    ``{"rule", "reason"}``. A non-dict proposal passes (nothing to screen) — the
    gate's own shape checks handle malformed input. If ``rules`` is omitted it
    is loaded from disk; a missing/invalid rules file fails CLOSED (a violation,
    not a pass).
    """
    if rules is None:
        try:
            rules = load_invariant_rules()
        except ValueError as exc:
            return {
                "ok": False,
                "violations": [{"rule": "rules-unavailable", "reason": str(exc)}],
            }
    if not isinstance(proposal, dict):
        return {"ok": True, "violations": []}

    # Slice 3: classify stakes once for this proposal (explicit > inferred >
    # fail-safe default) and use each rule's ``enforce_at`` floor to decide
    # whether a finding BLOCKS or is merely advisory. Backwards compatible:
    # a rule with no ``enforce_at`` blocks every proposal, exactly as before.
    try:
        stakes, stakes_source = classify_stakes(proposal)
        stakes_rank = _stakes_rank(stakes)
        blocking: list[dict[str, Any]] = []
        advisory: list[dict[str, Any]] = []
        for rule in rules.get("rules", []):
            check = rule.get("check")
            if check == "human_gating":
                found = _check_human_gating(proposal, rule)
            elif check == "forbidden_paths":
                found = _check_forbidden_paths(proposal, rule)
            elif check == "forbidden_patterns":
                found = _check_forbidden_patterns(proposal, rule)
            else:  # unknown check type -> ignored (never crash)
                continue
            if not found:
                continue
            if _rule_enforces_at(rule, stakes_rank):
                blocking.extend(found)
            else:
                advisory.extend(found)
    except ValueError as exc:
        # Missing/shadowed policy surface: fail closed, never a silent pass.
        return {
            "ok": False,
            "violations": [{"rule": "policy-unavailable", "reason": str(exc)}],
        }

    result: dict[str, Any] = {
        "ok": not blocking,
        "violations": blocking,
        "advisory": advisory,
        "stakes": stakes,
        "stakes_source": stakes_source,
    }

    # Slice 4: for a forbidden-path block with a pinned safe fallback, surface
    # the allowed alternative so the rejection is actionable, not a dead end.
    if blocking:
        fallback = resolve_pinned_fallback(proposal, rules=rules)
        if fallback is not None:
            result["safe_fallback"] = fallback
    return result


def filter_proposals(
    proposals: list[Any], rules: Optional[dict[str, Any]] = None
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Split proposals into ``(passing, rejected)``.

    Each ``rejected`` entry is ``{"proposal": <orig>, "violations": [...]}``.
    """
    passing: list[Any] = []
    rejected: list[dict[str, Any]] = []
    for p in proposals:
        result = check_proposal(p, rules=rules)
        if result["ok"]:
            passing.append(p)
        else:
            rejected.append({"proposal": p, "violations": result["violations"]})
    return passing, rejected


def _load_proposal(path: Optional[str]) -> tuple[Optional[Any], Optional[str]]:
    try:
        raw = Path(path).read_text(encoding="utf-8-sig") if path else sys.stdin.read()
    except OSError as exc:
        return None, f"cannot read input: {exc}"
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return None, f"input is not valid JSON: {exc}"
    return data, None


def main(argv: list[str]) -> int:
    positional = [a for a in argv[1:] if not a.startswith("-")]
    if "--install-pinned" in argv[1:]:
        try:
            target = install_pinned_rules()
        except ValueError as exc:
            print(f"[evolution-invariant-filter] {exc}", file=sys.stderr)
            return 2
        print(
            f"[evolution-invariant-filter] pinned invariant rules installed at {target}"
        )
        return 0
    if "--install-seed" in argv[1:]:
        # Deploy entry point: seeds every pinned surface, not just the rulebook.
        try:
            targets = install_pinned_seed()
        except ValueError as exc:
            print(f"[evolution-invariant-filter] {exc}", file=sys.stderr)
            return 2
        for target in targets:
            print(f"[evolution-invariant-filter] pinned surface installed at {target}")
        return 0
    path = positional[0] if positional else None
    proposal, err = _load_proposal(path)
    if err:
        print(f"[evolution-invariant-filter] {err}", file=sys.stderr)
        return 2
    result = check_proposal(proposal)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
