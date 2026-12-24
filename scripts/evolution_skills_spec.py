#!/usr/bin/env python3
"""Check every ``skills/**/SKILL.md`` against the Agent Skills spec (agentskills.io, #125).

Required: YAML frontmatter with ``name`` (<= 64 chars, equal to the folder name) and
``description`` (<= 1024 chars). Extra fields are tolerated by the spec and not reported.
The "Run skills spec check" step of lint.yml runs this, and evolution_admission.py
requires that step for skill changes.

Usage: python scripts/evolution_skills_spec.py [skills_dir]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hermes_yaml

MAX_LENGTHS = {"name": 64, "description": 1024}
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def check_skill(path: Path) -> list[str]:
    """Spec violations of one SKILL.md (empty == conforming)."""
    match = _FRONTMATTER.match(path.read_text(encoding="utf-8-sig"))
    if not match:
        return ["no YAML frontmatter (--- block)"]
    try:
        meta = hermes_yaml.safe_load(match.group(1))
    except hermes_yaml.YAMLError:
        return ["frontmatter is not valid YAML"]
    if not isinstance(meta, dict):
        meta = {}
    violations = []
    for key, limit in MAX_LENGTHS.items():
        value = meta.get(key)
        if not isinstance(value, str) or not value.strip():
            violations.append(f"missing required '{key}' in frontmatter")
        elif len(value) > limit:
            violations.append(f"{key} is {len(value)} chars (max {limit})")
    name = meta.get("name")
    if isinstance(name, str) and name.strip() and name != path.parent.name:
        violations.append(f"name '{name}' does not match folder name '{path.parent.name}'")
    return violations


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0] if args else "skills")
    skills = sorted(root.rglob("SKILL.md"))
    if not skills:
        print(f"SPEC_VIOLATION: no SKILL.md under {root}")
        return 1
    failed = [f"SPEC_VIOLATION: {path}: {message}" for path in skills for message in check_skill(path)]
    print("\n".join(failed) if failed else f"skills spec check passed ({len(skills)} skills)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
