"""scripts/evolution_skills_spec.py: the Agent Skills check admission requires for skill changes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import evolution_skills_spec as spec


def _skill(tmp_path, frontmatter, folder="demo"):
    path = tmp_path / folder / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(frontmatter + "\nbody\n", encoding="utf-8")
    return path


def test_a_conforming_skill_passes(tmp_path):
    _skill(tmp_path, "---\nname: demo\ndescription: Does a thing.\nauthor: extra field\n---")
    assert spec.main([str(tmp_path)]) == 0


@pytest.mark.parametrize("frontmatter", [
    "no frontmatter at all",
    "---\nname: [\n---",
    "---\ndescription: no name\n---",
    "---\nname: demo\n---",
    "---\nname: other\ndescription: wrong folder\n---",
    "---\nname: demo\ndescription: " + "x" * 1025 + "\n---",
])
def test_each_violation_fails_the_check(tmp_path, frontmatter):
    _skill(tmp_path, frontmatter)
    assert spec.main([str(tmp_path)]) == 1


def test_an_empty_tree_is_not_a_pass(tmp_path):
    assert spec.main([str(tmp_path)]) == 1
