# Lab 8 - provided checks of the repository itself. Do not change this file.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_agents_md_has_the_required_sections():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for heading in ["## Project", "## Commands", "## Structure", "## Rules"]:
        assert heading in text, f"AGENTS.md needs a '{heading}' section"
    assert "pytest" in text, "AGENTS.md must say how to run the tests"
    assert len(text.split()) >= 80, "AGENTS.md is too short to be useful (at least 80 words)"


def test_gitignore_keeps_data_and_models_out():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in text
    assert "model.json" in text
