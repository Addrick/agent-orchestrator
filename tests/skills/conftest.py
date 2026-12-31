# tests/skills/conftest.py
"""Fixtures for the skill library (DP-567).

Installs run real git. The library only accepts https:// addresses, so the
remotes here are local repos that a throwaway global gitconfig maps
`https://<host>/` onto: the address checks and the git calls under test are the
production ones, and nothing touches the network.
"""

from typing import Dict, Union

import pytest

from config import global_config
from src.skills.library import SkillLibrary
from tests.skills.fake_remotes import Remotes, skill_md

HOSTS = ("github.com", "gitlab.com", "git.example.test")


@pytest.fixture
def remotes(tmp_path, monkeypatch) -> Remotes:
    root = tmp_path / "remotes"
    root.mkdir()
    config = ["[user]", "name = t", "email = t@example.test", "[commit]", "gpgsign = false"]
    for host in HOSTS:
        config += [f'[url "file://{root}/{host}/"]', f"insteadOf = https://{host}/"]
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text("\n".join(config) + "\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    # Settings the machine running the tests may carry (credential rewrites).
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    # The library allows only https; this git variable overrides that for the
    # rewritten file:// addresses.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    return Remotes(root)


@pytest.fixture
def library(tmp_path, monkeypatch) -> SkillLibrary:
    """An empty library, and the one `get_library()` returns."""
    root = tmp_path / "skills"
    monkeypatch.setattr(global_config, "SKILLS_DIR", root)
    return SkillLibrary(root)


@pytest.fixture
def files() -> Dict[str, Union[str, bytes, None]]:
    """A repo with two skills, one with supporting files."""
    return {
        "README.md": "about",
        "skills/pdf/SKILL.md": skill_md("pdf", "Work with PDF files.", "Use pypdf."),
        "skills/pdf/reference/forms.md": "Form fields.",
        "skills/pdf/logo.png": b"\x89PNG\x00\xff",
        "skills/notes/SKILL.md": skill_md("notes", "Take notes."),
    }
