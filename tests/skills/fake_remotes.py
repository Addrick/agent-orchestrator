# tests/skills/fake_remotes.py
"""Skill repositories to install from: local git repos standing in for remotes."""

import subprocess
from pathlib import Path
from typing import Mapping, Optional, Union


def skill_md(name: Optional[str], description: Optional[str] = "Does a thing.",
             body: str = "Follow these steps.") -> str:
    lines = ["---"]
    if name is not None:
        lines.append(f"name: {name}")
    if description is not None:
        lines.append(f"description: {description}")
    return "\n".join(lines + ["---", "", body, ""])


class Repo:
    """One fake remote: a normal local repo you commit to."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.path, check=True, capture_output=True, text=True,
        ).stdout.strip()

    def commit(self, files: Mapping[str, Union[str, bytes, None]]) -> str:
        """Write (None = delete) `files`, commit, return the commit id."""
        for name, content in files.items():
            target = self.path / name
            if content is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")
        return self.git("rev-parse", "HEAD")


class Remotes:
    def __init__(self, root: Path) -> None:
        self.root = root

    def repo(self, address: str, files: Mapping[str, Union[str, bytes, None]]) -> Repo:
        """Create `https://<address>` holding `files`."""
        repo = Repo(self.root / address)
        repo.commit(files)
        return repo
