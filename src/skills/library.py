# src/skills/library.py
"""The installed skills, on disk under `SKILLS_DIR`.

    skills.json            where each source came from, and its skills; and
                           which source each id of a removed one belonged to
    installed/<folder>/    the skill folders of one source at one commit

`skills.json` is what counts. An install or update writes a new folder first
and then the list, so a crash or a failure at any point leaves the previous
state in force; folders the list does not name are leftovers, deleted by the
next change. Nothing is cached: `skills.json` is one small file, read when a
persona that has skills takes a turn.

Reading never fails: a damaged list reads as an empty library, with the error
in the log. Changing one is refused, since writing it back would drop
everything it still names.
"""

import contextlib
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from config import global_config
from src.skills.errors import SkillError, SkillNotFound
from src.skills.skill_md import SkillMd, parse_skill_md
from src.skills.source import GitSource, parse_git_source, split_at_ref
from src.utils.atomic_json import write_json_atomic
from src.utils.git_support import GitError, github_auth_args, run_git

logger = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
UPLOADS = "uploads"  # the source id all uploaded skills share

GIT_STEP_TIMEOUT_SECONDS = 120
MAX_SOURCE_BYTES = 50 * 1024 * 1024
MAX_SKILL_MD_BYTES = 1024 * 1024
PAGE_CHARS = 20_000
MAX_LISTED_FILES = 100

# One change at a time: they share the list and the clean-up of `installed/`.
_change_lock = threading.Lock()


@dataclass(frozen=True)
class Skill:
    id: str           # "<source>/<name>": what a persona's list holds
    name: str
    description: str
    path: Path        # the folder with its SKILL.md


@dataclass(frozen=True)
class SkillSource:
    id: str
    kind: str         # "git" | "upload"
    url: Optional[str] = None
    ref: Optional[str] = None
    subdir: Optional[str] = None
    commit: Optional[str] = None
    added_at: Optional[str] = None
    updated_at: Optional[str] = None
    skills: List[Skill] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)


def get_library() -> "SkillLibrary":
    """The library in the configured folder."""
    return SkillLibrary(global_config.SKILLS_DIR)


class SkillLibrary:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).absolute()  # `cc-*` gets these paths, and runs in another folder
        self._installed = self.root / "installed"
        self._list_file = self.root / "skills.json"

    # -- reading -------------------------------------------------------------

    def sources(self) -> List[SkillSource]:
        """Every source with its skills, both in alphabetical order."""
        try:
            entries = self._load()
        except SkillError as e:
            logger.error("Skill library: %s", e)
            return []
        return [self._source(source_id, entries[source_id]) for source_id in sorted(entries)]

    def skills(self) -> Dict[str, Skill]:
        """Every installed skill by id."""
        return {skill.id: skill for source in self.sources() for skill in source.skills}

    def read(self, skill_id: str, file: Optional[str] = None, offset: int = 0) -> Dict[str, Any]:
        """One page of a skill's instructions, or of another text file in its
        folder. Raises `SkillError` for anything outside the folder."""
        skill = self.skills().get(skill_id)
        if skill is None:
            raise SkillNotFound(f"There is no skill '{skill_id}' in the library.")
        result: Dict[str, Any] = {"skill": skill_id, "file": file or SKILL_FILE}
        if file is None or file == SKILL_FILE:
            text = parse_skill_md(self._read_text(skill, SKILL_FILE), skill.name).body
            result["files"] = _other_files(skill.path)
        else:
            text = self._read_text(skill, file)
        start = max(0, int(offset))
        end = start + PAGE_CHARS
        result["content"] = text[start:end]
        result["next_offset"] = end if end < len(text) else None
        return result

    @staticmethod
    def _read_text(skill: Skill, file: str) -> str:
        folder = skill.path.resolve()
        try:
            target = (folder / file).resolve()
            if not target.is_relative_to(folder):
                raise SkillError(f"'{file}' is outside the skill's folder.")
            if not target.is_file():
                raise SkillError(f"The skill has no file '{file}'. "
                                 f"Its files: {', '.join(_other_files(folder)) or 'none'}.")
            return target.read_bytes().decode("utf-8")
        except UnicodeDecodeError as e:
            raise SkillError(f"'{file}' is not a text file.") from e
        except (OSError, ValueError) as e:
            if isinstance(e, SkillError):
                raise
            raise SkillError(f"'{file}' cannot be read.") from e

    # -- changing ------------------------------------------------------------

    def add_git(self, address: str) -> SkillSource:
        """Install every skill in a git repository."""
        git = _resolve_link(parse_git_source(address))
        with _change_lock:
            entries, removed = self._load(), self._load_removed()
            for source_id, entry in entries.items():
                if entry["kind"] == "git" and _same_source(_git_source(entry), git):
                    raise SkillError(f"This source is already in the library as '{source_id}'. "
                                     "Use update to fetch its newest version.")
            source_id = _id_for(git, entries, removed)
            now = _now()
            with self._fetched(git) as (commit, checkout):
                entries[source_id] = {
                    "kind": "git", "url": git.url, "ref": git.ref, "subdir": git.subdir,
                    "added_at": now, "updated_at": now,
                    **self._install(source_id, git, commit, checkout),
                }
            removed.pop(source_id, None)
            self._save(entries, removed)
            return self._source(source_id, entries[source_id])

    def update(self, source_id: str) -> Tuple[SkillSource, bool]:
        """Install the newest commit of a repository. Returns the source, and
        whether anything changed. On any failure the installed version stays."""
        with _change_lock:
            entries = self._load()
            entry = self._git_entry(entries, source_id)
            git = _git_source(entry)
            with self._fetched(git) as (commit, checkout):
                if commit == entry["commit"] and not self._lost_files(entry):
                    return self._source(source_id, entry), False
                entries[source_id] = {
                    **entry, "updated_at": _now(), **self._install(source_id, git, commit, checkout),
                }
            self._save(entries)
            return self._source(source_id, entries[source_id]), True

    def remove(self, source_id: str) -> None:
        """Remove a repository and all its skills. Its id stays reserved for
        it: personas keep the skill ids they had, so another repository that
        got the id would have its skills switched on by nobody."""
        with _change_lock:
            entries, removed = self._load(), self._load_removed()
            entry = self._git_entry(entries, source_id)
            removed[source_id] = {key: entry[key] for key in ("url", "ref", "subdir")}
            del entries[source_id]
            self._save(entries, removed)

    def add_upload(self, data: bytes) -> Skill:
        """Install a single SKILL.md, replacing an uploaded skill of that name."""
        meta = _parse_file(data, None)
        with _change_lock:
            entries = self._load()
            now = _now()
            entry = entries.setdefault(UPLOADS, {"kind": "upload", "added_at": now, "skills": []})
            folder = f"{UPLOADS}-{meta.name}-{hashlib.sha256(data).hexdigest()[:12]}"
            with _reported():
                target = self._installed / folder
                target.mkdir(parents=True, exist_ok=True)
                (target / SKILL_FILE).write_bytes(data)
            entry["updated_at"] = now
            entry["skills"] = [s for s in entry["skills"] if s["name"] != meta.name]
            entry["skills"].append(_skill_entry(meta, folder))
            self._save(entries)
        return self.skills()[f"{UPLOADS}/{meta.name}"]

    def remove_upload(self, name: str) -> None:
        with _change_lock:
            entries = self._load()
            entry = entries.get(UPLOADS, {"skills": []})
            left = [s for s in entry["skills"] if s["name"] != name]
            if len(left) == len(entry["skills"]):
                raise SkillNotFound(f"There is no uploaded skill '{name}'.")
            entry["skills"] = left
            if not left:
                del entries[UPLOADS]
            self._save(entries)

    # -- fetching a repository -------------------------------------------------

    @contextlib.contextmanager
    def _fetched(self, git: GitSource) -> Iterator[Tuple[str, Path]]:
        """The commit `git` points at now, and a temporary checkout of it."""
        with _reported():
            self._installed.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self._installed, prefix=".fetch-") as tmp:
                checkout = Path(tmp) / "repo"
                checkout.mkdir()
                yield _checkout(git, checkout), checkout

    def _install(self, source_id: str, git: GitSource, commit: str, checkout: Path) -> Dict[str, Any]:
        """Put the skill folders of `checkout` in a new folder under
        `installed/`, and return what the list records about them."""
        base = checkout / git.subdir if git.subdir else checkout
        if not base.is_dir():
            raise SkillError(f"The repository has no folder '{git.subdir}'.")
        found, problems = _discover(base, root_name=git.name, whole_repo=git.subdir is None)
        if not found:
            reasons = f" ({'; '.join(problems)})" if problems else ""
            raise SkillError(f"No usable {SKILL_FILE} found in {git.url}{reasons}.")
        staged = checkout.parent / "skills"
        _copy_skills(base, [path for path, _ in found], staged)
        folder = f"{source_id}-{commit[:12]}"
        if (self._installed / folder).exists():  # the same commit again, to repair it
            folder += f"-{os.urandom(3).hex()}"
        staged.rename(self._installed / folder)
        return {
            "commit": commit, "problems": problems,
            "skills": [_skill_entry(meta, (Path(folder) / path).as_posix()) for path, meta in found],
        }

    # -- skills.json -----------------------------------------------------------

    def _load(self) -> Dict[str, Dict[str, Any]]:
        """The saved sources by id. Raises `SkillError` if the file is damaged."""
        try:
            data = json.loads(self._list_file.read_text(encoding="utf-8"))
            entries = dict(data["sources"])
            for source_id, entry in entries.items():
                self._source(source_id, entry)
            return entries
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise self._damaged(e) from e

    def _load_removed(self) -> Dict[str, Dict[str, Any]]:
        """The address of each removed source, by the id it had."""
        try:
            data = json.loads(self._list_file.read_text(encoding="utf-8"))
            removed = dict(data.get("removed") or {})
            for entry in removed.values():
                _git_source(entry)
            return removed
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise self._damaged(e) from e

    def _damaged(self, e: Exception) -> SkillError:
        return SkillError(f"{self._list_file} cannot be read ({e!r}). Repair the file, or delete "
                          "it to start with an empty library.")

    def _save(self, entries: Dict[str, Dict[str, Any]],
              removed: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Write the list, then delete the folders it no longer names.
        `removed` None = as it is in the file."""
        if removed is None:
            removed = self._load_removed()
        with _reported():
            write_json_atomic(self._list_file, {"sources": entries, "removed": removed}, indent=2)
        used = {Path(s["path"]).parts[0] for entry in entries.values() for s in entry["skills"]}
        for folder in self._installed.iterdir() if self._installed.is_dir() else ():
            if folder.name not in used:
                shutil.rmtree(folder, ignore_errors=True)

    def _source(self, source_id: str, entry: Dict[str, Any]) -> SkillSource:
        skills = [Skill(id=f"{source_id}/{s['name']}", name=s["name"], description=s["description"],
                        path=self._installed / s["path"])
                  for s in entry["skills"]]
        lost = [s.name for s in skills if not (s.path / SKILL_FILE).is_file()]
        problems = list(entry.get("problems") or [])
        if lost:
            problems.append(f"files missing on disk, use update to restore them: {', '.join(lost)}"
                            if entry["kind"] == "git" else
                            f"files missing on disk, upload again: {', '.join(lost)}")
        return SkillSource(
            id=source_id, kind=entry["kind"], url=entry.get("url"), ref=entry.get("ref"),
            subdir=entry.get("subdir"), commit=entry.get("commit"),
            added_at=entry.get("added_at"), updated_at=entry.get("updated_at"),
            skills=sorted((s for s in skills if s.name not in lost), key=lambda s: s.id),
            problems=problems,
        )

    def _lost_files(self, entry: Dict[str, Any]) -> bool:
        return any(not (self._installed / s["path"] / SKILL_FILE).is_file() for s in entry["skills"])

    @staticmethod
    def _git_entry(entries: Dict[str, Dict[str, Any]], source_id: str) -> Dict[str, Any]:
        entry = entries.get(source_id)
        if entry is None:
            raise SkillNotFound(f"There is no source '{source_id}' in the library.")
        if entry["kind"] != "git":
            raise SkillError("Uploaded skills are replaced or removed one at a time.")
        return entry


# -- helpers ------------------------------------------------------------------

@contextlib.contextmanager
def _reported() -> Iterator[None]:
    """Turn a disk or git failure into a `SkillError`."""
    try:
        yield
    except GitError as e:
        raise SkillError(e.stderr) from e
    except OSError as e:
        raise SkillError(f"The skill library could not be written: {e}") from e


def _git(cwd: str, *args: str) -> str:
    """Run git for a repository we do not trust. Only https may be used,
    redirects included. Symlinks come out as small text files, so no file in a
    repository can point outside it."""
    options = [
        "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
        "-c", "core.symlinks=false", *github_auth_args(),
    ]
    env = {"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    return run_git([*options, *args], cwd=cwd, env=env, timeout=GIT_STEP_TIMEOUT_SECONDS)


def _resolve_link(git: GitSource) -> GitSource:
    """Ask the repository where the branch ends in a link to a folder. When it
    cannot be asked, the fetch that follows says why."""
    if git.ref is None or git.subdir is None:
        return git
    try:
        listed = _git(tempfile.gettempdir(), "ls-remote", "--heads", "--tags", "--", git.url)
    except (GitError, UnicodeDecodeError):  # the second: a name that is not UTF-8
        return git
    # "<commit>\trefs/heads/<name>"
    names: Set[str] = {line.split("/", 2)[2] for line in listed.splitlines() if line.count("/") >= 2}
    return split_at_ref(git, names)


def _checkout(git: GitSource, into: Path) -> str:
    """Fetch one commit of `git` into the empty folder `into`. Returns its id.

    A fetch rather than a clone, because `clone --branch` cannot take a commit
    id.
    """
    def run(*args: str) -> str:
        return _git(str(into), *args)

    try:
        run("init", "-q")
        run("fetch", "-q", "--depth", "1", "--no-tags", "--", git.url, git.ref or "HEAD")
        run("checkout", "-q", "--detach", "FETCH_HEAD")
        return run("rev-parse", "HEAD").strip()
    except GitError as e:
        # git's own explanation is its first "fatal:" line; generic advice follows it.
        fatal = [line for line in e.stderr.splitlines() if line.startswith("fatal: ")]
        reason = fatal[0].removeprefix("fatal: ") if fatal else e.stderr
        if "could not read Username" in reason or "Authentication failed" in reason:
            # What GitHub answers for a private repository and for a misspelt one.
            reason = "it does not exist, or it is private and derpr has no access to it."
        at = f" at '{git.ref}'" if git.ref else ""
        raise SkillError(f"Could not fetch {git.url}{at}: {reason}") from e


def _discover(base: Path, root_name: str,
              whole_repo: bool) -> Tuple[List[Tuple[str, SkillMd]], List[str]]:
    """Every usable skill under `base` as (folder, SKILL.md), and what was
    wrong with the others. A SKILL.md inside a skill's folder is part of that
    skill; one at the top does not claim a whole repository that way."""
    folders: List[Path] = []
    for current, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d != ".git"]
        if SKILL_FILE in files:
            folders.append(Path(current).relative_to(base))
            if Path(current) != base or not whole_repo:
                dirs.clear()
    # Repositories repeat skills under .claude/ and the like: the visible one wins.
    folders.sort(key=lambda f: (any(p.startswith(".") for p in f.parts), len(f.parts), f.as_posix()))

    found: Dict[str, Tuple[str, SkillMd]] = {}
    problems: List[str] = []
    for folder in folders:
        path = (folder / SKILL_FILE).as_posix()
        # Bytes that are not UTF-8 become half characters, which cannot be sent
        # to the portal, or to Claude Code as a path.
        where = path.encode("utf-8", "replace").decode("utf-8")
        if where != path:
            problems.append(f"{where}: the name of its folder is not UTF-8 text")
            continue
        try:
            with open(base / folder / SKILL_FILE, "rb") as f:
                meta = _parse_file(f.read(MAX_SKILL_MD_BYTES + 1), folder.name or root_name)
        except SkillError as e:
            problems.append(f"{where}: {e}")
            continue
        first = found.setdefault(meta.name, (folder.as_posix(), meta))
        if first[1] != meta:
            problems.append(f"{where}: the name '{meta.name}' is already used by "
                            f"{(Path(first[0]) / SKILL_FILE).as_posix()}")
    return list(found.values()), problems


def _parse_file(data: bytes, folder: Optional[str]) -> SkillMd:
    if len(data) > MAX_SKILL_MD_BYTES:
        raise SkillError(f"{SKILL_FILE} is too large (over {MAX_SKILL_MD_BYTES:,} bytes)")
    try:
        return parse_skill_md(data.decode("utf-8"), folder)
    except UnicodeDecodeError as e:
        raise SkillError(f"{SKILL_FILE} is not UTF-8 text") from e


def _copy_skills(base: Path, folders: List[str], to: Path) -> None:
    """Copy the skill folders only: a skill often lives in a much larger
    repository, and nothing outside its folder can be read anyway."""
    if "." in folders:  # the whole repository is a skill, and contains the others
        folders = ["."]
    size = sum(path.stat().st_size for folder in folders for path in _files(base / folder))
    if size > MAX_SOURCE_BYTES:
        raise SkillError(f"The skills are too large ({size:,} bytes, limit {MAX_SOURCE_BYTES:,}). "
                         "Link to one skill's folder to add only that one.")
    for folder in folders:
        for path in _files(base / folder):
            target = to / path.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)  # with its mode: a script stays executable


def _files(folder: Path) -> Iterator[Path]:
    """Every regular file under `folder`, except git's own."""
    for current, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in sorted(files):
            path = Path(current) / name
            if name != ".git" and not path.is_symlink():
                yield path


def _other_files(folder: Path) -> List[str]:
    names = [p.relative_to(folder).as_posix() for p in _files(folder)]
    names.remove(SKILL_FILE)
    if len(names) > MAX_LISTED_FILES:
        names[MAX_LISTED_FILES:] = [f"... and {len(names) - MAX_LISTED_FILES} more"]
    return names


def _skill_entry(meta: SkillMd, path: str) -> Dict[str, str]:
    return {"name": meta.name, "description": meta.description, "path": path}


def _git_source(entry: Dict[str, Any]) -> GitSource:
    return GitSource(url=entry["url"], ref=entry["ref"], subdir=entry["subdir"])


def _same_source(a: GitSource, b: GitSource) -> bool:
    def key(git: GitSource) -> Tuple[str, Optional[str], Optional[str]]:
        return git.url.lower().removesuffix(".git"), git.ref, git.subdir
    return key(a) == key(b)


def _id_for(git: GitSource, entries: Dict[str, Dict[str, Any]],
            removed: Dict[str, Dict[str, Any]]) -> str:
    """The id `git` had before it was removed, or else one no source has had."""
    for source_id, entry in removed.items():
        if source_id not in entries and _same_source(_git_source(entry), git):
            return source_id
    taken = {*entries, *removed, UPLOADS}
    wanted = git.suggested_id
    candidate, n = wanted, 2
    while candidate in taken:
        candidate, n = f"{wanted}-{n}", n + 1
    return candidate


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
