# src/skills/source.py
"""Reading the address of a skill repository.

Only https is accepted. The address is typed by the operator but handed to
git, which also understands local paths and transports that run a command
(`ext::`), so it is parsed and rebuilt here and never passed on as typed.
"""

import re
from dataclasses import dataclass, replace
from typing import Collection, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

from src.skills.errors import SkillError

_SHORTHAND = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
_HOST = re.compile(r"[A-Za-z0-9.-]+")
_REPO_PART = re.compile(r"[\w.~-]+")
# No leading '-' (git would read an option) and none of ':' '+' '*', which
# have a meaning in a fetch refspec.
_REF = re.compile(r"[A-Za-z0-9_][\w./-]*")

_USAGE = ("Give the https:// address of a git repository, a GitHub or GitLab link to a folder "
          "in one, or owner/repo for GitHub.")


@dataclass(frozen=True)
class GitSource:
    """`url` at `ref` (None = the default branch), limited to `subdir`."""
    url: str
    ref: Optional[str] = None
    subdir: Optional[str] = None

    @property
    def name(self) -> str:
        """The last part of the address: the folder, or the repository."""
        return (self.subdir or self.url).split("/")[-1].removesuffix(".git")

    @property
    def suggested_id(self) -> str:
        """`owner-repo`, plus the folder's name for a folder link."""
        parts = [p.removesuffix(".git") for p in urlsplit(self.url).path.split("/") if p]
        if self.subdir:
            parts.append(self.name)
        return re.sub(r"[^a-z0-9._-]+", "-", "-".join(parts).lower()).strip("-.") or "skills"


def parse_git_source(text: str) -> GitSource:
    """Turn what the operator typed into a `GitSource`, or raise `SkillError`."""
    text = text.strip()
    if _SHORTHAND.fullmatch(text):
        text = f"https://github.com/{text}"
    host, netloc, parts = _split_url(text)
    repo, ref, subdir = _split_path(host, parts)
    if not repo or not all(_REPO_PART.fullmatch(p) and p not in (".", "..") for p in repo):
        raise SkillError(f"That is not the address of a repository. {_USAGE}")
    if ref is not None and not _REF.fullmatch(ref):
        raise SkillError(f"{ref!r} is not a usable branch, tag or commit.")
    if any(p in (".", "..") or "\x00" in p or "/" in p for p in subdir):
        raise SkillError("The folder in the link is not valid.")
    return GitSource(url=f"https://{netloc}/{'/'.join(repo)}", ref=ref, subdir="/".join(subdir) or None)


def split_at_ref(git: GitSource, names: Collection[str]) -> GitSource:
    """`git` with its ref and folder split where the repository's branch and
    tag `names` say. A link does not: in `tree/feature/x/pdf` the branch can be
    `feature` or `feature/x`. Unchanged when no name fits (a commit id)."""
    if git.ref is None or git.subdir is None:
        return git
    parts = [git.ref, *git.subdir.split("/")]
    for end in range(1, len(parts) + 1):
        ref = "/".join(parts[:end])
        if ref in names and _REF.fullmatch(ref):
            return replace(git, ref=ref, subdir="/".join(parts[end:]) or None)
    return git


def _split_url(text: str) -> Tuple[str, str, List[str]]:
    """The host, the host with its port, and the parts of the path."""
    if not text.lower().startswith("https://"):
        raise SkillError(f"Only https:// addresses are supported. {_USAGE}")
    if re.search(r"[\s\x00-\x1f\\]", text):
        raise SkillError(f"The address contains a space or a control character. {_USAGE}")
    try:
        split = urlsplit(text)
        host, port = (split.hostname or "").lower(), split.port
    except ValueError as e:
        raise SkillError(f"That is not a valid address. {_USAGE}") from e
    if "@" in split.netloc:
        # The library list is readable without a token and is saved to disk.
        raise SkillError("Remove the user name or password from the address: it would be stored "
                         "and shown with the skill.")
    if not _HOST.fullmatch(host):
        raise SkillError(f"That is not a valid address. {_USAGE}")
    if host == "www.github.com":
        host = "github.com"
    netloc = f"{host}:{port}" if port else host
    return host, netloc, [unquote(p) for p in split.path.split("/") if p]


def _split_path(host: str, parts: List[str]) -> Tuple[List[str], Optional[str], List[str]]:
    """The repository's path, and the ref and folder of a link into it."""
    if host == "github.com":
        repo, rest = parts[:2], parts[2:]
        if len(repo) < 2:
            return [], None, []
    elif "-" in parts:  # GitLab: <group>/<repo>/-/tree/<ref>/<folder>
        cut = parts.index("-")
        repo, rest = parts[:cut], parts[cut + 1:]
    else:
        repo, rest = parts, []
    if repo and host == "github.com":
        repo = [repo[0], repo[1].removesuffix(".git")]
    if not rest:
        return repo, None, []
    if rest[0] not in ("tree", "blob") or len(rest) < 2:
        raise SkillError(f"That link is not to a repository or to a folder in one. {_USAGE}")
    folder = rest[2:]
    if rest[0] == "blob":  # a link to a file: use the folder it is in
        folder = folder[:-1]
    return repo, rest[1], folder
