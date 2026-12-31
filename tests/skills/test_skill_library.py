# tests/skills/test_skill_library.py
"""Installing, updating, removing and reading skills (docs/user_guide.md, "Skills")."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.skills import library as library_module
from src.skills.errors import SkillError, SkillNotFound
from src.skills.library import SkillLibrary, get_library
from tests.skills.fake_remotes import skill_md

SKILLS = "github.com/acme/skills"


def installed_dirs(library):
    folder = library.root / "installed"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# -- adding a repository -----------------------------------------------------

def test_a_new_library_is_empty(library):
    assert library.sources() == []
    assert library.skills() == {}
    assert not library.root.exists()  # reading creates nothing


def test_add_lists_every_skill_in_the_repo(library, remotes, files):
    repo = remotes.repo(SKILLS, files)
    source = library.add_git("acme/skills")
    assert source.id == "acme-skills"
    assert source.kind == "git"
    assert source.url == "https://github.com/acme/skills"
    assert source.commit == repo.git("rev-parse", "HEAD")
    assert source.added_at and source.updated_at
    assert [s.id for s in source.skills] == ["acme-skills/notes", "acme-skills/pdf"]
    assert source.problems == []
    assert library.skills()["acme-skills/pdf"].description == "Work with PDF files."
    # another process (or the next start) sees the same thing
    assert SkillLibrary(library.root).sources() == library.sources()


def test_only_skill_folders_are_kept(library, remotes, files):
    remotes.repo(SKILLS, {**files, "src/huge.txt": "x"})
    library.add_git("acme/skills")
    kept = {p.name for p in library.root.rglob("*")}
    assert "forms.md" in kept
    assert not {"README.md", "huge.txt", ".git"} & kept


def test_a_repo_that_is_one_skill(library, remotes):
    remotes.repo("github.com/acme/pdf-skill", {"SKILL.md": skill_md("pdf"), "ref.md": "more"})
    source = library.add_git("acme/pdf-skill")
    assert [s.id for s in source.skills] == ["acme-pdf-skill/pdf"]
    assert library.read("acme-pdf-skill/pdf")["files"] == ["ref.md"]


def test_a_root_skill_does_not_hide_the_others(library, remotes, files):
    remotes.repo(SKILLS, {**files, "SKILL.md": skill_md("overview")})
    assert len(library.add_git("acme/skills").skills) == 3


def test_a_skill_md_inside_a_skill_belongs_to_it(library, remotes, files):
    remotes.repo(SKILLS, {**files, "skills/pdf/template/SKILL.md": skill_md("example")})
    source = library.add_git("acme/skills")
    assert [s.name for s in source.skills] == ["notes", "pdf"]
    assert "template/SKILL.md" in library.read("acme-skills/pdf")["files"]


def test_a_skill_md_inside_a_linked_skill_belongs_to_it(library, remotes, files):
    remotes.repo(SKILLS, {**files, "skills/pdf/template/SKILL.md": skill_md("example")})
    source = library.add_git("https://github.com/acme/skills/tree/main/skills/pdf")
    assert [s.name for s in source.skills] == ["pdf"]
    assert "template/SKILL.md" in library.read("acme-skills-pdf/pdf")["files"]


def test_a_script_stays_executable(library, remotes, files):
    """A `cc-*` persona runs it from the installed folder."""
    repo = remotes.repo(SKILLS, {**files, "skills/pdf/run.sh": "#!/bin/sh\n"})
    (repo.path / "skills/pdf/run.sh").chmod(0o755)
    repo.commit({})
    library.add_git("acme/skills")
    folder = library.skills()["acme-skills/pdf"].path
    assert os.access(folder / "run.sh", os.X_OK)
    assert not os.access(folder / "SKILL.md", os.X_OK)


def test_a_link_to_a_branch_with_a_slash(library, remotes, files):
    repo = remotes.repo(SKILLS, files)
    repo.git("branch", "feature/x")
    source = library.add_git("https://github.com/acme/skills/tree/feature/x/skills/pdf")
    assert (source.ref, source.subdir) == ("feature/x", "skills/pdf")
    assert [s.id for s in source.skills] == ["acme-skills-pdf/pdf"]
    assert library.update(source.id) == (source, False)


@pytest.mark.skipif(sys.platform != "linux", reason="the file system refuses such a name")
def test_a_link_works_beside_a_tag_that_is_not_utf8(library, remotes, files):
    repo = remotes.repo(SKILLS, files)
    subprocess.run([b"git", b"tag", b"caf\xe9"], cwd=repo.path, check=True)
    source = library.add_git("https://github.com/acme/skills/tree/main/skills/pdf")
    assert (source.ref, source.subdir) == ("main", "skills/pdf")


@pytest.mark.skipif(sys.platform != "linux", reason="the file system refuses such a name")
@pytest.mark.parametrize("text", [skill_md("cafe"), "no front matter"])
def test_a_skill_in_a_folder_that_is_not_utf8_is_a_problem(library, remotes, files, text):
    """Its path could be sent neither to the portal nor to Claude Code."""
    repo = remotes.repo(SKILLS, files)
    folder = os.fsencode(repo.path / "skills") + b"/caf\xe9"
    os.mkdir(folder)
    with open(folder + b"/SKILL.md", "w", encoding="utf-8") as f:
        f.write(text)
    repo.commit({})
    source = library.add_git("acme/skills")
    assert [s.name for s in source.skills] == ["notes", "pdf"]
    [problem] = source.problems
    assert problem.encode("utf-8") == b"skills/caf?/SKILL.md: the name of its folder is not UTF-8 text"


def test_a_folder_link_adds_only_that_folder(library, remotes, files):
    remotes.repo(SKILLS, files)
    source = library.add_git("https://github.com/acme/skills/tree/main/skills/pdf")
    assert [s.id for s in source.skills] == ["acme-skills-pdf/pdf"]
    assert source.subdir == "skills/pdf"


@pytest.mark.parametrize("pin", ["branch", "tag", "commit"])
def test_a_link_can_pin_a_branch_tag_or_commit(library, remotes, files, pin):
    repo = remotes.repo(SKILLS, files)
    first = repo.git("rev-parse", "HEAD")
    repo.git("branch", "old")
    repo.git("tag", "v1")
    repo.commit({"skills/pdf/SKILL.md": skill_md("pdf", "Newer.")})
    ref = {"branch": "old", "tag": "v1", "commit": first}[pin]
    source = library.add_git(f"https://github.com/acme/skills/tree/{ref}")
    assert source.commit == first
    assert source.ref == ref


def test_unusable_skills_are_listed_as_problems(library, remotes, files):
    remotes.repo(SKILLS, {
        **files,
        "skills/broken/SKILL.md": "no front matter",
        "skills/zz-copy/SKILL.md": skill_md("pdf", "A different pdf skill."),
    })
    source = library.add_git("acme/skills")
    assert [s.name for s in source.skills] == ["notes", "pdf"]
    assert library.skills()["acme-skills/pdf"].description == "Work with PDF files."
    assert len(source.problems) == 2
    assert any("skills/broken/SKILL.md" in p and "front matter" in p for p in source.problems)
    assert any("skills/zz-copy/SKILL.md" in p and "'pdf'" in p for p in source.problems)


def test_a_mirrored_copy_of_a_skill_is_not_a_problem(library, remotes, files):
    """Repos often ship the same skill under .claude/ and .agents/."""
    remotes.repo(SKILLS, {**files, ".claude/skills/pdf/SKILL.md": files["skills/pdf/SKILL.md"]})
    source = library.add_git("acme/skills")
    assert [s.name for s in source.skills] == ["notes", "pdf"]
    assert source.problems == []
    assert "reference/forms.md" in library.read("acme-skills/pdf")["files"]  # the visible one wins


@pytest.mark.parametrize("content,reason", [
    ({"README.md": "hi"}, "SKILL.md"),
    ({"a/SKILL.md": "no front matter"}, "front matter"),
])
def test_a_repo_with_no_usable_skill_is_not_added(library, remotes, content, reason):
    remotes.repo(SKILLS, content)
    with pytest.raises(SkillError, match=reason):
        library.add_git("acme/skills")
    assert library.sources() == []
    assert installed_dirs(library) == []


def test_a_missing_folder_is_reported(library, remotes, files):
    remotes.repo(SKILLS, files)
    with pytest.raises(SkillError, match="skills/nope"):
        library.add_git("https://github.com/acme/skills/tree/main/skills/nope")


def test_a_repo_that_cannot_be_fetched(library, remotes):
    with pytest.raises(SkillError) as e:
        library.add_git("acme/missing")
    assert "https://github.com/acme/missing" in str(e.value)
    assert "credential" not in str(e.value)  # git's own reason, not our command line
    assert library.sources() == []


@pytest.mark.parametrize("stderr,shown", [
    ("fatal: could not read Username for 'https://github.com': terminal prompts disabled", "it is private"),
    ("remote: Invalid username or token.\nfatal: Authentication failed for 'https://github.com/a/b/'", "it is private"),
    ("fatal: couldn't find remote ref nope\nfatal: more\n\nPlease check", "couldn't find remote ref nope"),
    ("git timed out after 120s.", "git timed out after 120s."),
])
def test_a_failed_fetch_is_explained_in_one_line(library, monkeypatch, stderr, shown):
    def fail(*args, **kwargs):
        raise library_module.GitError("git -c ... failed", stderr)

    monkeypatch.setattr(library_module, "run_git", fail)
    with pytest.raises(SkillError) as e:
        library.add_git("a/b")
    assert shown in str(e.value)
    assert "\n" not in str(e.value) and "Please" not in str(e.value)


def test_adding_the_same_source_twice_is_refused(library, remotes, files):
    remotes.repo(SKILLS, files)
    library.add_git("acme/skills")
    with pytest.raises(SkillError, match="already"):
        library.add_git("https://github.com/acme/skills.git")


def test_two_sources_never_share_an_id(library, remotes, files):
    remotes.repo(SKILLS, files)
    remotes.repo("gitlab.com/acme/skills", files)
    library.add_git("acme/skills")
    second = library.add_git("https://gitlab.com/acme/skills")
    assert second.id == "acme-skills-2"
    assert {"acme-skills/pdf", "acme-skills-2/pdf"} <= set(library.skills())


def test_a_source_over_the_size_limit_is_refused(library, remotes, files, monkeypatch):
    monkeypatch.setattr(library_module, "MAX_SOURCE_BYTES", 1000)
    remotes.repo(SKILLS, {**files, "skills/pdf/big.bin": b"x" * 2000})
    with pytest.raises(SkillError, match="too large"):
        library.add_git("acme/skills")
    assert installed_dirs(library) == []


def test_an_oversized_skill_md_is_a_problem_not_a_skill(library, remotes, files, monkeypatch):
    monkeypatch.setattr(library_module, "MAX_SKILL_MD_BYTES", 200)
    remotes.repo(SKILLS, {**files, "skills/notes/SKILL.md": skill_md("notes", body="x" * 300)})
    source = library.add_git("acme/skills")
    assert [s.name for s in source.skills] == ["pdf"]
    assert "too large" in source.problems[0]


def test_git_is_limited_to_https_and_cannot_prompt(library, monkeypatch):
    """The checks around git, as git receives them."""
    calls = []

    def fake_git(args, cwd=None, env=None, timeout=None):
        calls.append((args, env, timeout))
        raise library_module.GitError("boom")

    monkeypatch.setattr(library_module, "run_git", fake_git)
    monkeypatch.setenv("GH_TOKEN", "gh-secret")
    with pytest.raises(SkillError):
        library.add_git("acme/skills")
    args, env, timeout = calls[0]
    assert "protocol.allow=never" in args and "protocol.https.allow=always" in args
    assert "core.symlinks=false" in args
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert timeout == library_module.GIT_STEP_TIMEOUT_SECONDS
    assert not any("gh-secret" in a for a in args)


@pytest.mark.parametrize("token", [None, "gh-secret"])
def test_the_github_token_is_offered_to_github_only(monkeypatch, token):
    from src.utils.git_support import github_auth_args
    if token:
        monkeypatch.setenv("GH_TOKEN", token)
    else:
        monkeypatch.delenv("GH_TOKEN", raising=False)
    args = github_auth_args()
    assert bool(args) is bool(token)
    assert all("credential.https://github.com.helper=" in a for a in args if a != "-c")
    assert "gh-secret" not in " ".join(args)


# -- updating ----------------------------------------------------------------

def test_update_fetches_the_newest_commit(library, remotes, files):
    repo = remotes.repo(SKILLS, files)
    old = library.add_git("acme/skills")
    newest = repo.commit({
        "skills/pdf/SKILL.md": skill_md("pdf", "Now better.", "Use pikepdf."),
        "skills/notes/SKILL.md": None,
        "skills/csv/SKILL.md": skill_md("csv"),
    })
    source, changed = library.update("acme-skills")
    assert changed
    assert source.commit == newest != old.commit
    assert source.added_at == old.added_at
    assert set(library.skills()) == {"acme-skills/csv", "acme-skills/pdf"}
    assert "pikepdf" in library.read("acme-skills/pdf")["content"]
    assert len(installed_dirs(library)) == 1  # the old copy is gone


def test_update_without_new_commits_changes_nothing(library, remotes, files):
    remotes.repo(SKILLS, files)
    before = library.add_git("acme/skills")
    source, changed = library.update("acme-skills")
    assert not changed
    assert source == before


def test_update_restores_files_lost_from_disk(library, remotes, files):
    remotes.repo(SKILLS, files)
    library.add_git("acme/skills")
    (library.root / "installed" / installed_dirs(library)[0] / "skills/pdf/SKILL.md").unlink()
    [source] = library.sources()
    assert [s.name for s in source.skills] == ["notes"]
    assert any("pdf" in p and "update" in p for p in source.problems)
    source, changed = library.update("acme-skills")
    assert changed
    assert "acme-skills/pdf" in library.skills()


@pytest.mark.parametrize("breakage", ["remote gone", "no skills left"])
def test_a_failed_update_keeps_the_installed_version(library, remotes, files, breakage):
    repo = remotes.repo(SKILLS, files)
    before = library.add_git("acme/skills")
    if breakage == "remote gone":
        repo.path.rename(repo.path.with_name("moved"))
    else:
        repo.commit({"skills/pdf/SKILL.md": None, "skills/notes/SKILL.md": None})
    with pytest.raises(SkillError):
        library.update("acme-skills")
    assert library.sources() == [before]
    assert "pypdf" in library.read("acme-skills/pdf")["content"]
    assert len(installed_dirs(library)) == 1


# -- removing ----------------------------------------------------------------

def test_remove_deletes_the_source_and_its_files(library, remotes, files):
    remotes.repo(SKILLS, files)
    library.add_git("acme/skills")
    library.remove("acme-skills")
    assert library.sources() == []
    assert installed_dirs(library) == []


def test_adding_a_removed_source_again_gives_the_same_ids(library, remotes, files):
    remotes.repo(SKILLS, files)
    ids = [s.id for s in library.add_git("acme/skills").skills]
    library.remove("acme-skills")
    assert [s.id for s in library.add_git("acme/skills").skills] == ids


def test_another_repository_does_not_get_a_removed_ones_id(library, remotes, files):
    """Personas keep the ids: its skills would be on with nobody switching them on."""
    remotes.repo(SKILLS, files)
    remotes.repo("gitlab.com/acme/skills", files)
    library.add_git("acme/skills")
    library.remove("acme-skills")
    library.add_upload(skill_md("a").encode())  # another change keeps the record
    assert library.add_git("https://gitlab.com/acme/skills").id == "acme-skills-2"
    assert library.add_git("acme/skills").id == "acme-skills"


def test_a_source_with_a_numbered_id_gets_it_back(library, remotes, files):
    remotes.repo(SKILLS, files)
    remotes.repo("gitlab.com/acme/skills", files)
    library.add_git("acme/skills")
    library.add_git("https://gitlab.com/acme/skills")
    library.remove("acme-skills")
    library.remove("acme-skills-2")
    assert library.add_git("https://gitlab.com/acme/skills").id == "acme-skills-2"


def test_a_list_saved_without_removed_sources_loads(installed):
    manifest = installed.root / "skills.json"
    data = json.loads(manifest.read_text())
    del data["removed"]
    manifest.write_text(json.dumps(data))
    installed.remove("acme-skills")
    assert installed.sources() == []


@pytest.mark.parametrize("call", [
    lambda lib: lib.update("nope"), lambda lib: lib.remove("nope"),
    lambda lib: lib.remove_upload("nope"), lambda lib: lib.read("nope/x"),
])
def test_unknown_names_are_not_found(library, call):
    with pytest.raises(SkillNotFound):
        call(library)


# -- uploads -----------------------------------------------------------------

def test_upload_a_single_file_skill(library):
    skill = library.add_upload(skill_md("tone", "House style.", "Be brief.").encode())
    assert skill.id == "uploads/tone"
    [source] = library.sources()
    assert (source.id, source.kind, source.url, source.commit) == ("uploads", "upload", None, None)
    assert "Be brief." in library.read("uploads/tone")["content"]


def test_uploading_the_same_name_replaces_it(library):
    library.add_upload(skill_md("tone", body="old").encode())
    library.add_upload(skill_md("other").encode())
    library.add_upload(skill_md("tone", body="new").encode())
    assert set(library.skills()) == {"uploads/other", "uploads/tone"}
    assert "new" in library.read("uploads/tone")["content"]
    assert len(installed_dirs(library)) == 2


def test_uploads_are_removed_one_at_a_time(library):
    library.add_upload(skill_md("a").encode())
    library.add_upload(skill_md("b").encode())
    library.remove_upload("a")
    assert set(library.skills()) == {"uploads/b"}
    library.remove_upload("b")
    assert library.sources() == []
    assert installed_dirs(library) == []


def test_the_uploads_group_is_not_a_repository(library):
    library.add_upload(skill_md("a").encode())
    with pytest.raises(SkillError):
        library.update("uploads")
    with pytest.raises(SkillError):
        library.remove("uploads")
    assert "uploads/a" in library.skills()


def test_a_repository_cannot_take_the_uploads_name(library, remotes, files):
    remotes.repo("git.example.test/uploads", files)
    assert library.add_git("https://git.example.test/uploads").id != "uploads"


@pytest.mark.parametrize("data", [b"\xff\xfe\x00bad", b"no front matter", b""])
def test_an_unusable_upload_is_refused(library, data):
    with pytest.raises(SkillError):
        library.add_upload(data)
    assert library.sources() == []


def test_an_oversized_upload_is_refused(library, monkeypatch):
    monkeypatch.setattr(library_module, "MAX_SKILL_MD_BYTES", 100)
    with pytest.raises(SkillError, match="too large"):
        library.add_upload(skill_md("a", body="x" * 200).encode())


# -- reading -----------------------------------------------------------------

@pytest.fixture
def installed(library, remotes, files):
    remotes.repo(SKILLS, files)
    library.add_git("acme/skills")
    return library


def test_read_gives_the_instructions_and_the_other_files(installed):
    result = installed.read("acme-skills/pdf")
    assert result["skill"] == "acme-skills/pdf"
    assert result["content"] == "Use pypdf.\n"  # without the front matter
    assert result["files"] == ["logo.png", "reference/forms.md"]
    assert result["next_offset"] is None


def test_read_a_supporting_file(installed):
    result = installed.read("acme-skills/pdf", "reference/forms.md")
    assert result["content"] == "Form fields."
    assert result["file"] == "reference/forms.md"


def test_long_text_is_paged(library, monkeypatch):
    monkeypatch.setattr(library_module, "PAGE_CHARS", 10)
    library.add_upload(skill_md("long", body="abcdefghijKLMNO").encode())
    first = library.read("uploads/long")
    assert (first["content"], first["next_offset"]) == ("abcdefghij", 10)
    second = library.read("uploads/long", offset=10)
    assert (second["content"], second["next_offset"]) == ("KLMNO\n", None)


@pytest.mark.parametrize("path", [
    "../notes/SKILL.md", "../../../../skills.json", "/etc/passwd", "reference/../../notes/SKILL.md",
    "missing.md", "reference", "logo.png", "a\x00b",
])
def test_read_refuses_anything_that_is_not_a_text_file_of_the_skill(installed, path):
    with pytest.raises(SkillError):
        installed.read("acme-skills/pdf", path)


def test_a_symlink_in_a_repo_does_not_reach_outside(library, remotes, files, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    repo = remotes.repo(SKILLS, files)
    (repo.path / "skills/pdf/link.md").symlink_to(secret)
    (repo.path / "skills/linked").symlink_to(tmp_path)
    repo.commit({})
    library.add_git("acme/skills")
    assert not [p for p in library.root.rglob("*") if p.is_symlink()]
    try:
        content = library.read("acme-skills/pdf", "link.md")["content"]
    except SkillError:
        content = ""
    assert "TOP SECRET" not in content


def test_a_symlink_on_disk_is_not_followed_out_of_the_skill(installed, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    (installed.skills()["acme-skills/pdf"].path / "planted.md").symlink_to(secret)
    with pytest.raises(SkillError):
        installed.read("acme-skills/pdf", "planted.md")
    assert "planted.md" not in installed.read("acme-skills/pdf")["files"]


# -- the saved list ----------------------------------------------------------

def test_a_damaged_list_is_never_overwritten(installed, remotes, files):
    """Reading degrades to an empty library; changing it is refused, because
    writing would drop every source the damaged file still names."""
    manifest = installed.root / "skills.json"
    manifest.write_text("{ not json")
    assert installed.sources() == []
    assert installed.skills() == {}
    remotes.repo("github.com/acme/more", files)
    with pytest.raises(SkillError, match="skills.json"):
        installed.add_git("acme/more")
    assert manifest.read_text() == "{ not json"
    assert installed_dirs(installed)


def test_a_failed_save_leaves_the_library_as_it_was(installed, remotes, files, monkeypatch):
    before = installed.sources()
    remotes.repo("github.com/acme/more", files)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(library_module, "write_json_atomic", fail)
    with pytest.raises(SkillError, match="disk full"):
        installed.add_git("acme/more")
    assert installed.sources() == before
    assert "pypdf" in installed.read("acme-skills/pdf")["content"]


def test_leftovers_of_an_interrupted_install_are_cleaned_up(installed):
    stray = installed.root / "installed" / "half-done"
    stray.mkdir()
    installed.add_upload(skill_md("a").encode())
    assert not stray.exists()


def test_the_saved_list_is_plain_json(installed):
    data = json.loads((installed.root / "skills.json").read_text())
    assert data["sources"]["acme-skills"]["url"] == "https://github.com/acme/skills"


def test_skill_paths_are_absolute(tmp_path, monkeypatch):
    """`cc-*` reads them from another working folder."""
    monkeypatch.chdir(tmp_path)
    skill = SkillLibrary(Path("skills")).add_upload(skill_md("a").encode())
    assert skill.path.is_absolute()


def test_get_library_follows_the_configured_folder(library, tmp_path):
    assert get_library().root == tmp_path / "skills"


def test_run_git_passes_env_and_timeout(tmp_path):
    from src.utils.git_support import GitError, run_git
    out = run_git(["config", "--get", "derpr.x"], cwd=str(tmp_path), env={
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "derpr.x", "GIT_CONFIG_VALUE_0": "yes",
    }, timeout=30)
    assert out.strip() == "yes"
    with pytest.raises(GitError) as e:
        run_git(["-c", "a.b=secret-looking", "rev-parse", "HEAD"], cwd=str(tmp_path))
    assert "secret-looking" not in e.value.stderr and e.value.stderr


def test_git_missing_is_reported(library, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", no_git)
    with pytest.raises(SkillError, match="git"):
        library.add_git("acme/skills")
