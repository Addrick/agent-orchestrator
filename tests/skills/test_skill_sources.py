# tests/skills/test_skill_sources.py
"""What an operator may type into "Add skill", and what a SKILL.md must hold."""

import pytest

from src.skills.errors import SkillError
from src.skills.skill_md import parse_skill_md
from src.skills.source import parse_git_source
from tests.skills.fake_remotes import skill_md


# -- addresses ---------------------------------------------------------------

@pytest.mark.parametrize("text,url,ref,subdir", [
    ("https://github.com/acme/skills", "https://github.com/acme/skills", None, None),
    ("  https://github.com/acme/skills.git/ ", "https://github.com/acme/skills", None, None),
    ("https://GitHub.com/acme/skills", "https://github.com/acme/skills", None, None),
    ("https://www.github.com/acme/skills", "https://github.com/acme/skills", None, None),
    # copied from the browser with a tab or an anchor
    ("https://github.com/acme/skills?tab=readme-ov-file#x", "https://github.com/acme/skills", None, None),
    ("acme/skills", "https://github.com/acme/skills", None, None),
    ("https://github.com/acme/skills/tree/v2", "https://github.com/acme/skills", "v2", None),
    ("https://github.com/acme/skills/tree/main/a/pdf", "https://github.com/acme/skills", "main", "a/pdf"),
    ("https://github.com/acme/skills/blob/main/a/pdf/SKILL.md", "https://github.com/acme/skills", "main", "a/pdf"),
    ("https://github.com/acme/skills/blob/main/SKILL.md", "https://github.com/acme/skills", "main", None),
    ("https://gitlab.com/g/sub/repo/-/tree/main/pdf", "https://gitlab.com/g/sub/repo", "main", "pdf"),
    ("https://git.example.test:8443/x/y", "https://git.example.test:8443/x/y", None, None),
])
def test_accepted_addresses(text, url, ref, subdir):
    source = parse_git_source(text)
    assert (source.url, source.ref, source.subdir) == (url, ref, subdir)


@pytest.mark.parametrize("text", [
    "", "   ", "skills", "http://github.com/acme/skills",
    "git@github.com:acme/skills.git", "ssh://git@github.com/acme/skills",
    "file:///etc", "/srv/repo", "../repo", "ext::sh -c id", "--upload-pack=id",
    "https://", "https://github.com", "https://github.com/acme",
    "https://github.com/acme/skills/issues/4",
    "https://github.com/acme/skills/tree/--upload-pack=x/y",
    "https://github.com/acme/skills/tree/main/../../x",
    "https://github.com/acme/ski lls", "https://github.com/acme/skills\nx",
    "https://[bad/x/y", "https://host:port/x/y",
])
def test_refused_addresses(text):
    with pytest.raises(SkillError):
        parse_git_source(text)


def test_an_address_with_a_password_is_refused_without_echoing_it():
    """The library list is readable without a token, so it must never hold one."""
    with pytest.raises(SkillError) as e:
        parse_git_source("https://user:hunter2@git.example.test/x/y")
    assert "hunter2" not in str(e.value)


@pytest.mark.parametrize("text,source_id", [
    ("https://github.com/Acme/My.Skills", "acme-my.skills"),
    ("https://github.com/acme/skills/tree/main/docs/PDF%20tools", "acme-skills-pdf-tools"),
    ("https://gitlab.com/g/sub/repo", "g-sub-repo"),
])
def test_source_id_is_readable_and_a_single_word(text, source_id):
    assert parse_git_source(text).suggested_id == source_id


# -- SKILL.md ----------------------------------------------------------------

def test_parse_skill_md():
    meta = parse_skill_md("---\nname: pdf\ndescription: >\n  Work with\n  PDFs.\nallowed-tools: Bash\n---\n\n# PDF\n")
    assert (meta.name, meta.description, meta.body) == ("pdf", "Work with PDFs.", "# PDF\n")


def test_parse_accepts_windows_line_endings_and_a_bom():
    meta = parse_skill_md("\ufeff" + skill_md("pdf", body="one\ntwo").replace("\n", "\r\n"))
    assert meta.name == "pdf"
    assert meta.body.splitlines() == ["one", "two"]


def test_description_with_a_colon_is_not_an_error():
    """Invalid YAML, but common in published skills."""
    meta = parse_skill_md(skill_md("pdf", "Use when: the user has a PDF: any kind"))
    assert meta.description == "Use when: the user has a PDF: any kind"


def test_name_defaults_to_the_folder():
    assert parse_skill_md(skill_md(None), folder="pdf").name == "pdf"


@pytest.mark.parametrize("text,reason", [
    ("# just markdown", "front matter"),
    ("---\nname: pdf\ndescription: x\n", "front matter"),
    (skill_md("pdf", None), "description"),
    (skill_md("pdf", '""'), "description"),
    (skill_md(None), "name"),
    (skill_md("two words"), "name"),
    (skill_md("../up"), "name"),
    (skill_md("x" * 65), "name"),
    ("---\n- a\n- b\n---\n", "front matter"),
])
def test_unusable_skill_md_says_why(text, reason):
    with pytest.raises(SkillError, match=reason):
        parse_skill_md(text)
