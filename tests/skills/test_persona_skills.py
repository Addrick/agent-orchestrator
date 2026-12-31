# tests/skills/test_persona_skills.py
"""The persona's `skills` field: saved, loaded, read and set."""

import json

import pytest

from src.persona import Persona
from src.persona_fields import apply_patch_fields, cli_set_handlers, cli_what_handlers, field_constraints
from src.personas.store import load_personas_from_file, load_system_personas_from_file, to_dict
from config import global_config
from tests.skills.fake_remotes import skill_md

PDF, TONE = "uploads/pdf", "uploads/tone"


@pytest.fixture
def installed(library):
    library.add_upload(skill_md("pdf", "Work with PDF files.").encode())
    library.add_upload(skill_md("tone", "House style.").encode())
    return library


@pytest.fixture
def persona():
    return Persona(persona_name="p", model_name="local", prompt="x")


def set_skills(persona, *args):
    return cli_set_handlers()["skills"](["skills", *args], persona)


# -- storage -----------------------------------------------------------------

def test_default_is_no_skills(persona):
    assert persona.get_skills() == []
    assert "skills" not in to_dict({"p": persona})[0]


def test_saved_and_loaded(tmp_path, persona):
    persona.set_skills([PDF, TONE])
    path = tmp_path / "personas.json"
    path.write_text(json.dumps({"personas": to_dict({"p": persona})}))
    assert load_personas_from_file(str(path))["p"].get_skills() == [PDF, TONE]


def test_a_save_file_without_the_key_loads(tmp_path):
    path = tmp_path / "personas.json"
    path.write_text(json.dumps({"personas": [{"name": "p", "prompt": "x", "model_name": "local"}]}))
    assert load_personas_from_file(str(path))["p"].get_skills() == []


def test_system_personas_can_carry_skills(tmp_path, monkeypatch):
    path = tmp_path / "system.json"
    path.write_text(json.dumps([{"name": "s", "prompt": "x", "model_name": "local", "skills": [PDF]}]))
    monkeypatch.setattr(global_config, "SYSTEM_PERSONA_FILE", path)
    assert load_system_personas_from_file()["s"].get_skills() == [PDF]


@pytest.mark.parametrize("raw,expected", [
    ([PDF, f" {PDF} ", TONE, ""], [PDF, TONE]),
    ("uploads/pdf", []), ({"a": 1}, []), ([1, None, PDF], [PDF]), (None, []),
])
def test_a_hand_edited_value_never_stops_the_load(raw, expected):
    assert Persona(persona_name="p", model_name="local", prompt="x", skills=raw).get_skills() == expected


def test_the_list_cannot_be_changed_from_outside(persona):
    persona.set_skills([PDF])
    persona.get_skills().append("x")
    assert persona.get_skills() == [PDF]


# -- set skills / what skills ------------------------------------------------

def test_set_replaces_the_list(installed, persona):
    message, mutated = set_skills(persona, PDF, TONE)
    assert mutated and PDF in message
    set_skills(persona, TONE)
    assert persona.get_skills() == [TONE]


def test_set_accepts_commas(installed, persona):
    set_skills(persona, f"{PDF},{TONE}")
    assert persona.get_skills() == [PDF, TONE]


@pytest.mark.parametrize("word", ["none", "clear", "[]"])
def test_set_none_clears(installed, persona, word):
    persona.set_skills([PDF])
    assert set_skills(persona, word)[1]
    assert persona.get_skills() == []


def test_set_without_a_value_explains(installed, persona):
    message, mutated = set_skills(persona)
    assert not mutated and "set skills" in message


def test_set_an_unknown_id_changes_nothing(installed, persona):
    persona.set_skills([PDF])
    message, mutated = set_skills(persona, TONE, "uploads/typo")
    assert not mutated
    assert "uploads/typo" in message and "what skills" in message
    assert persona.get_skills() == [PDF]


def test_an_unavailable_id_the_persona_has_can_be_kept(installed, persona):
    persona.set_skills(["gone/x", PDF])
    assert set_skills(persona, "gone/x", TONE)[1]
    assert persona.get_skills() == ["gone/x", TONE]


def test_what_lists_the_library_and_what_is_on(installed, persona):
    persona.set_skills([PDF, "gone/x"])
    text, mutated = cli_what_handlers()["skills"](["skills"], persona)
    assert not mutated
    assert f"- {PDF} [ON]: Work with PDF files." in text
    assert f"- {TONE} [off]: House style." in text
    assert "- gone/x [UNAVAILABLE]" in text


def test_what_with_an_empty_library_says_how_to_add(library, persona):
    text, _ = cli_what_handlers()["skills"](["skills"], persona)
    assert "Add skill" in text


# -- PATCH -------------------------------------------------------------------

def test_patch_sets_the_list(installed, persona):
    rejected = []
    apply_patch_fields(persona, {"skills": [PDF]}, rejected)
    assert rejected == [] and persona.get_skills() == [PDF]
    apply_patch_fields(persona, {"skills": []}, rejected)
    assert rejected == [] and persona.get_skills() == []


@pytest.mark.parametrize("value", ["uploads/pdf", None, [1], ["uploads/typo"], {"a": 1}])
def test_patch_rejects_and_keeps_the_old_list(installed, persona, value):
    persona.set_skills([TONE])
    rejected = []
    apply_patch_fields(persona, {"skills": value}, rejected)
    assert rejected == ["skills"]
    assert persona.get_skills() == [TONE]
    assert "skills" in field_constraints()


def test_patch_keeps_an_unavailable_id_the_persona_has(installed, persona):
    persona.set_skills(["gone/x"])
    rejected = []
    apply_patch_fields(persona, {"skills": ["gone/x", PDF]}, rejected)
    assert rejected == [] and persona.get_skills() == ["gone/x", PDF]
