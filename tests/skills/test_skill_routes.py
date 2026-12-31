# tests/skills/test_skill_routes.py
"""The portal's Skills routes. Uses the real operator-token check."""

import json

import pytest
from fastapi.testclient import TestClient

from config import global_config
from memory.memory_manager import MemoryManager
from src.interfaces.kobold_engine_adapter import KoboldEngineAdapter
from src.persona import Persona
from src.skills import library as library_module
from tests.helpers import make_chat_system
from tests.skills.fake_remotes import skill_md

TOKEN = "s3cr3t-operator-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SOURCES = "/api/v1/skills/sources"


@pytest.fixture
def client(library, tmp_path, monkeypatch):
    monkeypatch.setattr(global_config, "DERPR_CONTROL_TOKEN", TOKEN, raising=False)
    monkeypatch.setattr(global_config, "PERSONA_SAVE_FILE", tmp_path / "personas.json")
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()
    persona = Persona(persona_name="p", model_name="local", prompt="x")
    chat = make_chat_system(memory_manager=mm, personas={"p": persona})
    with TestClient(KoboldEngineAdapter(chat_system=chat).app) as c:
        c.chat, c.mm = chat, mm
        yield c
    mm.close()


@pytest.fixture
def repo(remotes, files):
    return remotes.repo("github.com/acme/skills", files)


def add(client, url="acme/skills"):
    return client.post(SOURCES, json={"url": url}, headers=AUTH)


def upload(client, text, name="SKILL.md"):
    return client.post("/api/v1/skills/upload", files={"file": (name, text)}, headers=AUTH)


@pytest.mark.parametrize("method,path,kwargs", [
    ("POST", SOURCES, {"json": {"url": "acme/skills"}}),
    ("POST", "/api/v1/skills/upload", {"files": {"file": ("SKILL.md", "x")}}),
    ("POST", f"{SOURCES}/acme-skills/update", {}),
    ("DELETE", f"{SOURCES}/acme-skills", {}),
    ("DELETE", "/api/v1/skills/uploads/tone", {}),
])
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_changing_the_library_needs_the_operator_token(client, library, repo, method, path, kwargs, headers):
    assert client.request(method, path, headers=headers, **kwargs).status_code == 401
    assert library.sources() == []


def test_list_is_empty_at_first(client):
    r = client.get("/api/v1/skills")
    assert (r.status_code, r.json()) == (200, {"sources": []})


def test_add_then_list(client, repo):
    r = add(client)
    assert r.status_code == 201
    assert r.json()["source"]["id"] == "acme-skills"
    [source] = client.get("/api/v1/skills").json()["sources"]
    assert source["kind"] == "git"
    assert source["url"] == "https://github.com/acme/skills"
    assert source["commit"] == repo.git("rev-parse", "HEAD")
    assert source["problems"] == []
    assert source["skills"][1] == {
        "id": "acme-skills/pdf", "name": "pdf", "description": "Work with PDF files.", "used_by": [],
    }


def test_the_list_does_not_show_server_paths(client, library, repo):
    add(client)
    assert str(library.root) not in client.get("/api/v1/skills").text


def test_list_shows_which_personas_use_a_skill(client, repo):
    add(client)
    client.chat.personas["p"].set_skills(["acme-skills/pdf"])
    [source] = client.get("/api/v1/skills").json()["sources"]
    assert {s["name"]: s["used_by"] for s in source["skills"]} == {"notes": [], "pdf": ["p"]}


@pytest.mark.parametrize("body", [{}, {"url": ""}, {"url": 5}, [], {"url": "http://x/y/z"}])
def test_add_with_a_bad_address_is_400_with_a_reason(client, body):
    r = client.post(SOURCES, json=body, headers=AUTH)
    assert r.status_code == 400
    assert r.json()["error"]


def test_add_with_a_body_that_is_not_json(client):
    assert client.post(SOURCES, content=b"nope", headers=AUTH).status_code == 400


def test_a_failed_clone_is_reported_in_words(client, remotes):
    r = add(client, "acme/missing")
    assert r.status_code == 400
    assert "acme/missing" in r.json()["error"]


def test_update_and_remove(client, repo):
    add(client)
    r = client.post(f"{SOURCES}/acme-skills/update", headers=AUTH)
    assert (r.status_code, r.json()["changed"]) == (200, False)
    commit = repo.commit({"skills/pdf/SKILL.md": skill_md("pdf", "Better.")})
    r = client.post(f"{SOURCES}/acme-skills/update", headers=AUTH)
    assert r.json()["changed"] is True
    assert r.json()["source"]["commit"] == commit
    assert client.delete(f"{SOURCES}/acme-skills", headers=AUTH).status_code == 200
    assert client.get("/api/v1/skills").json() == {"sources": []}


@pytest.mark.parametrize("method,path", [
    ("POST", f"{SOURCES}/nope/update"), ("DELETE", f"{SOURCES}/nope"), ("DELETE", "/api/v1/skills/uploads/nope"),
])
def test_unknown_source_is_404(client, method, path):
    assert client.request(method, path, headers=AUTH).status_code == 404


def test_upload_and_remove(client):
    r = upload(client, skill_md("tone"))
    assert r.status_code == 201
    assert r.json()["skill"]["id"] == "uploads/tone"
    [source] = client.get("/api/v1/skills").json()["sources"]
    assert source["kind"] == "upload"
    assert client.delete("/api/v1/skills/uploads/tone", headers=AUTH).status_code == 200
    assert client.get("/api/v1/skills").json() == {"sources": []}


def test_a_bad_upload_is_400(client, monkeypatch):
    assert upload(client, "no front matter").status_code == 400
    monkeypatch.setattr(library_module, "MAX_SKILL_MD_BYTES", 50)
    r = upload(client, skill_md("tone", body="x" * 5000))
    assert r.status_code == 400 and "too large" in r.json()["error"]


def test_half_a_character_in_a_description_does_not_break_the_list(client):
    assert upload(client, skill_md("tone", '"\\ud83d House style"')).status_code == 201
    assert client.get("/api/v1/skills").status_code == 200


def test_changes_are_audited(client, repo):
    add(client)
    client.post(f"{SOURCES}/acme-skills/update", headers=AUTH)
    client.delete(f"{SOURCES}/acme-skills", headers=AUTH)
    upload(client, skill_md("tone"))
    client.delete("/api/v1/skills/uploads/tone", headers=AUTH)
    rows = client.mm._get_connection().execute(
        "SELECT event_type, new_state FROM Audit_Log ORDER BY rowid").fetchall()
    assert [r["event_type"] for r in rows] == [
        "skill_source_add", "skill_source_update", "skill_source_remove", "skill_upload", "skill_upload_remove"]
    assert repo.git("rev-parse", "HEAD") in json.loads(rows[0]["new_state"])["commit"]


# -- persona surface ---------------------------------------------------------

def test_persona_shows_and_saves_its_skills(client, repo):
    add(client)
    body = client.get("/api/v1/persona/p").json()
    assert body["skills"] == [] and body["skill_delivery"] == "tool"
    r = client.patch("/api/v1/persona/p", json={"skills": ["acme-skills/pdf"]}, headers=AUTH)
    assert r.json()["rejected_fields"] == [] and r.json()["unknown_fields"] == []
    assert client.get("/api/v1/persona/p").json()["skills"] == ["acme-skills/pdf"]
    saved = json.loads(global_config.PERSONA_SAVE_FILE.read_text())
    assert saved["personas"][0]["skills"] == ["acme-skills/pdf"]


def test_patch_says_why_an_unknown_skill_is_refused(client):
    r = client.patch("/api/v1/persona/p", json={"skills": ["x/y"]}, headers=AUTH)
    assert r.json()["rejected_fields"] == ["skills"]
    assert "library" in r.json()["rejected_reasons"]["skills"]


def test_removing_a_source_leaves_the_personas_choice(client, repo):
    add(client)
    client.patch("/api/v1/persona/p", json={"skills": ["acme-skills/pdf"]}, headers=AUTH)
    client.delete(f"{SOURCES}/acme-skills", headers=AUTH)
    assert client.get("/api/v1/persona/p").json()["skills"] == ["acme-skills/pdf"]
    assert "<skills>" not in client.post(
        "/api/v1/session/p/assemble", json={"message": "hi"}).text


def test_load_skill_is_not_in_the_tools_catalog(client):
    names = {t["name"] for t in client.get("/api/v1/tools/catalog").json()["tools"]}
    assert "web_search" in names and "load_skill" not in names
