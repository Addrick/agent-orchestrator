"""DP-550: the portal can only start its one pre-created Taskboard container."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from config import global_config
from src.interfaces.kobold_engine_adapter import KoboldEngineAdapter
from src.proxmox import taskboard
from src.proxmox.ssh import SSHResult


@pytest.fixture
def portal(monkeypatch):
    monkeypatch.setattr(global_config, "DERPR_CONTROL_TOKEN", "test-operator")
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", True)
    runner = SimpleNamespace(run=AsyncMock(return_value=SSHResult(0, "derpr_taskboard", "")))
    monkeypatch.setattr(taskboard, "derpr_host_runner", lambda: runner)
    adapter = KoboldEngineAdapter(chat_system=SimpleNamespace())
    adapter._audit_control_change = AsyncMock()
    with TestClient(adapter.app) as client:
        yield client, runner.run, adapter._audit_control_change


PATH = "/api/v1/taskboard/start"
AUTH = {"Authorization": "Bearer test-operator"}


def test_only_operator_can_start(portal):
    client, run, audit = portal
    assert client.post(PATH).status_code == 401
    assert client.post(PATH, headers={"Authorization": "Bearer wrong"}).status_code == 401
    run.assert_not_called()
    response = client.post(PATH, headers=AUTH, json={"container": "chatbot"})
    assert response.json() == {"status": "starting"}
    run.assert_awaited_once_with(["pct", "exec", "100", "--", "docker", "start", "derpr_taskboard"])
    audit.assert_awaited_once()


def test_start_failure_does_not_leak_host_output(portal):
    client, run, audit = portal
    run.return_value = SSHResult(1, "", "private host details")
    response = client.post(PATH, headers=AUTH)
    assert response.status_code == 503
    assert "private host details" not in response.text
    audit.assert_not_called()


def test_transport_disabled(portal, monkeypatch):
    client, run, _ = portal
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", False)
    assert client.post(PATH, headers=AUTH).status_code == 503
    run.assert_not_called()
