"""The files someone deploys from must agree with what the code reads.

These catch the drift that made this repo's MCP server unshippable in the first
place: code that needs a dependency, a variable or a service nobody declared.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _compose():
    return yaml.safe_load((ROOT / "docker-compose.yaml").read_text(encoding="utf-8"))


def test_compose_runs_the_mcp_server():
    mcp = _compose()["services"]["mcp"]
    assert mcp["command"] == ["python", "server.py"]
    env = mcp["environment"]
    for name in ("TG_API_ID", "TG_API_HASH", "PUBLIC_BASE_URL", "APP_SECRET_KEY"):
        assert name in env, name
    assert "/healthz" in " ".join(mcp["healthcheck"]["test"])
    assert mcp["volumes"] == _compose()["services"]["bot"]["volumes"]  # one notebook for the bot and the server


def test_only_one_service_runs_the_import_worker():
    services = _compose()["services"]
    # The bot runs the import worker. A second one on the same database
    # requeues the first one's running job and the import is paid for twice.
    assert str(services["mcp"]["environment"]["NOTEBOOK_JOB_WORKER"]) == "0"
    assert "NOTEBOOK_JOB_WORKER" not in services["bot"]["environment"]


def test_every_service_gets_the_same_secrets_key():
    services = _compose()["services"]
    keys = {name: services[name]["environment"]["SECRETS_KEY"] for name in ("bot", "web", "mcp")}
    assert len(set(keys.values())) == 1, keys  # otherwise the bot cannot read sessions the server stored


def test_env_example_documents_what_the_code_reads():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ("TG_API_ID", "TG_API_HASH", "PUBLIC_BASE_URL", "APP_SECRET_KEY",
                 "NOTEBOOK_LIVE_MAX_CALLS", "NOTEBOOK_LIVE_CACHE_SECONDS", "NOTEBOOK_LIVE_FLOODWAIT_SECONDS",
                 "NOTEBOOK_JOB_WORKER"):
        assert f"\n{name}=" in text, name


def test_requirements_pin_the_mcp_major_version_the_code_is_written_for():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    (mcp_line,) = [line for line in lines if line.startswith("mcp")]
    assert "<2" in mcp_line
