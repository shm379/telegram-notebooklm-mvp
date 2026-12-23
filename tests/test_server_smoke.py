"""The MCP server in ``app/`` + ``server.py`` can be imported and wired offline."""
import asyncio

import app_env  # noqa: F401  (must precede the ``app`` imports)
from mcp.server.fastmcp import FastMCP

from app import notebook, tools
from app.db import Database
from app.tg import ClientPool


def test_tools_register_on_a_fresh_server(tmp_path):
    db = Database(str(tmp_path / "app.db"))
    pool = ClientPool(db)
    mcp = FastMCP("t")

    tools.register(mcp, pool)
    notebook.register_tools(mcp, notebook.Notebook(db, pool), pool)

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"telegram_me", "notebook_search", "notebook_ask", "notebook_sources"} <= names


def test_server_module_builds_the_asgi_app():
    import server

    assert callable(server.build_app())
