"""Environment the MCP server package (``app``) needs before it is imported.

``app.config`` reads its settings once, at import time, so a test that imports
``app`` must have these in place first. Import this module at the top of any
such test, above the ``app`` imports.
"""
import os

os.environ.setdefault("TG_API_ID", "1")
os.environ.setdefault("TG_API_HASH", "test-hash")
os.environ.setdefault("PUBLIC_BASE_URL", "http://localhost:8000")
os.environ.setdefault("APP_SECRET_KEY", "test-secret-key-that-is-long-enough-for-validation")
