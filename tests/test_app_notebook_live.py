"""The notebook MCP tools, driven through a real FastMCP server with a fake Telegram client."""
import asyncio
import json

import app_env  # noqa: F401  (must precede the ``app`` imports)
import pytest
from live_fakes import FakeLiveClient, FakeMessage, channel, days_ago, user
from mcp.server.fastmcp import FastMCP

from app import notebook, tools
from app.db import Database
from app.tg import ClientEntry
from telegram_notebook.db import Repository

HOMES = channel(5, "Oman Homes", username="omanhomes")
NEWS = channel(6, "News", username="news")
FRIENDS = channel(8, "Friends", megagroup=True)
ME = user(77, "Me", is_self=True)


class FakePool:
    """Hands every tool the same fake Telegram client instead of opening a session."""

    def __init__(self, db, client):
        self.db = db
        self.client = client
        self._entries = {}

    async def get(self, user_id):
        return self._entries.setdefault(user_id, ClientEntry(user_id=user_id, client=self.client))

    async def drop(self, user_id, logout=False):
        self._entries.pop(user_id, None)


class Rig:
    def __init__(self, tmp_path, monkeypatch, chats):
        self.client = FakeLiveClient(chats, me=ME)
        self.db = Database(str(tmp_path / "app.db"))
        uid = self.db.upsert_user(tg_user_id=77, phone="+10000000000", first_name="Me", last_name="",
                                  username=None, session_string="session")
        self.repo = Repository(tmp_path / "store.db")
        self.repo.init()
        pool = FakePool(self.db, self.client)
        self.nb = notebook.Notebook(self.db, pool, repository=self.repo)
        self.mcp = FastMCP("t")
        monkeypatch.setattr(tools, "_token_user_id", lambda: uid)
        tools.register(self.mcp, pool)
        notebook.register_tools(self.mcp, self.nb, pool)

    def call(self, name, **args):
        _content, structured = asyncio.run(self.mcp.call_tool(name, args))
        return json.loads(structured["result"])

    def index_note(self, text):
        """Put one item into the indexed archive (no embeddings: the default provider is offline)."""
        asyncio.run(self.nb.add_text(77, source_label="Note", text=text, key=abs(hash(text)) % 10**9, url=None, date=None))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return Rig(tmp_path, monkeypatch, {
        5: (HOMES, [FakeMessage(1, "قیمت خانه در مسقط بالا رفت", date=days_ago(2)), FakeMessage(2, "هوا خوب است")]),
        6: (NEWS, [FakeMessage(9, "خانه در صلاله", date=days_ago(1))]),
        8: (FRIENDS, [
            FakeMessage(1, "سلام", sender=ME), FakeMessage(2, "خانه خریدی؟", sender=ME),
            FakeMessage(3, "هنوز نه", sender=ME), FakeMessage(4, "", voice=object()),
        ]),
        0: (ME, []),
    })


def _no_ai(rig, monkeypatch):
    """Fail the test if anything on the server reaches for an embedding or a language model."""
    def boom(*args, **kwargs):
        raise AssertionError("live mode must not call an AI service")
    monkeypatch.setattr(rig.nb, "embeddings", boom)
    monkeypatch.setattr(notebook, "generate_text", boom)
    monkeypatch.setattr("telegram_notebook.search.generate_text", boom)


# ---- sources --------------------------------------------------------------------

def test_add_list_delete_live_source(rig):
    added = rig.call("notebook_add_source", chat="@omanhomes")
    assert added["ok"] and added["source"]["mode"] == "live" and added["source"]["title"] == "Oman Homes"
    listed = rig.call("notebook_sources")
    assert [(s["title"], s["mode"]) for s in listed["sources"]] == [("Oman Homes", "live")]
    assert rig.repo.list_channels(owner_id=77) == []  # nothing was imported
    before = len(rig.client.calls)
    deleted = rig.call("notebook_delete_source", source="@omanhomes")
    assert deleted["ok"] and deleted["deleted"] is True and deleted["mode"] == "live"
    assert len(rig.client.calls) == before  # forgetting a pointer asks Telegram for nothing
    assert rig.call("notebook_sources")["sources"] == []


def test_add_source_index_mode_queues_the_existing_import(rig):
    out = rig.call("notebook_add_source", chat="@omanhomes", mode="index", limit=50)
    assert out["ok"] and out["mode"] == "index" and out["status"] == "queued"
    (job,) = rig.repo.list_jobs(owner_id=77, limit=5)
    assert (job["channel_url"], job["limit_count"]) == ("https://t.me/omanhomes", 50)
    assert rig.nb.live.list_sources(owner_id=77) == []


def test_add_source_rejects_unknown_mode(rig):
    out = rig.call("notebook_add_source", chat="@omanhomes", mode="magic")
    assert out["ok"] is False and "mode" in out["error"]


def test_sources_list_indexed_and_live_together(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.index_note("a note about townhouses")
    modes = sorted(s["mode"] for s in rig.call("notebook_sources")["sources"])
    assert modes == ["index", "live"]


def test_delete_still_removes_an_indexed_source(rig):
    rig.index_note("a note about townhouses")
    assert rig.call("notebook_delete_source", source="inbox")["deleted"] is True
    assert rig.repo.list_channels(owner_id=77) == []


# ---- search ---------------------------------------------------------------------

def test_search_live_only_makes_no_ai_call(rig, monkeypatch):
    _no_ai(rig, monkeypatch)
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_search", query="قیمت خانه در مسقط")
    assert out["ok"] and out["count"] == 1
    (hit,) = out["results"]
    assert (hit["origin"], hit["message_id"], hit["url"]) == ("telegram_live", 1, "https://t.me/omanhomes/1")
    assert hit["source"]["title"] == "Oman Homes"


def test_search_merges_live_and_indexed_with_origin(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.index_note("خانه در یادداشت من")
    out = rig.call("notebook_search", query="خانه")
    assert [r["origin"] for r in out["results"]] == ["telegram_live", "index"]


def test_search_adhoc_chat_not_in_notebook(rig):
    out = rig.call("notebook_search", query="خانه", source="@news")
    assert [(r["source"]["title"], r["message_id"]) for r in out["results"]] == [("News", 9)]
    assert rig.nb.live.list_sources(owner_id=77) == []  # searching a chat does not add it


def test_search_source_inbox_stays_on_the_index(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.index_note("خانه در یادداشت من")
    out = rig.call("notebook_search", query="خانه", source="inbox")
    assert [r["origin"] for r in out["results"]] == ["index"]
    assert rig.client.calls_of("search") == []


def test_search_all_chats_scope(rig):
    out = rig.call("notebook_search", query="خانه", scope="all_chats")
    assert {r["source"]["title"] for r in out["results"]} == {"Oman Homes", "News", "Friends"}
    assert {call[1] for call in rig.client.calls_of("search")} == {None}


def test_search_with_callers_keywords(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_search", query="آب و هوا", keywords=["هوا خوب"])
    assert [r["message_id"] for r in out["results"]] == [2]


def test_search_empty_notebook_says_what_to_do(rig):
    out = rig.call("notebook_search", query="خانه")
    assert out["ok"] and out["results"] == [] and "notebook_add_source" in out["note"]
    assert rig.client.calls_of("search") == []


def test_search_passes_warnings_through(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.client.dead_chats = {5}
    out = rig.call("notebook_search", query="خانه")
    assert out["ok"] and out["results"] == [] and any("Oman Homes" in w for w in out["warnings"])


def test_search_clips_long_texts(rig):
    rig.client.chats[5][1].append(FakeMessage(3, "خانه " + "x" * 5000))
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_search", query="خانه", text_limit=200)
    long_hit = next(r for r in out["results"] if r["message_id"] == 3)
    assert len(long_hit["text"]) <= 201 and long_hit["text"].endswith("…")


# ---- ask ---------------------------------------------------------------------------

def test_ask_caller_returns_passages_and_no_llm(rig, monkeypatch):
    _no_ai(rig, monkeypatch)
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_ask", question="قیمت خانه در مسقط چطور است؟")
    assert out["ok"] and out["answer"] is None and out["answer_with"] == "caller"
    (passage,) = out["passages"]
    assert (passage["n"], passage["source"], passage["url"]) == (1, "Oman Homes", "https://t.me/omanhomes/1")
    assert (passage["chat_id"], passage["message_id"]) == (-1000000000005, 1)
    assert "[n]" in out["instructions"]


def test_ask_attaches_conversation_context_for_groups(rig):
    out = rig.call("notebook_ask", question="خانه خریدی", source="-1000000000008")
    (passage,) = out["passages"]
    assert passage["url"] == "https://t.me/c/8/2"
    assert [c["text"] for c in passage["context"]] == ["سلام", "هنوز نه"]


def test_ask_numbers_live_then_indexed_passages(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.index_note("خانه در یادداشت من")
    out = rig.call("notebook_ask", question="خانه")
    assert [(p["n"], p["origin"]) for p in out["passages"]] == [(1, "telegram_live"), (2, "index")]


def test_ask_with_nothing_found(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_ask", question="زرافه")
    assert out["ok"] and out["answer"] is None and out["passages"] == [] and out["note"]


def test_ask_server_writes_the_answer_with_the_server_llm(rig, monkeypatch):
    rig.call("notebook_add_source", chat="@omanhomes")
    seen = {}

    def fake_generate(**kwargs):
        seen.update(kwargs)
        return "قیمت بالا رفته است [1]."
    monkeypatch.setattr("telegram_notebook.search.generate_text", fake_generate)
    out = rig.call("notebook_ask", question="قیمت خانه در مسقط", answer_with="server")
    assert out["answer"] == "قیمت بالا رفته است [1]." and out["cited"] == [1]
    assert "قیمت خانه در مسقط بالا رفت" in seen["prompt"]


def test_ask_server_is_refused_when_the_provider_has_no_key(rig, monkeypatch):
    monkeypatch.setattr(rig.nb.settings, "llm_provider", "nabugate")
    monkeypatch.setattr(rig.nb.settings, "nabugate_api_key", None)
    out = rig.call("notebook_ask", question="خانه", answer_with="server")
    assert out["ok"] is False and "answer_with" in out["error"]


def test_ask_rejects_unknown_answer_mode(rig):
    assert rig.call("notebook_ask", question="خانه", answer_with="oracle")["ok"] is False


# ---- summarize -------------------------------------------------------------------------

def test_summarize_caller_returns_live_material(rig, monkeypatch):
    _no_ai(rig, monkeypatch)
    rig.call("notebook_add_source", chat="@omanhomes")
    out = rig.call("notebook_summarize")
    assert out["ok"] and out["summary"] is None and out["answer_with"] == "caller"
    assert [i["text"] for i in out["items"]] == ["هوا خوب است", "قیمت خانه در مسقط بالا رفت"]
    assert out["items"][0]["n"] == 1 and out["instructions"]


def test_summarize_one_live_chat_outside_the_notebook(rig):
    out = rig.call("notebook_summarize", source="@news")
    assert [i["source"] for i in out["items"]] == ["News"]


def test_summarize_server_uses_the_llm(rig, monkeypatch):
    rig.call("notebook_add_source", chat="@omanhomes")
    monkeypatch.setattr("telegram_notebook.search.generate_text", lambda **kw: "خلاصه")
    out = rig.call("notebook_summarize", answer_with="server")
    assert out["summary"] == "خلاصه" and out["items_count"] == 2


# ---- notes -----------------------------------------------------------------------------

def test_save_note_goes_to_saved_messages_and_adds_me_source(rig, monkeypatch):
    _no_ai(rig, monkeypatch)
    out = rig.call("notebook_save_note", text="یک ایده خوب", title="ایده", url="https://example.com", tags=["idea", "املاک عمان"])
    assert out["ok"] and out["saved"] is True and out["store"] == "telegram"
    peer, body, kwargs = rig.client.sent[0]
    assert peer == "me"
    assert body == "ایده\nیک ایده خوب\nhttps://example.com\n#notebook #idea #املاک_عمان"
    assert kwargs["parse_mode"] is None and kwargs["link_preview"] is False
    assert [s.ref for s in rig.nb.live.list_sources(owner_id=77)] == ["me"]
    assert rig.repo.list_channels(owner_id=77) == []  # nothing went into the indexed archive


def test_saved_note_is_found_by_search(rig):
    rig.call("notebook_save_note", text="یک ایده خوب", tags=["idea"])
    rig.client.chats[0][1].append(FakeMessage(50, rig.client.sent[0][1], chat=ME))
    out = rig.call("notebook_search", query="ایده", tag="idea")
    assert [(r["source"]["title"], r["message_id"], r["url"]) for r in out["results"]] == [("Saved Messages", 50, None)]


def test_save_note_store_index_keeps_database_path(rig):
    out = rig.call("notebook_save_note", text="a note about townhouses", store="index")
    assert out["ok"] and out["saved"] is True and out["store"] == "index"
    assert rig.client.sent == []
    assert len(rig.repo.list_channels(owner_id=77)) == 1


# ---- transcription ---------------------------------------------------------------------

def test_transcribe_reports_text_and_quota(rig):
    rig.client.transcribe = {"text": "سلام دنیا", "pending": False, "trial_remains_num": 1}
    out = rig.call("notebook_transcribe", chat="-1000000000008", message_id=4)
    assert out["ok"] and (out["status"], out["text"], out["trial_remains_num"], out["cached"]) == ("done", "سلام دنیا", 1, False)
    again = rig.call("notebook_transcribe", chat="-1000000000008", message_id=4)
    assert again["cached"] is True and len(rig.client.calls_of("request")) == 1


def test_transcribe_quota_used_up_is_explained(rig):
    from telethon import errors
    rig.client.transcribe = {"raise": errors.PremiumAccountRequiredError(request=None)}
    out = rig.call("notebook_transcribe", chat="-1000000000008", message_id=4)
    assert out["ok"] and out["status"] == "premium_required" and "quota" in out["note"].lower()


def test_transcribe_refuses_a_text_message(rig):
    out = rig.call("notebook_transcribe", chat="-1000000000008", message_id=2)
    assert out["ok"] is False and "voice" in out["error"].lower()


# ---- stats and the worker switch -----------------------------------------------------------

def test_stats_counts_live_sources(rig):
    rig.call("notebook_add_source", chat="@omanhomes")
    assert rig.call("notebook_stats")["stats"]["live_sources"] == 1


def test_job_worker_can_be_switched_off(rig, monkeypatch):
    monkeypatch.setenv("NOTEBOOK_JOB_WORKER", "0")
    rig.nb.start()
    assert not rig.nb.worker.is_alive()
    monkeypatch.delenv("NOTEBOOK_JOB_WORKER")
    rig.nb._started = False
    rig.nb.start()
    try:
        assert rig.nb.worker.is_alive()
    finally:
        rig.nb.stop()


# ---- found in review ------------------------------------------------------------------------

def test_save_note_is_not_advertised_as_idempotent(rig):
    # It sends a message; a client that retries an "idempotent" tool would post the note twice.
    tool_list = asyncio.run(rig.mcp.list_tools())
    note = next(t for t in tool_list if t.name == "notebook_save_note")
    assert note.annotations.idempotentHint is False


def test_note_saved_after_an_empty_search_is_found_straight_away(rig):
    rig.call("notebook_add_source", chat="me")
    assert rig.call("notebook_search", query="ایده")["results"] == []  # now cached as empty
    rig.call("notebook_save_note", text="یک ایده خوب")
    rig.client.chats[0][1].append(FakeMessage(50, rig.client.sent[0][1], chat=ME))
    assert [r["message_id"] for r in rig.call("notebook_search", query="ایده")["results"]] == [50]


def test_dead_session_tells_the_caller_to_reconnect(rig):
    from telethon import errors
    rig.call("notebook_add_source", chat="@omanhomes")
    rig.client.raise_on_search = errors.AuthKeyUnregisteredError(request=None)
    out = rig.call("notebook_search", query="خانه")
    assert out["ok"] is False and "Reconnect" in out["error"]
