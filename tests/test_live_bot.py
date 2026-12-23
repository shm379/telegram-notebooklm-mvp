"""The Telegram bot's side of the live notebook: /live, and live results in /search and /ask."""
import asyncio
from types import SimpleNamespace

import pytest
from live_fakes import FakeLiveClient, FakeMessage, channel, group, user

from telegram_notebook.bot import NotebookBot
from telegram_notebook.db import Repository
from telegram_notebook.live import LiveNotebook
from telegram_notebook.live_telegram import LiveHit
from telegram_notebook.models import SearchResult

HOMES = channel(5, "Oman Homes", username="omanhomes")
FRIENDS = channel(8, "Friends", megagroup=True)
ADA = user(3, "Ada")


class _Probe(NotebookBot):
    def __init__(self):
        pass


class FakeApi:
    def __init__(self):
        self.messages = []

    def send_message(self, chat_id=None, text=None, **kwargs):
        self.messages.append(text)

    @property
    def last(self):
        return self.messages[-1]


class FakeSearch:
    def __init__(self, results=None, answer="Answer [1]."):
        self.results = results or []
        self.answer = answer
        self.asked_with = None

    def search(self, **kwargs):
        return list(self.results)

    def generate_answer(self, *, query, results, **kwargs):
        self.asked_with = results
        return self.answer


@pytest.fixture
def bot(tmp_path):
    repo = Repository(tmp_path / "store.db")
    repo.init()
    repo.upsert_bot_user(bot_user_id=1, chat_id=10, username="u", first_name="U")
    repo.save_bot_user_session(bot_user_id=1, phone="+1", api_id=None, api_hash=None, session_string="sess", connected_at="x")
    client = FakeLiveClient({
        5: (HOMES, [FakeMessage(1, "قیمت خانه در مسقط بالا رفت")]),
        8: (FRIENDS, [FakeMessage(1, "سلام", sender=ADA), FakeMessage(2, "خانه خریدی؟", sender=ADA),
                      FakeMessage(3, "هنوز نه", sender=ADA)]),
    })
    probe = _Probe()
    probe.api = FakeApi()
    probe.client = client
    probe.clients_built = 0
    probe.search = FakeSearch()
    probe.services = SimpleNamespace(
        repository=repo, api=probe.api,
        settings=SimpleNamespace(gemini_api_key=None, vertex_project_id=None, vertex_region=None),
    )
    probe.loop = asyncio.new_event_loop()

    def build(user_row):
        probe.clients_built += 1
        return client

    probe._user_client = build
    probe._vertex_search_config = lambda user_row: None
    probe._search_service_for_user = lambda user_row: probe.search
    yield probe
    probe.loop.close()


def _disconnect(bot):
    bot.services.repository.disconnect_bot_user(bot_user_id=1)


# ---- /live ---------------------------------------------------------------------------

def test_live_add_list_remove(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    assert "Oman Homes" in bot.api.last and "Nothing was copied" in bot.api.last
    (row,) = bot.services.repository.list_live_sources(owner_id=1)
    assert (row["title"], row["access_hash"]) == ("Oman Homes", 111)

    bot._handle_command(10, 1, "/live list")
    assert "Oman Homes" in bot.api.last and "@omanhomes" in bot.api.last

    built = bot.clients_built
    bot._handle_command(10, 1, "/live remove @omanhomes")
    assert "Removed" in bot.api.last
    assert bot.services.repository.list_live_sources(owner_id=1) == []
    assert bot.clients_built == built  # removing a pointer needs no Telegram connection


def test_live_without_arguments_explains_itself(bot):
    bot._handle_command(10, 1, "/live")
    assert "/live add" in bot.api.last


def test_live_requires_connection(bot):
    _disconnect(bot)
    bot._handle_command(10, 1, "/live add @omanhomes")
    assert bot.api.last == "Please /connect first."
    assert bot.clients_built == 0


def test_live_add_reports_a_chat_that_cannot_be_found(bot):
    bot._handle_command(10, 1, "/live add @nosuchchat")
    assert "Could not find" in bot.api.last
    assert bot.services.repository.list_live_sources(owner_id=1) == []


def test_live_remove_unknown_source(bot):
    bot._handle_command(10, 1, "/live remove @omanhomes")
    assert "not a live source" in bot.api.last.lower()


def test_help_mentions_live(bot):
    bot._send_help(10)
    assert "/live add" in bot.api.last


# ---- /search and /ask -------------------------------------------------------------------

def test_search_includes_live_results(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot._handle_command(10, 1, "/search قیمت خانه")
    assert "قیمت خانه در مسقط بالا رفت" in bot.api.last
    assert "https://t.me/omanhomes/1" in bot.api.last


def test_search_puts_live_results_before_indexed_ones(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot.search.results = [SearchResult(score=1.0, channel_title="Indexed", channel_url="u", message_url="https://x/1",
                                       chunk_text="خانه در آرشیو")]
    bot._handle_command(10, 1, "/search خانه")
    assert bot.api.last.index("Oman Homes") < bot.api.last.index("Indexed")


def test_search_result_without_a_link_prints_no_placeholder(bot):
    family = group(9, "Family")  # a basic group: Telegram has no message links for it
    bot.client.chats[9] = (family, [FakeMessage(2, "خانه خریدی؟", sender=ADA, chat=family)])
    bot._handle_command(10, 1, "/live add -9")
    bot._handle_command(10, 1, "/search خانه")
    assert "خانه خریدی؟" in bot.api.last and "None" not in bot.api.last


def test_ask_passes_live_results_with_their_conversation_to_the_answer(bot):
    bot._handle_command(10, 1, "/live add -1000000000008")
    bot._handle_command(10, 1, "/ask خانه خریدی")
    first = bot.search.asked_with[0]
    assert first.channel_title == "Friends" and first.message_url == "https://t.me/c/8/2"
    assert "خانه خریدی؟" in first.chunk_text and "هنوز نه" in first.chunk_text  # the reply travels with the question
    assert any("Sources:" in (m or "") for m in bot.api.messages)


def test_search_without_live_sources_is_unchanged(bot):
    bot.search.results = [SearchResult(score=1.0, channel_title="Indexed", channel_url="u", message_url="https://x/1",
                                       chunk_text="خانه در آرشیو")]
    bot._handle_command(10, 1, "/search خانه")
    assert bot.api.last == "Indexed\nخانه در آرشیو\nhttps://x/1"
    assert bot.clients_built == 0  # no Telegram connection is opened for nothing


def test_search_with_no_results_anywhere(bot):
    bot._handle_command(10, 1, "/search زرافه")
    assert bot.api.last == "No results found."


def test_search_survives_a_failing_live_lookup(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot.search.results = [SearchResult(score=1.0, channel_title="Indexed", channel_url="u", message_url="https://x/1",
                                       chunk_text="خانه در آرشیو")]

    def broken(user_row):
        raise RuntimeError("no network")

    bot._user_client = broken
    bot._handle_command(10, 1, "/search خانه")
    assert "Indexed" in bot.api.last


def test_search_source_filter_naming_a_live_source_searches_only_it(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot._handle_command(10, 1, "/live add -1000000000008")
    bot.client.calls.clear()
    bot._handle_command(10, 1, "/search خانه --source @omanhomes")
    assert {call[1] for call in bot.client.calls_of("search")} == {5}


# ---- engine pieces the bot relies on -------------------------------------------------------

def test_match_source_by_the_names_a_person_would_use(tmp_path):
    repo = Repository(tmp_path / "s.db")
    repo.init()
    live = LiveNotebook(repo)
    live.add_source(owner_id=1, entity=HOMES)
    live.add_source(owner_id=1, entity=user(77, "Me", is_self=True))
    for name in ("@omanhomes", "omanhomes", "https://t.me/omanhomes", "t.me/omanhomes", "-1000000000005", "Oman Homes", " @OmanHomes "):
        assert live.match_source(owner_id=1, name=name).title == "Oman Homes", name
    for name in ("me", "saved", "Saved Messages"):
        assert live.match_source(owner_id=1, name=name).peer_type == "self", name
    assert live.match_source(owner_id=1, name="@other") is None
    assert live.match_source(owner_id=1, name="") is None
    assert live.match_source(owner_id=2, name="@omanhomes") is None


def test_live_hit_search_result_can_carry_its_context():
    hit = LiveHit(chat_id=-8, message_id=2, date=None, text="خانه خریدی؟", sender="Ada", source_title="Friends",
                  source_username=None, url=None, media_kind=None,
                  context=[{"id": 1, "date": None, "sender": "Ada", "text": "سلام"},
                           {"id": 3, "date": None, "sender": None, "text": "هنوز نه"}])
    assert hit.to_search_result().chunk_text == "خانه خریدی؟"
    assert hit.to_search_result(with_context=True).chunk_text == "خانه خریدی؟\n(nearby messages)\nAda: سلام\n?: هنوز نه"


# ---- found in review ------------------------------------------------------------------------

def _indexed(n):
    return [SearchResult(score=1.0, channel_title=f"Indexed{i}", channel_url="u", message_url=f"https://x/{i}",
                         chunk_text="خانه در آرشیو") for i in range(1, n + 1)]


def test_search_keeps_room_for_indexed_results(bot):
    bot.client.chats[5] = (HOMES, [FakeMessage(i, f"خانه شماره {i}") for i in range(1, 8)])
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot.search.results = _indexed(4)
    bot._handle_command(10, 1, "/search خانه")
    reply = bot.api.last
    assert reply.count("Oman Homes") == 3 and "Indexed1" in reply and "Indexed2" in reply and "Indexed3" not in reply


def test_ask_gives_the_answer_both_kinds_of_result(bot):
    bot.client.chats[5] = (HOMES, [FakeMessage(i, f"خانه شماره {i}") for i in range(1, 8)])
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot.search.results = _indexed(4)
    bot._handle_command(10, 1, "/ask خانه")
    titles = [r.channel_title for r in bot.search.asked_with]
    assert titles.count("Oman Homes") == 3 and titles[-2:] == ["Indexed1", "Indexed2"]


def test_search_escapes_html_in_chat_text(bot):
    bot.client.chats[5] = (HOMES, [FakeMessage(1, "خانه <b>ارزان</b> & خوب")])
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot._handle_command(10, 1, "/search خانه")
    assert "&lt;b&gt;ارزان&lt;/b&gt; &amp; خوب" in bot.api.last


def test_search_shows_live_warnings(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot.client.dead_chats = {5}
    bot._handle_command(10, 1, "/search خانه")
    assert "Could not open Oman Homes" in bot.api.last


def test_ask_reports_live_warnings(bot):
    bot._handle_command(10, 1, "/live add @omanhomes")
    bot._handle_command(10, 1, "/live add -1000000000008")
    bot.client.dead_chats = {5}
    bot._handle_command(10, 1, "/ask خانه خریدی")
    assert any("Could not open Oman Homes" in (m or "") for m in bot.api.messages)
