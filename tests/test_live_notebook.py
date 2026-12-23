import asyncio

import pytest
from live_fakes import NOW, FakeLiveClient, FakeMessage, channel, days_ago, user
from telethon import errors

from telegram_notebook.db import Repository
from telegram_notebook.live import LiveNotebook
from telegram_notebook.live_telegram import SourceInfo
from telegram_notebook.search import SearchService

OWNER = 1
HOMES = channel(5, "Oman Homes", username="omanhomes")
NEWS = channel(6, "News", username="news")
FRIENDS = channel(8, "Friends", megagroup=True)


def run(coro):
    return asyncio.run(coro)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _nb(tmp_path, **kw):
    repo = Repository(tmp_path / "store.db")
    repo.init()
    kw.setdefault("now", lambda: NOW)
    return LiveNotebook(repo, **kw), repo


def _search(nb, client, query="خانه", **kw):
    return run(nb.search(client, owner_id=OWNER, query=query, **kw))


# ---- sources ------------------------------------------------------------------

def test_add_source_stores_a_pointer_and_nothing_else(tmp_path):
    nb, repo = _nb(tmp_path)
    info = nb.add_source(owner_id=OWNER, entity=HOMES)
    assert (info.chat_id, info.title) == (-1000000000005, "Oman Homes")
    (stored,) = nb.list_sources(owner_id=OWNER)
    assert (stored.chat_id, stored.ref, stored.access_hash, stored.entity) == (-1000000000005, "@omanhomes", 111, None)
    assert nb.find_source(owner_id=OWNER, chat_id=-1000000000005).title == "Oman Homes"
    assert nb.find_source(owner_id=OWNER, chat_id=-1) is None
    assert repo.list_channels(owner_id=OWNER) == []  # no indexed source was created
    assert nb.remove_source(owner_id=OWNER, chat_id=-1000000000005) is True
    assert nb.list_sources(owner_id=OWNER) == []


# ---- search ---------------------------------------------------------------------

def test_search_ranks_and_dedupes_across_variants(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [
        FakeMessage(1, "قیمت خانه در مسقط بالا رفت"),
        FakeMessage(2, "خانه بزرگ"),
        FakeMessage(3, "هوا خوب است"),
    ])})
    res = _search(nb, client, "قیمت خانه در مسقط")
    assert [h.message_id for h in res.hits] == [1, 2]
    assert res.hits[0].score > res.hits[1].score
    assert len(res.hits[0].matched) > 1  # found by the phrase and by single keywords, kept once
    assert res.warnings == []


def test_budget_caps_requests(tmp_path):
    nb, _ = _nb(tmp_path, max_calls=6)
    chats = {}
    for i in range(1, 7):
        entity = channel(i, f"C{i}", username=f"c{i}")
        nb.add_source(owner_id=OWNER, entity=entity)
        chats[i] = (entity, [FakeMessage(1, "قیمت خانه")])
    client = FakeLiveClient(chats)
    res = _search(nb, client, "قیمت خانه در مسقط")
    assert len(client.calls_of("search")) == 6  # one variant for each of six sources, not 6 x 6
    assert len(res.hits) == 6


def test_many_sources_use_account_wide_search_and_filter(tmp_path):
    nb, _ = _nb(tmp_path)
    chats = {}
    for i in range(1, 14):
        entity = channel(i, f"C{i}", username=f"c{i}", left=(i == 13))
        nb.add_source(owner_id=OWNER, entity=entity)
        chats[i] = (entity, [FakeMessage(1, "خانه")] if i <= 2 else [])
    outsider = channel(99, "Not mine")
    chats[99] = (outsider, [FakeMessage(1, "خانه")])
    client = FakeLiveClient(chats)
    res = _search(nb, client)
    assert {call[1] for call in client.calls_of("search")} == {None}
    assert sorted(h.source_title for h in res.hits) == ["C1", "C2"]
    assert any("C13" in w for w in res.warnings)
    # Account-wide search only returns the newest matches; say so rather than look complete.
    assert any("whole account" in w for w in res.warnings)


def test_scope_all_chats_ignores_sources(tmp_path):
    nb, _ = _nb(tmp_path)
    client = FakeLiveClient({99: (channel(99, "Anywhere"), [FakeMessage(1, "خانه")])})
    res = _search(nb, client, scope="all_chats")
    assert [h.source_title for h in res.hits] == ["Anywhere"]
    assert res.warnings == []


def test_explicit_sources_search_a_chat_outside_the_notebook(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")]), 6: (NEWS, [FakeMessage(2, "خانه")])})
    res = _search(nb, client, sources=[SourceInfo.from_entity(NEWS)])
    assert [(h.source_title, h.message_id) for h in res.hits] == [("News", 2)]
    assert {call[1] for call in client.calls_of("search")} == {6}


def test_cache_serves_an_identical_search_until_it_expires(tmp_path):
    clock = Clock()
    nb, _ = _nb(tmp_path, clock=clock, cache_seconds=120)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")])})
    first = _search(nb, client)
    calls = len(client.calls_of("search"))
    second = _search(nb, client)
    assert len(client.calls_of("search")) == calls
    assert [h.message_id for h in second.hits] == [h.message_id for h in first.hits] == [1]
    assert second.hits[0].matched == first.hits[0].matched  # a cached hit is not mutated between uses
    clock.t += 121
    _search(nb, client)
    assert len(client.calls_of("search")) > calls


def test_floodwait_threshold_is_lowered_for_the_search_and_restored(tmp_path):
    nb, _ = _nb(tmp_path, floodwait_seconds=15)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")])})
    _search(nb, client)
    assert set(client.thresholds_seen) == {15}
    assert client.flood_sleep_threshold == 60


def test_long_floodwait_returns_partial_with_warning(tmp_path):
    nb, _ = _nb(tmp_path, concurrency=1)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    nb.add_source(owner_id=OWNER, entity=NEWS)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")]), 6: (NEWS, [FakeMessage(2, "خانه")])})
    client.flood_on_search = {2: 600}
    res = _search(nb, client)
    assert [h.message_id for h in res.hits] == [1]
    assert any("600" in w for w in res.warnings)
    assert len(client.calls_of("search")) == 2  # nothing more was sent after Telegram said to wait
    assert client.flood_sleep_threshold == 60


def test_unreachable_source_is_skipped_with_warning(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    nb.add_source(owner_id=OWNER, entity=NEWS)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")]), 6: (NEWS, [FakeMessage(2, "خانه")])})
    client.dead_chats = {6}
    res = _search(nb, client)
    assert [h.source_title for h in res.hits] == ["Oman Homes"]
    assert sum("News" in w for w in res.warnings) == 1  # named once, however many variants were tried


def test_source_stored_without_access_hash_is_skipped_with_warning(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=channel(7, "Hashless", access_hash=None))
    res = _search(nb, FakeLiveClient())
    assert res.hits == [] and any("Hashless" in w for w in res.warnings)


def test_stop_word_query_returns_warning_without_requests(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")])})
    for query in ("در از به", "   ", ""):
        res = _search(nb, client, query)
        assert res.hits == [] and len(res.warnings) == 1
    assert client.calls == []


def test_no_sources_returns_warning_without_requests(tmp_path):
    nb, _ = _nb(tmp_path)
    client = FakeLiveClient()
    res = _search(nb, client)
    assert res.hits == [] and len(res.warnings) == 1 and client.calls == []


def test_synonym_only_hit_is_kept_below_direct_hits(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "ویلا در مسقط"), FakeMessage(2, "خانه در مسقط")])})
    res = _search(nb, client, "خانه", extra=["ویلا"])
    assert [h.message_id for h in res.hits] == [2, 1]
    assert res.hits[1].score > 0


def test_tag_only_search_finds_hashtagged_messages(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "یک ایده #idea"), FakeMessage(2, "بدون تگ")])})
    res = _search(nb, client, "", tag="idea")
    assert [h.message_id for h in res.hits] == [1]
    assert client.calls_of("search")[0][2] == "#idea"


def test_recent_hits_rank_above_old_ones_of_equal_match(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [
        FakeMessage(1, "خانه", date=days_ago(700)), FakeMessage(2, "خانه", date=days_ago(2))])})
    assert [h.message_id for h in _search(nb, client).hits] == [2, 1]


def test_top_k_limits_the_result(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(i, "خانه") for i in range(1, 9)])})
    assert len(_search(nb, client, top_k=3).hits) == 3


def test_cached_transcripts_are_merged_as_hits(tmp_path):
    nb, repo = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=FRIENDS)
    repo.save_native_transcript(owner_id=OWNER, chat_id=-1000000000008, message_id=4, text="درباره خانه حرف زدیم",
                                message_date=days_ago(3).isoformat(), created_at="x")
    client = FakeLiveClient({8: (FRIENDS, [FakeMessage(4, "", voice=object())])})
    res = _search(nb, client)
    (hit,) = res.hits
    assert (hit.message_id, hit.text, hit.media_kind, hit.source_title) == (4, "درباره خانه حرف زدیم", "voice", "Friends")
    assert hit.url == "https://t.me/c/8/4"


def test_context_auto_fetches_for_groups_not_channels(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    nb.add_source(owner_id=OWNER, entity=FRIENDS)
    ada = user(3, "Ada")
    client = FakeLiveClient({
        5: (HOMES, [FakeMessage(1, "قبل"), FakeMessage(2, "خانه"), FakeMessage(3, "بعد")]),
        8: (FRIENDS, [FakeMessage(1, "قبل", sender=ada), FakeMessage(2, "خانه", sender=ada), FakeMessage(3, "بعد", sender=ada)]),
    })
    res = _search(nb, client, context=None)
    by_source = {h.source_title: h for h in res.hits}
    assert by_source["Oman Homes"].context == []
    assert [c["text"] for c in by_source["Friends"].context] == ["قبل", "بعد"]
    assert [call[1] for call in client.calls_of("around")] == [8]


def test_explicit_context_applies_to_channels_too(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "قبل"), FakeMessage(2, "خانه"), FakeMessage(3, "بعد")])})
    (hit,) = _search(nb, client, context=1).hits
    assert [c["id"] for c in hit.context] == [1, 3]


def test_chat_that_is_also_indexed_is_left_to_the_index(tmp_path):
    nb, repo = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    nb.add_source(owner_id=OWNER, entity=NEWS)
    repo.upsert_channel(owner_id=OWNER, telegram_id=5, channel_url="https://t.me/omanhomes", title="Oman Homes", username="omanhomes")
    client = FakeLiveClient({5: (HOMES, [FakeMessage(1, "خانه")]), 6: (NEWS, [FakeMessage(2, "خانه")])})
    res = _search(nb, client)
    assert [h.source_title for h in res.hits] == ["News"]
    assert {call[1] for call in client.calls_of("search")} == {6}


# ---- recent material ----------------------------------------------------------------

def test_recent_splits_the_limit_across_sources(tmp_path):
    nb, _ = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    nb.add_source(owner_id=OWNER, entity=NEWS)
    client = FakeLiveClient({
        5: (HOMES, [FakeMessage(i, f"h{i}", date=days_ago(20 - i)) for i in range(1, 11)]),
        6: (NEWS, [FakeMessage(i, f"n{i}", date=days_ago(20 - i)) for i in range(1, 11)]),
    })
    res = run(nb.recent(client, owner_id=OWNER, limit=10))
    assert sorted(call[3] for call in client.calls_of("history")) == [5, 5]
    assert len(res.hits) == 10 and res.warnings == []
    assert res.hits[0].date >= res.hits[-1].date  # newest first across sources


def test_recent_leaves_out_sources_beyond_what_the_limit_can_feed(tmp_path):
    nb, _ = _nb(tmp_path)
    chats = {}
    for i in range(1, 4):
        entity = channel(i, f"C{i}", username=f"c{i}")
        nb.add_source(owner_id=OWNER, entity=entity)
        chats[i] = (entity, [FakeMessage(1, "x")])
    client = FakeLiveClient(chats)
    res = run(nb.recent(client, owner_id=OWNER, limit=10))
    assert len(client.calls_of("history")) == 2  # 10 // 5 sources can each get the floor of 5
    assert any("C3" in w for w in res.warnings)


# ---- transcription --------------------------------------------------------------------

def _voice(tmp_path, **transcribe):
    nb, repo = _nb(tmp_path)
    client = FakeLiveClient({8: (FRIENDS, [FakeMessage(4, "", voice=object(), date=days_ago(3))])})
    client.transcribe = transcribe
    return nb, repo, client, SourceInfo.from_entity(FRIENDS)


def test_transcribe_caches_done_result(tmp_path):
    nb, repo, client, source = _voice(tmp_path, text="سلام دنیا", pending=False, trial_remains_num=1)
    first = run(nb.transcribe(client, owner_id=OWNER, source=source, message_id=4))
    assert (first["status"], first["text"], first["cached"], first["trial_remains_num"]) == ("done", "سلام دنیا", False, 1)
    second = run(nb.transcribe(client, owner_id=OWNER, source=source, message_id=4))
    assert (second["status"], second["text"], second["cached"]) == ("done", "سلام دنیا", True)
    assert len(client.calls_of("request")) == 1  # Telegram's quota is spent once per message
    (row,) = repo.search_native_transcripts(owner_id=OWNER, terms=["سلام"])
    assert row["message_date"] == days_ago(3).isoformat()


def test_transcribe_does_not_cache_pending(tmp_path):
    nb, repo, client, source = _voice(tmp_path, text="سل", pending=True)
    out = run(nb.transcribe(client, owner_id=OWNER, source=source, message_id=4, wait_seconds=0.01))
    assert (out["status"], out["cached"]) == ("pending", False)
    assert repo.get_native_transcript(owner_id=OWNER, chat_id=source.chat_id, message_id=4) is None


# ---- the indexed side stays free when unused ------------------------------------------

class _ExplodingEmbeddings:
    enabled = True
    api_key = None

    def embed(self, *args, **kwargs):
        raise AssertionError("no embedding call may be made when nothing is indexed")


def test_indexed_search_skips_embedding_when_nothing_indexed(tmp_path):
    repo = Repository(tmp_path / "store.db")
    repo.init()
    assert SearchService(repo, _ExplodingEmbeddings()).search(owner_id=OWNER, query="x") == []


# ---- spellings: the search engine does not fold them, so we must ask both ways -----------------

def _one_chat(tmp_path, text, **kw):
    nb, _ = _nb(tmp_path, **kw)
    nb.add_source(owner_id=OWNER, entity=HOMES)
    return nb, FakeLiveClient({5: (HOMES, [FakeMessage(1, text)])})


def test_persian_question_finds_a_message_typed_with_arabic_code_points(tmp_path):
    nb, client = _one_chat(tmp_path, "اين كتاب خوبي است")
    assert [h.message_id for h in _search(nb, client, "کتاب").hits] == [1]


def test_arabic_spelled_question_finds_a_message_typed_in_persian(tmp_path):
    nb, client = _one_chat(tmp_path, "این کتاب خوبی است")
    assert [h.message_id for h in _search(nb, client, "كتاب").hits] == [1]


def test_question_is_sent_to_telegram_as_typed(tmp_path):
    nb, client = _one_chat(tmp_path, "آپارتمان نوساز در مسئله ۵۰۰۰")
    assert [h.message_id for h in _search(nb, client, "آپارتمان").hits] == [1]
    assert client.calls_of("search")[0][2] == "آپارتمان"


def test_plural_typed_without_zwnj_finds_the_zwnj_form(tmp_path):
    nb, client = _one_chat(tmp_path, "کتاب‌ها رسید")
    (hit,) = _search(nb, client, "کتابها").hits
    assert hit.message_id == 1 and hit.score > 0


def test_other_spelling_is_still_searched_at_two_requests_per_source(tmp_path):
    nb, _ = _nb(tmp_path)  # 24 requests over 12 sources: two variants each
    chats = {}
    for i in range(1, 13):
        entity = channel(i, f"C{i}", username=f"c{i}")
        nb.add_source(owner_id=OWNER, entity=entity)
        chats[i] = (entity, [FakeMessage(1, "قيمت خانه")] if i == 7 else [])
    client = FakeLiveClient(chats)
    res = _search(nb, client, "قیمت خانه در مسقط")
    assert [h.source_title for h in res.hits] == ["C7"]
    assert len(client.calls_of("search")) == 24


def test_one_search_request_never_asks_for_more_than_a_telegram_page(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")
    _search(nb, client, top_k=300)
    assert {call[3] for call in client.calls_of("search")} == {100}


# ---- the shared client's FloodWait threshold ---------------------------------------------------

def test_overlapping_searches_restore_the_flood_threshold(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")

    async def scenario():
        client.hold = {"خانه": asyncio.Event(), "مسقط": asyncio.Event()}
        first = asyncio.create_task(nb.search(client, owner_id=OWNER, query="خانه"))
        await asyncio.sleep(0.01)  # the first search is waiting on Telegram
        second = asyncio.create_task(nb.search(client, owner_id=OWNER, query="مسقط"))
        await asyncio.sleep(0.01)  # the second started while the threshold was already lowered
        client.hold["خانه"].set()
        await first
        assert client.flood_sleep_threshold == 15  # the second search is still in flight
        client.hold["مسقط"].set()
        await second

    run(scenario())
    assert client.flood_sleep_threshold == 60  # the client's own value, not the lowered one


def test_a_lower_flood_threshold_is_never_raised(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")
    client.flood_sleep_threshold = 0
    _search(nb, client)
    assert set(client.thresholds_seen) == {0} and client.flood_sleep_threshold == 0


# ---- failures that are not about one chat must not be reported as a missing chat -----------------

def test_dead_session_is_raised_not_reported_as_a_missing_chat(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")
    client.raise_on_search = errors.AuthKeyUnregisteredError(request=None)
    with pytest.raises(errors.AuthKeyUnregisteredError):
        _search(nb, client)
    assert client.flood_sleep_threshold == 60


def test_network_error_is_raised(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")
    client.raise_on_search = ConnectionError("connection lost")
    with pytest.raises(ConnectionError):
        _search(nb, client)


# ---- cache ------------------------------------------------------------------------------------

def test_forget_drops_an_owners_cached_searches(tmp_path):
    nb, client = _one_chat(tmp_path, "خانه")
    _search(nb, client)
    calls = len(client.calls_of("search"))
    nb.forget(owner_id=OWNER)
    _search(nb, client)
    assert len(client.calls_of("search")) > calls


def test_stored_transcripts_respect_the_date_window(tmp_path):
    nb, repo = _nb(tmp_path)
    nb.add_source(owner_id=OWNER, entity=FRIENDS)
    for message_id, age in ((4, 30), (5, 10), (6, 1)):
        repo.save_native_transcript(owner_id=OWNER, chat_id=-1000000000008, message_id=message_id, text="درباره خانه",
                                    message_date=days_ago(age).isoformat(), created_at="x")
    client = FakeLiveClient({8: (FRIENDS, [])})
    res = _search(nb, client, since=days_ago(20), until=days_ago(5))
    assert [h.message_id for h in res.hits] == [5]
