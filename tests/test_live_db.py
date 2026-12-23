import sqlite3

from telegram_notebook import config
from telegram_notebook.db import Repository


def _repo(tmp_path):
    repo = Repository(tmp_path / "store.db")
    repo.init()
    return repo


def _add(repo, **over):
    base = dict(owner_id=1, chat_id=-1000000000005, ref="@omanhomes", title="Oman Homes", username="omanhomes",
                kind="channel", peer_type="channel", bare_id=5, access_hash=111, joined=True,
                added_at="2026-12-20T00:00:00+00:00")
    return repo.add_live_source(**{**base, **over})


def test_live_source_round_trip(tmp_path):
    repo = _repo(tmp_path)
    _add(repo)
    (row,) = repo.list_live_sources(owner_id=1)
    assert (row["chat_id"], row["ref"], row["title"], row["username"], row["kind"]) == (
        -1000000000005, "@omanhomes", "Oman Homes", "omanhomes", "channel")
    assert (row["peer_type"], row["bare_id"], row["access_hash"], row["joined"]) == ("channel", 5, 111, True)
    assert repo.remove_live_source(owner_id=1, chat_id=-1000000000005) is True
    assert repo.list_live_sources(owner_id=1) == []
    assert repo.remove_live_source(owner_id=1, chat_id=-1000000000005) is False


def test_adding_the_same_chat_again_updates_it_in_place(tmp_path):
    repo = _repo(tmp_path)
    first = _add(repo)
    second = _add(repo, title="Oman Homes (renamed)", access_hash=999, joined=False)
    (row,) = repo.list_live_sources(owner_id=1)
    assert first == second == row["id"]
    assert (row["title"], row["access_hash"], row["joined"]) == ("Oman Homes (renamed)", 999, False)


def test_live_sources_are_per_owner_and_listed_in_the_order_added(tmp_path):
    repo = _repo(tmp_path)
    _add(repo, chat_id=-1, bare_id=1, title="first")
    _add(repo, chat_id=-2, bare_id=2, title="second")
    _add(repo, owner_id=2, chat_id=-3, bare_id=3, title="theirs")
    assert [r["title"] for r in repo.list_live_sources(owner_id=1)] == ["first", "second"]
    assert [r["title"] for r in repo.list_live_sources(owner_id=2)] == ["theirs"]


def test_large_access_hash_survives_storage(tmp_path):
    repo = _repo(tmp_path)
    _add(repo, access_hash=-8123456789012345678)
    assert repo.list_live_sources(owner_id=1)[0]["access_hash"] == -8123456789012345678


def test_native_transcript_round_trip(tmp_path):
    repo = _repo(tmp_path)
    assert repo.get_native_transcript(owner_id=1, chat_id=-8, message_id=4) is None
    repo.save_native_transcript(owner_id=1, chat_id=-8, message_id=4, text="سلام", message_date="2026-12-01T00:00:00+00:00",
                                created_at="2026-12-20T00:00:00+00:00")
    repo.save_native_transcript(owner_id=1, chat_id=-8, message_id=4, text="سلام دنیا", message_date="2026-12-01T00:00:00+00:00",
                                created_at="2026-12-21T00:00:00+00:00")
    assert repo.get_native_transcript(owner_id=1, chat_id=-8, message_id=4) == "سلام دنیا"
    assert repo.get_native_transcript(owner_id=2, chat_id=-8, message_id=4) is None


def test_transcripts_are_searchable_across_spellings(tmp_path):
    repo = _repo(tmp_path)
    repo.save_native_transcript(owner_id=1, chat_id=-8, message_id=4, text="این كتاب خوبي است",
                                message_date="2026-12-01T00:00:00+00:00", created_at="x")
    repo.save_native_transcript(owner_id=1, chat_id=-9, message_id=7, text="چیز دیگر", message_date=None, created_at="x")
    found = repo.search_native_transcripts(owner_id=1, terms=["کتاب"])
    assert [(r["chat_id"], r["message_id"], r["message_date"]) for r in found] == [(-8, 4, "2026-12-01T00:00:00+00:00")]
    assert repo.search_native_transcripts(owner_id=1, terms=["کتاب"], chat_ids=[-9]) == []
    assert repo.search_native_transcripts(owner_id=1, terms=[]) == []
    assert repo.search_native_transcripts(owner_id=2, terms=["کتاب"]) == []


def test_an_existing_database_gains_the_live_tables(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE channels (id INTEGER PRIMARY KEY, owner_id INTEGER, telegram_id INTEGER, "
                     "channel_url TEXT, channel_title TEXT, channel_username TEXT)")
    repo = Repository(path)
    repo.init()
    repo.init()  # idempotent
    assert repo.list_live_sources(owner_id=1) == []


def test_live_settings_defaults_and_overrides(monkeypatch):
    for name in ("NOTEBOOK_LIVE_MAX_CALLS", "NOTEBOOK_LIVE_CACHE_SECONDS", "NOTEBOOK_LIVE_FLOODWAIT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert (s.live_max_calls, s.live_cache_seconds, s.live_floodwait_seconds) == (24, 120, 15)

    monkeypatch.setenv("NOTEBOOK_LIVE_MAX_CALLS", "7")
    monkeypatch.setenv("NOTEBOOK_LIVE_CACHE_SECONDS", "0")
    monkeypatch.setenv("NOTEBOOK_LIVE_FLOODWAIT_SECONDS", "3")
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert (s.live_max_calls, s.live_cache_seconds, s.live_floodwait_seconds) == (7, 0, 3)
    config.get_settings.cache_clear()


def test_transcript_search_ignores_zwnj_differences(tmp_path):
    repo = _repo(tmp_path)
    repo.save_native_transcript(owner_id=1, chat_id=-8, message_id=4, text="کتاب‌ها رسید", message_date=None, created_at="x")
    assert [r["message_id"] for r in repo.search_native_transcripts(owner_id=1, terms=["کتابها"])] == [4]
