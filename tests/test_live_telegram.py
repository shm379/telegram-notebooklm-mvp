import asyncio
from types import SimpleNamespace

from live_fakes import FakeLiveClient, FakeMessage, channel, days_ago, group, user
from telethon import errors, functions, types

from telegram_notebook.live_telegram import (
    LiveHit,
    SourceInfo,
    fetch_context,
    media_kind,
    message_text,
    message_url,
    native_transcribe,
    recent_messages,
    search_chat,
    search_global,
)

CHAN = channel(5, "Oman Homes", username="omanhomes")
GROUP = channel(8, "Friends", megagroup=True)


def run(coro):
    return asyncio.run(coro)


# ---- describing a chat -------------------------------------------------------

def test_source_from_public_channel():
    s = SourceInfo.from_entity(CHAN)
    assert (s.chat_id, s.bare_id, s.peer_type, s.kind) == (-1000000000005, 5, "channel", "channel")
    assert (s.title, s.username, s.ref, s.access_hash, s.joined) == ("Oman Homes", "omanhomes", "@omanhomes", 111, True)


def test_source_kinds_and_refs():
    assert SourceInfo.from_entity(GROUP).kind == "supergroup"
    basic = SourceInfo.from_entity(group(9, "Family"))
    assert (basic.chat_id, basic.peer_type, basic.kind, basic.ref) == (-9, "chat", "group", "-9")
    person = SourceInfo.from_entity(user(3, "Ada", last_name="Lovelace"))
    assert (person.chat_id, person.peer_type, person.kind, person.title) == (3, "user", "user", "Ada Lovelace")
    assert SourceInfo.from_entity(user(4, "Helper", bot=True)).kind == "bot"


def test_source_for_the_account_itself_is_saved_messages():
    me = SourceInfo.from_entity(user(77, "Me", is_self=True))
    assert (me.peer_type, me.ref, me.title) == ("self", "me", "Saved Messages")
    assert isinstance(me.peer(), types.InputPeerSelf)


def test_source_records_that_the_account_is_not_a_member():
    assert SourceInfo.from_entity(channel(6, "Public", username="pub", left=True)).joined is False


def test_stored_source_builds_its_input_peer_without_a_lookup():
    row = {"chat_id": -1000000000005, "bare_id": 5, "peer_type": "channel", "access_hash": 111,
           "title": "Oman Homes", "username": "omanhomes", "kind": "channel", "ref": "@omanhomes", "joined": 1}
    peer = SourceInfo.from_row(row).peer()
    assert isinstance(peer, types.InputPeerChannel) and (peer.channel_id, peer.access_hash) == (5, 111)
    assert isinstance(SourceInfo.from_row({**row, "peer_type": "user", "bare_id": 3}).peer(), types.InputPeerUser)
    assert isinstance(SourceInfo.from_row({**row, "peer_type": "chat", "bare_id": 9, "access_hash": None}).peer(),
                      types.InputPeerChat)


def test_stored_channel_without_access_hash_cannot_be_opened():
    row = {"chat_id": -1000000000005, "bare_id": 5, "peer_type": "channel", "access_hash": None,
           "title": "X", "username": None, "kind": "channel", "ref": "-1000000000005", "joined": 1}
    try:
        SourceInfo.from_row(row).peer()
    except ValueError as exc:
        assert "X" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# ---- the text Telegram already holds -------------------------------------------

def test_message_text_includes_caption_filename_preview_and_poll():
    m = FakeMessage(
        1, "گزارش",
        file=SimpleNamespace(name="report.pdf", mime_type="application/pdf"),
        web_preview=SimpleNamespace(title="T", description="D", url="https://x"),
    )
    assert message_text(m) == "گزارش\nreport.pdf\nT\nD"
    poll = SimpleNamespace(poll=SimpleNamespace(
        question=SimpleNamespace(text="کدام؟"),
        answers=[SimpleNamespace(text=SimpleNamespace(text="الف")), SimpleNamespace(text="ب")],
    ))
    assert message_text(FakeMessage(2, "", poll=poll)) == "کدام؟\nالف\nب"


def test_message_text_does_not_repeat_the_same_line():
    m = FakeMessage(1, "T", web_preview=SimpleNamespace(title="T", description=None, url="u"))
    assert message_text(m) == "T"


def test_media_kind():
    assert media_kind(FakeMessage(1, voice=object())) == "voice"
    assert media_kind(FakeMessage(1, video_note=object())) == "video_note"
    assert media_kind(FakeMessage(1, photo=object())) == "photo"
    assert media_kind(FakeMessage(1, "plain")) is None


def test_message_url_public_private_and_no_link():
    assert message_url(SourceInfo.from_entity(CHAN), 7) == "https://t.me/omanhomes/7"
    assert message_url(SourceInfo.from_entity(channel(5, "Private")), 7) == "https://t.me/c/5/7"
    assert message_url(SourceInfo.from_entity(group(9, "Family")), 7) is None
    # A username on a person is their profile, not a place messages can be linked in.
    assert message_url(SourceInfo.from_entity(user(3, "Ada", username="ada")), 7) is None


# ---- search --------------------------------------------------------------------

def test_search_chat_passes_query_and_respects_since():
    client = FakeLiveClient({5: (CHAN, [
        FakeMessage(3, "خانه در مسقط", date=days_ago(1)),
        FakeMessage(2, "خانه قدیمی", date=days_ago(40)),
        FakeMessage(1, "چیز دیگر", date=days_ago(1)),
    ])})
    hits = run(search_chat(client, SourceInfo.from_entity(CHAN), "خانه", since=days_ago(10)))
    assert [h.message_id for h in hits] == [3]
    assert client.calls_of("search") == [("search", 5, "خانه", 20)]
    hit = hits[0]
    assert (hit.chat_id, hit.source_title, hit.url, hit.text) == (
        -1000000000005, "Oman Homes", "https://t.me/omanhomes/3", "خانه در مسقط")
    assert hit.date == days_ago(1).isoformat()


def test_search_chat_respects_until():
    client = FakeLiveClient({5: (CHAN, [
        FakeMessage(3, "خانه نو", date=days_ago(1)),
        FakeMessage(2, "خانه قدیمی", date=days_ago(40)),
    ])})
    hits = run(search_chat(client, SourceInfo.from_entity(CHAN), "خانه", until=days_ago(10)))
    assert [h.message_id for h in hits] == [2]


def test_search_global_uses_message_chat_as_source():
    other = channel(6, "News", username="news")
    client = FakeLiveClient({
        5: (CHAN, [FakeMessage(3, "خانه در مسقط")]),
        6: (other, [FakeMessage(9, "خانه در صلاله", sender=user(3, "Ada"))]),
    })
    hits = run(search_global(client, "خانه"))
    assert {(h.chat_id, h.message_id, h.source_title) for h in hits} == {
        (-1000000000005, 3, "Oman Homes"), (-1000000000006, 9, "News")}
    assert client.calls_of("search") == [("search", None, "خانه", 50)]
    assert next(h for h in hits if h.message_id == 9).sender == "Ada"


def test_fetch_context_returns_neighbours_oldest_first_without_the_hit():
    msgs = [FakeMessage(i, f"m{i}", sender=user(3, "Ada")) for i in range(1, 8)]
    client = FakeLiveClient({8: (GROUP, msgs)})
    ctx = run(fetch_context(client, SourceInfo.from_entity(GROUP), 4, before=2, after=1))
    assert [c["id"] for c in ctx] == [2, 3, 5]
    assert ctx[0] == {"id": 2, "date": msgs[1].date.isoformat(), "sender": "Ada", "text": "m2"}


def test_recent_messages_newest_first_and_only_with_text():
    client = FakeLiveClient({5: (CHAN, [
        FakeMessage(1, "old", date=days_ago(3)),
        FakeMessage(2, "", date=days_ago(2), photo=object()),
        FakeMessage(3, "new", date=days_ago(1)),
    ])})
    hits = run(recent_messages(client, SourceInfo.from_entity(CHAN), limit=10))
    assert [h.message_id for h in hits] == [3, 1]


# ---- Telegram's own transcription -----------------------------------------------

def _voice_client(**transcribe):
    client = FakeLiveClient({8: (GROUP, [FakeMessage(4, "", voice=object()), FakeMessage(5, "text only")])})
    client.transcribe = transcribe
    return client


def test_native_transcribe_done_immediately():
    client = _voice_client(text="سلام دنیا", pending=False, trial_remains_num=1, trial_remains_until_date=days_ago(-3))
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 4))
    assert (out["status"], out["text"], out["trial_remains_num"]) == ("done", "سلام دنیا", 1)
    assert out["trial_remains_until_date"] == days_ago(-3).isoformat()
    request = client.calls_of("request")[0][1]
    assert isinstance(request, functions.messages.TranscribeAudioRequest) and request.msg_id == 4


def test_native_transcribe_pending_then_update():
    client = _voice_client(text="سل", pending=True, update="سلام دنیا")
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 4, wait_seconds=2))
    assert (out["status"], out["text"]) == ("done", "سلام دنیا")
    assert client._handlers == []  # the listener is always removed


def test_native_transcribe_pending_times_out():
    client = _voice_client(text="سل", pending=True)
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 4, wait_seconds=0.01))
    assert (out["status"], out["text"]) == ("pending", "سل")
    assert client._handlers == []


def test_native_transcribe_quota_exhausted():
    client = _voice_client(**{"raise": errors.PremiumAccountRequiredError(request=None)})
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 4))
    assert out["status"] == "premium_required" and out["text"] is None


def test_native_transcribe_other_telegram_error_is_reported_not_raised():
    client = _voice_client(**{"raise": errors.BadRequestError(None, "TRANSCRIPTION_FAILED")})
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 4))
    assert out["status"] == "failed" and "TRANSCRIPTION_FAILED" in out["error"]


def test_native_transcribe_not_voice_spends_no_request():
    client = _voice_client(text="x")
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 5))
    assert out["status"] == "not_voice" and client.calls_of("request") == []


def test_native_transcribe_missing_message():
    client = _voice_client(text="x")
    out = run(native_transcribe(client, SourceInfo.from_entity(GROUP), 99))
    assert out["status"] == "not_found" and client.calls_of("request") == []


# ---- results ---------------------------------------------------------------------

def _hit(**over):
    base = dict(chat_id=-1000000000005, message_id=3, date="2026-12-19T12:00:00+00:00", text="خانه",
                sender=None, source_title="Oman Homes", source_username="omanhomes",
                url="https://t.me/omanhomes/3", media_kind=None)
    return LiveHit(**{**base, **over})


def test_live_hit_to_search_result_keeps_link_and_text():
    r = _hit(score=1.2).to_search_result()
    assert (r.channel_title, r.channel_url, r.message_url, r.chunk_text, r.media_kind, r.score) == (
        "Oman Homes", "https://t.me/omanhomes", "https://t.me/omanhomes/3", "خانه", "text", 1.2)
    private = _hit(source_username=None, url=None).to_search_result()
    assert private.channel_url == "telegram://chat/-1000000000005" and private.message_url is None


def test_live_hit_to_dict_always_carries_a_locator():
    d = _hit(source_username=None, url=None, matched=["خانه"]).to_dict()
    assert d["origin"] == "telegram_live"
    assert (d["chat_id"], d["message_id"], d["source"]["title"], d["url"]) == (-1000000000005, 3, "Oman Homes", None)
    assert "context" not in d and "source_info" not in d


def test_search_sends_one_request_even_when_the_page_is_short():
    # Telethon's iterator asks again after a short page from a channel; a search here is one request.
    client = FakeLiveClient({5: (CHAN, [FakeMessage(i, "خانه") for i in range(1, 4)])})
    hits = run(search_chat(client, SourceInfo.from_entity(CHAN), "خانه", limit=16))
    assert len(hits) == 3 and len(client.calls_of("search")) == 1
    run(search_global(client, "خانه"))
    assert len(client.calls_of("search")) == 2


def test_recent_messages_of_a_short_chat_is_one_request():
    client = FakeLiveClient({5: (CHAN, [FakeMessage(1, "a"), FakeMessage(2, "b")])})
    run(recent_messages(client, SourceInfo.from_entity(CHAN), limit=30))
    assert len(client.calls_of("history")) == 1
