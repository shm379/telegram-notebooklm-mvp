"""The live adapters against Telethon's own iterator, with only the network replaced.

``live_fakes`` imitates Telethon; these tests use the real ``TelegramClient`` so
that a request count or a peer type cannot be right only in the imitation.
"""
import asyncio
from datetime import UTC, datetime

import pytest
from telethon import TelegramClient, functions, types
from telethon.sessions import StringSession

from telegram_notebook.live_telegram import SourceInfo, fetch_context, recent_messages, search_chat, search_global

SOURCE = SourceInfo(chat_id=-1000000000005, title="C", username=None, kind="channel", bare_id=5,
                    peer_type="channel", access_hash=111)
CHANNEL = types.Channel(id=5, title="C", photo=types.ChatPhotoEmpty(), date=None, access_hash=111, broadcast=True)


class OfflineClient(TelegramClient):
    """Answers the first history/search request with ``count`` messages and any later one with none."""

    def __init__(self, *, reply: str, count: int):
        super().__init__(StringSession(), 1, "x")
        self.reply = reply
        self.count = count
        self.sent = []

    async def __call__(self, request, ordered=False, flood_sleep_threshold=None):
        self.sent.append(request)
        messages = [
            types.Message(id=1000 - i, peer_id=types.PeerChannel(5), date=datetime(2026, 12, 1, tzinfo=UTC), message="خانه")
            for i in range(self.count)
        ] if len(self.sent) == 1 else []
        common = {"messages": messages, "topics": [], "chats": [CHANNEL], "users": []}
        if self.reply == "channel":
            return types.messages.ChannelMessages(pts=1, count=self.count, **common)
        if self.reply == "slice":
            return types.messages.MessagesSlice(count=self.count, **common)
        return types.messages.Messages(**common)


def _run(make_call, *, reply, count):
    async def scenario():
        client = OfflineClient(reply=reply, count=count)
        return client, await make_call(client)
    return asyncio.run(scenario())


@pytest.mark.parametrize("reply", ["channel", "slice", "messages"])
@pytest.mark.parametrize("count", [0, 3, 16])
def test_one_chat_search_is_one_request(reply, count):
    client, hits = _run(lambda c: search_chat(c, SOURCE, "خانه", limit=16), reply=reply, count=count)
    assert len(hits) == count
    (request,) = client.sent
    assert isinstance(request, functions.messages.SearchRequest) and request.q == "خانه"
    assert (request.peer.channel_id, request.peer.access_hash) == (5, 111)  # the stored peer, not a lookup


@pytest.mark.parametrize("reply", ["slice", "messages"])
def test_account_wide_search_is_one_request(reply):
    client, hits = _run(lambda c: search_global(c, "خانه", limit=50), reply=reply, count=3)
    assert [h.chat_id for h in hits] == [-1000000000005] * 3
    (request,) = client.sent
    assert isinstance(request, functions.messages.SearchGlobalRequest)


def test_recent_messages_of_a_short_channel_is_one_request():
    client, hits = _run(lambda c: recent_messages(c, SOURCE, limit=30), reply="channel", count=3)
    assert len(hits) == 3 and len(client.sent) == 1


def test_context_is_one_request():
    client, context = _run(lambda c: fetch_context(c, SOURCE, 999, before=2, after=2), reply="channel", count=3)
    assert [m["id"] for m in context] == [998, 1000] and len(client.sent) == 1
