"""A fake Telethon client for the live-notebook tests. No network, no session.

It answers the handful of calls the live code makes (search, history around a
message, one message by id, the transcription request, sending a message) from
in-memory data, and records every request so a test can count them.

It is deliberately no kinder than the real thing, because a test that passes
against a forgiving fake proves nothing:

* Search compares code points as stored. It does not fold ي/ی or ك/ک, does not
  drop the zero-width non-joiner and does not convert digits. A query word
  matches a message word it is a prefix of, which is how Telegram's own search
  behaves; every word of the query must match.
* ``iter_messages`` pages the way Telethon does. One "search" or "history"
  entry is recorded per request sent, and a consumer that keeps iterating
  after a short first page causes a second request, exactly as Telethon's
  iterator does for channels.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from telethon import errors, functions, types

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def days_ago(n: float) -> datetime:
    return NOW - timedelta(days=n)


def channel(id: int, title: str, *, username: str | None = None, megagroup: bool = False,
            access_hash: int | None = 111, left: bool = False) -> SimpleNamespace:
    """A broadcast channel, or a supergroup when ``megagroup`` is set."""
    return SimpleNamespace(id=id, title=title, username=username, broadcast=not megagroup,
                           megagroup=megagroup, access_hash=access_hash, left=left)


def group(id: int, title: str) -> SimpleNamespace:
    """A basic (non-super) group."""
    return SimpleNamespace(id=id, title=title, username=None, left=False)


def user(id: int, first_name: str, *, last_name: str | None = None, username: str | None = None,
         access_hash: int | None = 222, bot: bool = False, is_self: bool = False) -> SimpleNamespace:
    return SimpleNamespace(id=id, first_name=first_name, last_name=last_name, username=username,
                           access_hash=access_hash, bot=bot, is_self=is_self)


class FakeMessage:
    def __init__(self, id: int, text: str = "", *, date: datetime | None = None, sender=None, chat=None,
                 voice=None, video_note=None, photo=None, video=None, audio=None, document=None,
                 file=None, web_preview=None, poll=None, post_author: str | None = None):
        self.id = id
        self.message = text
        self.date = date or days_ago(1)
        self.sender = sender
        self.chat = chat
        self.voice = voice
        self.video_note = video_note
        self.photo = photo
        self.video = video
        self.audio = audio
        self.document = document
        self.file = file
        self.web_preview = web_preview
        self.poll = poll
        self.post_author = post_author


_WORD = re.compile(r"[#\w\u200c]+")


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text or "")]


def matches(query: str, text: str) -> bool:
    """Whether Telegram's search would return a message with ``text`` for ``query``."""
    have = _words(text)
    return all(any(word.startswith(wanted) for word in have) for wanted in _words(query))


class FakeMessageIter:
    """What ``client.iter_messages`` returns: an async iterator that sends requests as it goes."""

    def __init__(self, client, kind: str, chat_id, found: list, limit: int | None, search: str | None):
        self.client = client
        self.kind = kind
        self.chat_id = chat_id
        self.search = search
        self.limit = limit
        self.buffer = None  # Telethon's name: the messages of the page being consumed
        self.total = None
        self._found = found
        self._index = 0
        self._yielded = 0
        self._exhausted = False

    def __aiter__(self):
        return self

    async def _request(self) -> None:
        client = self.client
        client.calls.append((self.kind, self.chat_id, self.search, self.limit))
        client.thresholds_seen.append(client.flood_sleep_threshold)
        await asyncio.sleep(0)  # a real request yields to other tasks
        gate = client.hold.get(self.search)
        if gate is not None:
            await gate.wait()
        if self.kind == "search":
            client._searches += 1
            flood = client.flood_on_search.get(client._searches)
            if flood:
                raise errors.FloodWaitError(request=None, capture=flood)
            if client.raise_on_search is not None:
                raise client.raise_on_search
        if self.chat_id is not None and self.chat_id in client.dead_chats:
            raise errors.ChannelPrivateError(request=None)

    async def __anext__(self):
        if self.buffer is None or self._index >= len(self.buffer):
            if self._exhausted or (self.limit is not None and self._yielded >= self.limit):
                raise StopAsyncIteration
            await self._request()
            if self.buffer is None:
                self.buffer = self._found if self.limit is None else self._found[: self.limit]
                self.total = len(self._found)
            else:
                self.buffer = []  # the follow-up page: nothing more to give
            self._index = 0
            if not self.buffer:
                self._exhausted = True
                raise StopAsyncIteration
        message = self.buffer[self._index]
        self._index += 1
        self._yielded += 1
        return message


def bare_id(peer) -> int | None:
    """The plain id behind whatever was passed as a peer (entity or input peer)."""
    if peer is None:
        return None
    if isinstance(peer, types.InputPeerSelf):
        return 0
    for attr in ("channel_id", "user_id", "chat_id", "id"):
        value = getattr(peer, attr, None)
        if value is not None:
            return int(value)
    raise AssertionError(f"unexpected peer {peer!r}")


class FakeLiveClient:
    """``chats`` maps a plain chat id to ``(entity, [FakeMessage, ...])``. Id 0 is Saved Messages."""

    def __init__(self, chats: dict[int, tuple[object, list[FakeMessage]]] | None = None, *, me=None):
        self.chats = chats or {}
        self.me = me or user(77, "Me", is_self=True)
        self.calls: list[tuple] = []
        self.sent: list[tuple] = []
        self.flood_sleep_threshold = 60
        self.thresholds_seen: list[int] = []
        self.flood_on_search: dict[int, int] = {}   # nth search call (1-based) -> seconds
        self.dead_chats: set[int] = set()            # chat ids that can no longer be opened
        self.raise_on_search: Exception | None = None  # e.g. a revoked session or a dropped connection
        self.hold: dict[str, asyncio.Event] = {}     # search text -> the request waits until this is set
        self.transcribe: dict = {}                   # how TranscribeAudioRequest behaves
        self._handlers: list = []
        self._searches = 0
        for entity, messages in self.chats.values():
            for message in messages:
                if message.chat is None:
                    message.chat = entity

    def calls_of(self, kind: str) -> list[tuple]:
        return [call for call in self.calls if call[0] == kind]

    # ---- history / search ------------------------------------------------------
    def _messages(self, chat_id: int | None) -> list[FakeMessage]:
        if chat_id is None:
            out = [m for _entity, messages in self.chats.values() for m in messages]
        else:
            out = list(self.chats.get(chat_id, (None, []))[1])
        return sorted(out, key=lambda m: (m.date, m.id), reverse=True)

    def iter_messages(self, peer, *, search: str | None = None, limit: int | None = None, offset_date=None,
                      offset_id: int = 0, add_offset: int = 0):
        chat_id = bare_id(peer)
        if offset_id:  # a window around one message, newest first
            by_id = sorted(self._messages(chat_id), key=lambda m: m.id, reverse=True)
            older_from = next((i for i, m in enumerate(by_id) if m.id < offset_id), len(by_id))
            window = by_id[max(0, older_from + add_offset):][:limit]
            return FakeMessageIter(self, "around", chat_id, window, limit, None)
        if chat_id is not None and chat_id in self.dead_chats:
            found = []
        else:
            found = [
                message for message in self._messages(chat_id)
                if (offset_date is None or message.date < offset_date)
                and (search is None or matches(search, message.message))
            ]
        return FakeMessageIter(self, "search" if search is not None else "history", chat_id, found, limit, search)

    async def get_messages(self, peer, *, ids):
        chat_id = bare_id(peer)
        if chat_id in self.dead_chats:
            raise errors.ChannelPrivateError(request=None)
        messages = self._messages(chat_id)
        self.calls.append(("get", chat_id, ids))
        return next((m for m in messages if m.id == ids), None)

    # ---- requests -----------------------------------------------------------------
    def add_event_handler(self, callback, event=None):
        self._handlers.append(callback)

    def remove_event_handler(self, callback, event=None):
        if callback in self._handlers:
            self._handlers.remove(callback)

    async def __call__(self, request):
        self.calls.append(("request", request))
        if isinstance(request, functions.messages.TranscribeAudioRequest):
            spec = self.transcribe
            if spec.get("raise") is not None:
                raise spec["raise"]
            later = spec.get("update")
            if later is not None:
                update = types.UpdateTranscribedAudio(
                    peer=types.PeerUser(1), msg_id=request.msg_id, transcription_id=spec.get("id", 9),
                    text=later, pending=False,
                )
                loop = asyncio.get_running_loop()
                for handler in list(self._handlers):
                    loop.call_later(0.01, lambda h=handler: asyncio.ensure_future(h(update)))
            return types.messages.TranscribedAudio(
                transcription_id=spec.get("id", 9), text=spec.get("text", ""), pending=spec.get("pending"),
                trial_remains_num=spec.get("trial_remains_num"),
                trial_remains_until_date=spec.get("trial_remains_until_date"),
            )
        return None

    async def send_message(self, peer, text, **kwargs):
        self.sent.append((peer, text, kwargs))
        return FakeMessage(id=900 + len(self.sent), text=text)

    async def get_me(self):
        return self.me

    async def get_entity(self, ref):
        """Resolve ``"me"``, ``"@username"`` or a numeric id, as Telethon's get_entity does."""
        self.calls.append(("resolve", ref))
        if ref == "me":
            return self.me
        for entity, _messages in self.chats.values():
            if isinstance(ref, str) and ref.startswith("@") and getattr(entity, "username", None) == ref[1:]:
                return entity
            if isinstance(ref, int) and ref in (entity.id, -entity.id, -(1_000_000_000_000 + entity.id)):
                return entity
        raise ValueError(f"Cannot find any entity corresponding to {ref!r}")

    async def get_dialogs(self, limit=None):
        return []

    # ``async with client:`` as the bot uses it.
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False
