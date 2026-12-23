"""A fake Telethon client for the live-notebook tests. No network, no session.

It answers the handful of calls the live code makes (search, history around a
message, one message by id, the transcription request, sending a message) from
in-memory data, and records every call so a test can count requests.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from telethon import errors, functions, types

from telegram_notebook.live_query import normalize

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
            if chat_id in self.dead_chats:
                raise errors.ChannelPrivateError(request=None)
            out = list(self.chats.get(chat_id, (None, []))[1])
        return sorted(out, key=lambda m: (m.date, m.id), reverse=True)

    def iter_messages(self, peer, *, search: str | None = None, limit: int | None = None, offset_date=None, **_kw):
        chat_id = bare_id(peer)
        self.calls.append(("search" if search is not None else "history", chat_id, search, limit))
        self.thresholds_seen.append(self.flood_sleep_threshold)
        flood = None
        if search is not None:
            self._searches += 1
            flood = self.flood_on_search.get(self._searches)

        async def _gen():
            if flood:
                raise errors.FloodWaitError(request=None, capture=flood)
            words = normalize(search or "").replace("#", "").split()
            count = 0
            for message in self._messages(chat_id):
                if offset_date is not None and message.date >= offset_date:
                    continue
                if words and not all(word in normalize(message.message) for word in words):
                    continue
                yield message
                count += 1
                if limit is not None and count >= limit:
                    return

        return _gen()

    async def get_messages(self, peer, *, ids=None, limit: int | None = None, offset_id: int = 0, add_offset: int = 0):
        chat_id = bare_id(peer)
        messages = self._messages(chat_id)
        if ids is not None:
            self.calls.append(("get", chat_id, ids))
            return next((m for m in messages if m.id == ids), None)
        self.calls.append(("around", chat_id, offset_id, add_offset, limit))
        by_id = sorted(messages, key=lambda m: m.id, reverse=True)
        older_from = next((i for i, m in enumerate(by_id) if m.id < offset_id), len(by_id))
        start = max(0, older_from + add_offset)
        return by_id[start:start + (limit or len(by_id))]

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
