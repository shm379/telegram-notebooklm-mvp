"""Everything the live notebook asks of Telegram itself.

Telegram already stores the messages, searches them and transcribes voice
notes. These functions are thin adapters over those three things. The Telethon
client is always passed in, so nothing here opens a connection and tests run
against a fake.

A chat is described by a ``SourceInfo``. It carries enough to open the chat
without asking Telegram to look it up again (the peer type, id and access
hash), because resolving a username is one of the most tightly rate-limited
calls there is and a cold client would otherwise spend one per source on every
question.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .models import SearchResult

SAVED_MESSAGES_TITLE = "Saved Messages"
_CHANNEL_ID_OFFSET = 1_000_000_000_000


def _display_name(entity: Any) -> str | None:
    if entity is None:
        return None
    name = " ".join(part for part in (getattr(entity, "first_name", None), getattr(entity, "last_name", None)) if part)
    return name or getattr(entity, "title", None) or getattr(entity, "username", None) or None


@dataclass(slots=True)
class SourceInfo:
    """One chat, described well enough to open it and to label what comes out of it."""

    chat_id: int  # Telegram's marked id: -100… for channels, negative for groups
    title: str | None
    username: str | None
    kind: str  # user | bot | group | supergroup | channel
    bare_id: int
    peer_type: str  # user | chat | channel | self
    access_hash: int | None = None
    joined: bool = True
    ref: str = ""
    entity: Any = None  # the resolved entity, when the caller has one; never stored

    @classmethod
    def from_entity(cls, entity: Any) -> SourceInfo:
        bare = int(entity.id)
        username = getattr(entity, "username", None)
        access_hash = getattr(entity, "access_hash", None)
        if getattr(entity, "is_self", False):
            return cls(chat_id=bare, title=SAVED_MESSAGES_TITLE, username=None, kind="user", bare_id=bare,
                       peer_type="self", access_hash=access_hash, ref="me", entity=entity)
        if hasattr(entity, "first_name"):
            chat_id, peer_type = bare, "user"
            kind = "bot" if getattr(entity, "bot", False) else "user"
        elif hasattr(entity, "broadcast") or hasattr(entity, "megagroup"):
            chat_id, peer_type = -(_CHANNEL_ID_OFFSET + bare), "channel"
            kind = "supergroup" if getattr(entity, "megagroup", False) else "channel"
        else:
            chat_id, peer_type, kind = -bare, "chat", "group"
        return cls(
            chat_id=chat_id,
            title=_display_name(entity) or str(chat_id),
            username=username,
            kind=kind,
            bare_id=bare,
            peer_type=peer_type,
            access_hash=access_hash,
            joined=not getattr(entity, "left", False),
            ref=f"@{username}" if username else str(chat_id),
            entity=entity,
        )

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> SourceInfo:
        return cls(
            chat_id=int(row["chat_id"]),
            title=row.get("title"),
            username=row.get("username"),
            kind=row.get("kind") or "channel",
            bare_id=int(row["bare_id"]),
            peer_type=row.get("peer_type") or "channel",
            access_hash=row.get("access_hash"),
            joined=bool(row.get("joined", 1)),
            ref=row.get("ref") or str(row["chat_id"]),
        )

    def peer(self) -> Any:
        """What to hand Telethon to address this chat, without a lookup request."""
        from telethon import types

        if self.peer_type == "self":
            return types.InputPeerSelf()
        if self.entity is not None:
            return self.entity
        if self.peer_type == "chat":
            return types.InputPeerChat(self.bare_id)
        if self.access_hash is None:
            raise ValueError(f"{self.title or self.ref} can no longer be opened; add it to the notebook again.")
        if self.peer_type == "user":
            return types.InputPeerUser(self.bare_id, self.access_hash)
        return types.InputPeerChannel(self.bare_id, self.access_hash)

    def to_dict(self) -> dict[str, Any]:
        return {"chat_id": self.chat_id, "title": self.title, "username": self.username, "kind": self.kind,
                "ref": self.ref, "joined": self.joined}


@dataclass(slots=True)
class LiveHit:
    """One message found in Telegram, with where it is."""

    chat_id: int
    message_id: int
    date: str | None
    text: str
    sender: str | None
    source_title: str | None
    source_username: str | None
    url: str | None
    media_kind: str | None
    matched: list[str] = field(default_factory=list)
    score: float = 0.0
    context: list[dict[str, Any]] = field(default_factory=list)
    source_info: SourceInfo | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "origin": "telegram_live",
            "score": round(self.score, 3),
            "source": {"title": self.source_title, "chat_id": self.chat_id, "username": self.source_username},
            "chat_id": self.chat_id,
            "message_id": self.message_id,
            "date": self.date,
            "sender": self.sender,
            "url": self.url,
            "text": self.text,
            "media_kind": self.media_kind,
            "matched": list(self.matched),
        }
        if self.context:
            out["context"] = list(self.context)
        return out

    def to_search_result(self, *, with_context: bool = False) -> SearchResult:
        """The hit in the shape indexed results have, so answer generation and citations are shared.

        ``with_context`` appends the neighbouring messages to the text. A model
        asked "did they buy the house?" needs the reply, not only the question
        that matched.
        """
        channel_url = f"https://t.me/{self.source_username}" if self.source_username else f"telegram://chat/{self.chat_id}"
        text = self.text
        if with_context and self.context:
            nearby = "\n".join(f"{c.get('sender') or '?'}: {c['text']}" for c in self.context)
            text = f"{text}\n(nearby messages)\n{nearby}"
        return SearchResult(
            score=self.score,
            channel_title=self.source_title,
            channel_url=channel_url,
            message_url=self.url,
            media_kind=self.media_kind or "text",
            file_name=None,
            chunk_text=text,
            caption=None,
        )


def _plain(value: Any) -> str:
    """Poll text is a plain string in old layers and a text-with-entities object in new ones."""
    return str(getattr(value, "text", value) or "").strip()


def message_text(message: Any) -> str:
    """The text Telegram already holds for a message: body, file name, link preview, poll."""
    parts: list[str] = [(getattr(message, "message", None) or "").strip()]
    file = getattr(message, "file", None)
    if file is not None:
        parts.append((getattr(file, "name", None) or "").strip())
    preview = getattr(message, "web_preview", None)
    if preview is not None:
        parts.append((getattr(preview, "title", None) or "").strip())
        parts.append((getattr(preview, "description", None) or "").strip())
    poll = getattr(getattr(message, "poll", None), "poll", None)
    if poll is not None:
        parts.append(_plain(getattr(poll, "question", "")))
        parts.extend(_plain(getattr(answer, "text", "")) for answer in getattr(poll, "answers", None) or [])
    seen: list[str] = []
    for part in parts:
        if part and part not in seen:
            seen.append(part)
    return "\n".join(seen)


_MEDIA_ATTRS = (
    ("voice", "voice"), ("video_note", "video_note"), ("photo", "photo"), ("video", "video"),
    ("audio", "audio"), ("poll", "poll"), ("document", "document"), ("web_preview", "webpage"),
)


def media_kind(message: Any) -> str | None:
    for attr, kind in _MEDIA_ATTRS:
        if getattr(message, attr, None) is not None:
            return kind
    return None


def message_url(source: SourceInfo, message_id: int) -> str | None:
    """A link to one message, where Telegram has links (channels and supergroups only)."""
    if source.peer_type != "channel":
        return None
    if source.username:
        return f"https://t.me/{source.username}/{message_id}"
    return f"https://t.me/c/{source.bare_id}/{message_id}"


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _sender_name(message: Any) -> str | None:
    return _display_name(getattr(message, "sender", None)) or getattr(message, "post_author", None) or None


def hit_from_message(message: Any, source: SourceInfo) -> LiveHit:
    return LiveHit(
        chat_id=source.chat_id,
        message_id=int(message.id),
        date=_iso(getattr(message, "date", None)),
        text=message_text(message),
        sender=_sender_name(message),
        source_title=source.title,
        source_username=source.username,
        url=message_url(source, int(message.id)),
        media_kind=media_kind(message),
        source_info=source,
    )


TELEGRAM_PAGE = 100  # the most messages Telegram returns for one request


async def _first_page(iterator: Any) -> list[Any]:
    """The messages of the first response only, so that one call is one request.

    Telethon's iterator cannot tell a short page from a channel apart from a
    page with messages withheld, so it asks again whenever it got fewer than
    it wanted. For a search that is a second request for nothing, which would
    silently double the request budget. ``buffer`` is the page the iterator is
    handing out; stopping when it is used up stops before the next request.
    """
    out: list[Any] = []
    async for message in iterator:
        out.append(message)
        page = getattr(iterator, "buffer", None)
        if page is not None and len(out) >= len(page):
            break
    return out


def _in_window(message: Any, since: datetime | None) -> bool:
    date = getattr(message, "date", None)
    return since is None or date is None or date >= since


async def search_chat(
    client: Any,
    source: SourceInfo,
    q: str,
    *,
    limit: int = 20,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[LiveHit]:
    """Telegram's own search inside one chat. One request; at most a page of results."""
    page = await _first_page(
        client.iter_messages(source.peer(), search=q, limit=min(limit, TELEGRAM_PAGE), offset_date=until)
    )
    return [hit_from_message(m, source) for m in page if m is not None and _in_window(m, since)]


async def search_global(
    client: Any,
    q: str,
    *,
    limit: int = 50,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[LiveHit]:
    """Telegram's own search across every chat of the account. One request."""
    page = await _first_page(
        client.iter_messages(None, search=q, limit=min(limit, TELEGRAM_PAGE), offset_date=until)
    )
    hits: list[LiveHit] = []
    for message in page:
        chat = getattr(message, "chat", None) if message is not None else None
        if chat is None or not _in_window(message, since):
            continue
        hits.append(hit_from_message(message, SourceInfo.from_entity(chat)))
    return hits


async def fetch_context(
    client: Any,
    source: SourceInfo,
    message_id: int,
    *,
    before: int = 2,
    after: int = 2,
) -> list[dict[str, Any]]:
    """The messages just before and after one message, oldest first, without the message itself."""
    window = await _first_page(client.iter_messages(
        source.peer(), limit=before + after + 1, offset_id=message_id, add_offset=-(after + 1)
    ))
    out = []
    for message in sorted((m for m in window if m is not None), key=lambda m: m.id):
        text = message_text(message)
        if message.id == message_id or not text:
            continue
        out.append({"id": int(message.id), "date": _iso(getattr(message, "date", None)),
                    "sender": _sender_name(message), "text": text})
    return out


async def recent_messages(client: Any, source: SourceInfo, *, limit: int = 60) -> list[LiveHit]:
    """The newest messages of a chat that have any text, newest first.

    Up to a page this is one request; a larger ``limit`` pages through history.
    """
    iterator = client.iter_messages(source.peer(), limit=limit)
    if limit <= TELEGRAM_PAGE:
        messages = await _first_page(iterator)
    else:
        messages = [message async for message in iterator]
    return [hit_from_message(m, source) for m in messages if m is not None and message_text(m)]


def _transcript(
    status: str, *, message: Any = None, text: str | None = None, result: Any = None, error: str | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "text": text,
        "message_date": _iso(getattr(message, "date", None)),
        "trial_remains_num": getattr(result, "trial_remains_num", None),
        "trial_remains_until_date": _iso(getattr(result, "trial_remains_until_date", None)),
        "error": error,
    }


async def native_transcribe(
    client: Any,
    source: SourceInfo,
    message_id: int,
    *,
    wait_seconds: float = 20.0,
) -> dict[str, Any]:
    """Turn a voice message or video note into text with Telegram's own transcription.

    Never raises for the outcomes a caller has to explain to a person: the
    message is gone, it is not a voice message, the account's quota is used up,
    Telegram could not transcribe it, or it is still working. A long recording
    comes back ``pending`` and finishes through an update, which is waited for
    up to ``wait_seconds``.
    """
    from telethon import errors, events, functions, types

    peer = source.peer()
    message = await client.get_messages(peer, ids=message_id)
    if message is None:
        return _transcript("not_found")
    if getattr(message, "voice", None) is None and getattr(message, "video_note", None) is None:
        return _transcript("not_voice", message=message)

    updates: dict[int, Any] = {}
    arrived = asyncio.Event()

    async def on_update(update: Any) -> None:
        updates[update.transcription_id] = update
        arrived.set()

    # Listen before asking: the final text can arrive before the reply is read.
    event = events.Raw(types.UpdateTranscribedAudio)
    client.add_event_handler(on_update, event)
    try:
        try:
            result = await client(functions.messages.TranscribeAudioRequest(peer=peer, msg_id=message_id))
        except errors.PremiumAccountRequiredError:
            return _transcript("premium_required", message=message)
        except errors.RPCError as exc:
            return _transcript("failed", message=message, error=getattr(exc, "message", None) or type(exc).__name__)

        text, pending = result.text, bool(result.pending)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        while pending:
            update = updates.get(result.transcription_id)
            if update is not None:
                text, pending = update.text or text, bool(update.pending)
                if not pending:
                    break
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            arrived.clear()
            if updates.get(result.transcription_id) is not update:
                continue  # one landed between the read and the clear
            try:
                await asyncio.wait_for(arrived.wait(), remaining)
            except TimeoutError:
                break
        return _transcript("pending" if pending else "done", message=message, text=text, result=result)
    finally:
        client.remove_event_handler(on_update, event)
