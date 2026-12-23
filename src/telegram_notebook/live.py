"""The live notebook: sources that are pointers, answered by Telegram itself.

A live source is a row saying "this chat belongs to this notebook". Nothing of
the chat is copied. A question is turned into a few short queries, sent to
Telegram's own search through the owner's session, and the results are ranked
here. No embedding, transcription or language model is involved.

Two limits shape this module. Telegram rate-limits search, so one question may
send at most ``max_calls`` requests however many sources there are. And a
search must come back while someone is still waiting for it, so a long
FloodWait ends the search with what it has instead of sleeping through it.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .db import Repository
from .live_query import hashtag, keywords, query_variants, score
from .live_telegram import (
    TELEGRAM_PAGE,
    LiveHit,
    SourceInfo,
    fetch_context,
    message_url,
    native_transcribe,
    recent_messages,
    search_chat,
    search_global,
)

logger = logging.getLogger(__name__)

_MAX_VARIANTS = 6
_GLOBAL_LIMIT = 50
_MIN_CHAT_LIMIT = 10
_AUTO_CONTEXT = 2  # neighbours either side, for conversations
_SYNONYM_WEIGHT = 0.5  # a hit found only through a caller-supplied phrase
_UNEXPLAINED_SCORE = 0.05  # Telegram matched it; our folding cannot see why
_RECENT_FLOOR = 5


def _chat_errors() -> tuple[type[BaseException], ...]:
    """Failures that mean "this one chat cannot be opened", and nothing wider.

    Anything else (a revoked session, a dropped connection, a malformed query)
    is not about the chat and must reach the caller: reporting a dead session
    as "could not open <chat>" would hide the one thing the person has to fix.
    """
    from telethon import errors

    return (
        ValueError,  # a stored peer that can no longer be built
        errors.ChannelPrivateError,
        errors.ChannelInvalidError,
        errors.ChannelBannedError,
        errors.ChannelPublicGroupNaError,
        errors.ChatIdInvalidError,
        errors.ChatForbiddenError,
        errors.ChatAdminRequiredError,
        errors.PeerIdInvalidError,
        errors.UserIdInvalidError,
        errors.UserBannedInChannelError,
        errors.InputUserDeactivatedError,
        errors.UsernameInvalidError,
        errors.UsernameNotOccupiedError,
    )


@dataclass(slots=True)
class LiveResult:
    hits: list[LiveHit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _parse(date: str | None) -> datetime | None:
    if not date:
        return None
    try:
        when = datetime.fromisoformat(date)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _age_days(date: str | None, now: datetime) -> float | None:
    when = _parse(date)
    return None if when is None else max(0.0, (now - when).total_seconds() / 86400)


def _within(date: str | None, since: datetime | None, until: datetime | None) -> bool:
    """Whether a stored date falls in the asked-for window. An unknown date only fits an open window."""
    if since is None and until is None:
        return True
    when = _parse(date)
    if when is None:
        return False
    return (since is None or when >= since) and (until is None or when < until)


class LiveNotebook:
    def __init__(
        self,
        repository: Repository,
        *,
        max_calls: int = 24,
        cache_seconds: int = 120,
        floodwait_seconds: int = 15,
        concurrency: int = 3,
        global_above: int = 12,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.repository = repository
        self.max_calls = max(1, max_calls)
        self.cache_seconds = cache_seconds
        self.floodwait_seconds = floodwait_seconds
        self.concurrency = max(1, concurrency)
        self.global_above = global_above
        self._clock = clock
        self._now = now
        self._cache: dict[tuple, tuple[float, list[LiveHit]]] = {}
        # id(client) -> (live calls in progress, the client's own threshold)
        self._flood_scopes: dict[int, tuple[int, int]] = {}

    def forget(self, *, owner_id: int) -> None:
        """Drop an owner's cached searches, after something of theirs changed in Telegram."""
        for key in [key for key in self._cache if key[0] == owner_id]:
            del self._cache[key]

    # ---- sources ------------------------------------------------------------

    def add_source(self, *, owner_id: int, entity: Any) -> SourceInfo:
        info = SourceInfo.from_entity(entity)
        self.repository.add_live_source(
            owner_id=owner_id, chat_id=info.chat_id, ref=info.ref, title=info.title, username=info.username,
            kind=info.kind, peer_type=info.peer_type, bare_id=info.bare_id, access_hash=info.access_hash,
            joined=info.joined, added_at=self._now().isoformat(),
        )
        return info

    def list_sources(self, *, owner_id: int) -> list[SourceInfo]:
        return [SourceInfo.from_row(row) for row in self.repository.list_live_sources(owner_id=owner_id)]

    def find_source(self, *, owner_id: int, chat_id: int) -> SourceInfo | None:
        return next((s for s in self.list_sources(owner_id=owner_id) if s.chat_id == chat_id), None)

    def remove_source(self, *, owner_id: int, chat_id: int) -> bool:
        return self.repository.remove_live_source(owner_id=owner_id, chat_id=chat_id)

    def match_source(self, *, owner_id: int, name: str) -> SourceInfo | None:
        """Find a live source by any name a person would use for it, without asking Telegram.

        Removing a source must work for a chat the account can no longer open,
        which is exactly when resolving its name would fail.
        """
        key = (name or "").strip().lower()
        if not key:
            return None
        for source in self.list_sources(owner_id=owner_id):
            names = {source.ref.lower(), str(source.chat_id), str(source.bare_id), (source.title or "").lower()}
            if source.username:
                username = source.username.lower()
                names |= {username, f"@{username}", f"t.me/{username}", f"https://t.me/{username}"}
            if source.peer_type == "self":
                names |= {"me", "self", "saved", "saved messages"}
            if key in names:
                return source
        return None

    def _searchable_sources(self, owner_id: int) -> list[SourceInfo]:
        """The owner's live sources, minus chats that are also indexed.

        A chat present in both would be found twice; the index already holds
        it, so the live fan-out leaves it alone.
        """
        indexed = {int(c["telegram_id"]) for c in self.repository.list_channels(owner_id=owner_id) if c.get("telegram_id")}
        return [s for s in self.list_sources(owner_id=owner_id) if s.bare_id not in indexed]

    # ---- Telegram requests ----------------------------------------------------------

    @contextlib.contextmanager
    def _short_floodwait(self, client: Any):
        """Make Telethon give up on long FloodWaits for the duration of one live call.

        Telethon sleeps through any wait up to ``flood_sleep_threshold`` (60 s by
        default) without telling the caller. Lowering it keeps short waits
        invisible and lets long ones surface, so the search can stop and return.

        The client is shared, and tool calls overlap. The client's own value is
        remembered once, by the first call in, and put back by the last call
        out; a call that restored what it found on entry would leave the
        lowered value behind for good. A client already set lower is left alone.
        """
        current = getattr(client, "flood_sleep_threshold", None)
        if current is None:
            yield
            return
        key = id(client)
        depth, original = self._flood_scopes.get(key, (0, current))
        self._flood_scopes[key] = (depth + 1, original)
        client.flood_sleep_threshold = min(original, self.floodwait_seconds)
        try:
            yield
        finally:
            depth, original = self._flood_scopes[key]
            if depth <= 1:
                del self._flood_scopes[key]
                client.flood_sleep_threshold = original
            else:
                self._flood_scopes[key] = (depth - 1, original)

    async def _cached(self, key: tuple, fetch: Callable[[], Any]) -> list[LiveHit]:
        entry = self._cache.get(key)
        if entry is not None and entry[0] > self._clock():
            hits = entry[1]
        else:
            hits = await fetch()
            if self.cache_seconds > 0:
                self._cache[key] = (self._clock() + self.cache_seconds, hits)
                for stale in [k for k, (expires, _hits) in self._cache.items() if expires <= self._clock()]:
                    del self._cache[stale]
        # Ranking writes on a hit (matched, score, context); the cache keeps clean copies.
        return [dataclasses.replace(hit, matched=[], context=[], score=0.0) for hit in hits]

    async def _fan_out(
        self,
        client: Any,
        owner_id: int,
        requests: list[tuple[SourceInfo | None, str]],
        *,
        limit: int,
        since: datetime | None,
        until: datetime | None,
        warnings: list[str],
    ) -> list[tuple[str, list[LiveHit]]]:
        from telethon.errors import FloodWaitError

        gate = asyncio.Semaphore(self.concurrency)
        chat_errors = _chat_errors()
        unreachable: set[int] = set()
        state: dict[str, Any] = {"flooded": False, "fatal": None}
        results: list[tuple[str, list[LiveHit]]] = []

        async def one(source: SourceInfo | None, variant: str) -> None:
            async with gate:
                if state["flooded"] or state["fatal"] or (source is not None and source.chat_id in unreachable):
                    return
                key = (owner_id, source.chat_id if source else 0, variant, limit, since, until)
                try:
                    if source is None:
                        hits = await self._cached(key, lambda: search_global(client, variant, limit=limit, since=since, until=until))
                    else:
                        hits = await self._cached(key, lambda: search_chat(client, source, variant, limit=limit, since=since, until=until))
                except FloodWaitError as exc:
                    if not state["flooded"]:
                        state["flooded"] = True
                        warnings.append(f"Telegram asked to wait {exc.seconds}s; results are partial.")
                    return
                except chat_errors as exc:  # a chat that was left, renamed or made private
                    if source is None:
                        state["fatal"] = state["fatal"] or exc
                    elif source.chat_id not in unreachable:
                        unreachable.add(source.chat_id)
                        warnings.append(f"Could not open {source.title or source.ref}; skipped ({type(exc).__name__}).")
                    return
                except Exception as exc:  # not about one chat: stop asking and let the caller see it
                    state["fatal"] = state["fatal"] or exc
                    return
                results.append((variant, hits))

        with self._short_floodwait(client):
            await asyncio.gather(*(one(source, variant) for source, variant in requests))
        if state["fatal"] is not None:
            raise state["fatal"]
        return results

    # ---- search ----------------------------------------------------------------------

    async def search(
        self,
        client: Any,
        *,
        owner_id: int,
        query: str,
        extra: list[str] | None = None,
        sources: list[SourceInfo] | None = None,
        scope: str = "notebook",
        tag: str | None = None,
        top_k: int = 8,
        since: datetime | None = None,
        until: datetime | None = None,
        context: int | None = 0,
    ) -> LiveResult:
        """Search Telegram for ``query``.

        ``sources`` restricts the search to those chats (which need not be in
        the notebook). Without it, ``scope="notebook"`` covers the owner's live
        sources and ``scope="all_chats"`` every chat of the account.
        ``context`` is how many neighbouring messages to attach either side of
        each returned hit; ``None`` picks 2 for conversations and 0 for
        broadcast channels, where the neighbours are unrelated posts.
        """
        result = LiveResult()
        variants = query_variants(query, extra=extra, tag=tag, max_variants=_MAX_VARIANTS)
        if not variants:
            result.warnings.append("Nothing to search for: the question has no searchable words.")
            return result

        everywhere = scope == "all_chats" and sources is None
        allowed: set[int] | None = None
        targets: list[SourceInfo] = []
        if not everywhere:
            targets = list(sources) if sources is not None else self._searchable_sources(owner_id)
            if not targets:
                result.warnings.append("This notebook has no live sources to search.")
                return result
            if sources is None and len(targets) > self.global_above:
                # Too many chats to ask one by one within the budget: ask once
                # for the whole account and keep what belongs to the notebook.
                everywhere = True
                allowed = {s.chat_id for s in targets}
                result.warnings.append(
                    f"This notebook has {len(targets)} live sources, so Telegram was asked once per query for the "
                    f"whole account (its newest {_GLOBAL_LIMIT} matches) instead of chat by chat. Matches in your "
                    "sources can be missing; name one source to search it fully."
                )
                unseen = [s.title or s.ref for s in targets if not s.joined]
                if unseen:
                    result.warnings.append(
                        "Not covered, because the account is not a member and account-wide search "
                        "cannot see them: " + ", ".join(unseen)
                    )

        if everywhere:
            requests: list[tuple[SourceInfo | None, str]] = [(None, v) for v in variants[: self.max_calls]]
            limit = _GLOBAL_LIMIT
        else:
            used = variants[: max(1, self.max_calls // len(targets))]
            requests = [(source, variant) for variant in used for source in targets][: self.max_calls]
            limit = min(TELEGRAM_PAGE, max(_MIN_CHAT_LIMIT, top_k * 2))

        batches = await self._fan_out(client, owner_id, requests, limit=limit, since=since, until=until, warnings=result.warnings)

        merged: dict[tuple[int, int], LiveHit] = {}
        for variant, hits in batches:
            for hit in hits:
                if allowed is not None and hit.chat_id not in allowed:
                    continue
                kept = merged.setdefault((hit.chat_id, hit.message_id), hit)
                if variant not in kept.matched:
                    kept.matched.append(variant)

        terms = keywords(query) or ([hashtag(tag)] if tag else [])
        # Account-wide search has no target list: label transcript hits from
        # the stored sources and do not restrict them to particular chats.
        known = {s.chat_id: s for s in (targets or self.list_sources(owner_id=owner_id))}
        self._merge_transcripts(
            owner_id, merged, terms, known, {s.chat_id for s in targets} if targets else None, since=since, until=until
        )

        phrase = " ".join(terms)
        now = self._now()
        for hit in merged.values():
            hit.score = self._score(hit, terms, phrase, now)
        ranked = sorted(merged.values(), key=lambda h: (h.score, h.date or ""), reverse=True)[: max(1, top_k)]

        with self._short_floodwait(client):
            for hit in ranked:
                await self._attach_context(client, hit, context)
        result.hits = ranked
        return result

    @staticmethod
    def _score(hit: LiveHit, terms: list[str], phrase: str, now: datetime) -> float:
        age = _age_days(hit.date, now)
        direct = score(hit.text, terms=terms, phrase=phrase, matched=len(hit.matched), age_days=age)
        if direct > 0:
            return direct
        # Found only through a phrase the caller added (a synonym): keep it,
        # below anything that matches the question's own words.
        via = score(hit.text, terms=keywords(" ".join(hit.matched)), phrase="", matched=1, age_days=age)
        return _SYNONYM_WEIGHT * via if via > 0 else _UNEXPLAINED_SCORE

    def _merge_transcripts(
        self,
        owner_id: int,
        merged: dict[tuple[int, int], LiveHit],
        terms: list[str],
        by_chat: dict[int, SourceInfo],
        chat_ids: set[int] | None,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> None:
        """Add voice messages whose stored transcript matches: Telegram's search cannot hear audio."""
        rows = self.repository.search_native_transcripts(
            owner_id=owner_id, terms=terms, chat_ids=sorted(chat_ids) if chat_ids is not None else None
        )
        for row in rows:
            key = (row["chat_id"], row["message_id"])
            existing = merged.get(key)
            if existing is not None:
                if not existing.text:
                    existing.text = row["text"] or ""
                continue
            if not _within(row.get("message_date"), since, until):
                continue
            source = by_chat.get(row["chat_id"])
            merged[key] = LiveHit(
                chat_id=row["chat_id"],
                message_id=row["message_id"],
                date=row.get("message_date"),
                text=row["text"] or "",
                sender=None,
                source_title=source.title if source else None,
                source_username=source.username if source else None,
                url=message_url(source, row["message_id"]) if source else None,
                media_kind="voice",
                matched=["transcript"],
                source_info=source,
            )

    async def _attach_context(self, client: Any, hit: LiveHit, context: int | None) -> None:
        source = hit.source_info
        if source is None:
            return
        size = context if context is not None else (0 if source.kind == "channel" else _AUTO_CONTEXT)
        if size <= 0:
            return
        try:
            hit.context = await fetch_context(client, source, hit.message_id, before=size, after=size)
        except Exception:  # context is a nicety; the hit stands without it
            logger.debug("Could not fetch context for %s/%s", hit.chat_id, hit.message_id, exc_info=True)

    # ---- recent material (for summaries) --------------------------------------------------

    async def recent(
        self,
        client: Any,
        *,
        owner_id: int,
        sources: list[SourceInfo] | None = None,
        limit: int = 60,
    ) -> LiveResult:
        """The newest messages of the live sources, newest first, ``limit`` in total.

        The total is split evenly with a floor of five per source; sources the
        total cannot feed are left out and named in a warning.
        """
        from telethon.errors import FloodWaitError

        result = LiveResult()
        targets = list(sources) if sources is not None else self.list_sources(owner_id=owner_id)
        if not targets:
            result.warnings.append("This notebook has no live sources to read.")
            return result
        usable = targets[: max(1, limit // _RECENT_FLOOR)]
        left_out = targets[len(usable):]
        if left_out:
            result.warnings.append("Left out to stay within the limit: " + ", ".join(s.title or s.ref for s in left_out))
        per_source = max(_RECENT_FLOOR, limit // len(usable))
        hits: list[LiveHit] = []
        with self._short_floodwait(client):
            for source in usable:
                try:
                    hits.extend(await recent_messages(client, source, limit=per_source))
                except FloodWaitError as exc:
                    result.warnings.append(f"Telegram asked to wait {exc.seconds}s; results are partial.")
                    break
                except _chat_errors() as exc:
                    result.warnings.append(f"Could not open {source.title or source.ref}; skipped ({type(exc).__name__}).")
        result.hits = sorted(hits, key=lambda h: h.date or "", reverse=True)[:limit]
        return result

    # ---- Telegram's own transcription -------------------------------------------------------

    async def transcribe(
        self,
        client: Any,
        *,
        owner_id: int,
        source: SourceInfo,
        message_id: int,
        wait_seconds: float = 20.0,
    ) -> dict[str, Any]:
        """Transcribe a voice message with Telegram, once: a finished transcript is kept."""
        stored = self.repository.get_native_transcript(owner_id=owner_id, chat_id=source.chat_id, message_id=message_id)
        if stored is not None:
            return {"status": "done", "text": stored, "message_date": None, "trial_remains_num": None,
                    "trial_remains_until_date": None, "error": None, "cached": True}
        out = await native_transcribe(client, source, message_id, wait_seconds=wait_seconds)
        if out["status"] == "done":
            self.repository.save_native_transcript(
                owner_id=owner_id, chat_id=source.chat_id, message_id=message_id, text=out["text"] or "",
                message_date=out.get("message_date"), created_at=self._now().isoformat(),
            )
        out["cached"] = False
        return out
