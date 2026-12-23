"""Bridge to the NotebookLM-style archive engine (package ``telegram_notebook``).

The archive is keyed by the Telegram user id (``owner_id``), exactly as the
Telegram bot in that package keys it, so a person who connects here and a person
who talks to the bot share one archive. Heavy work (downloads, transcription,
embeddings) runs off the event loop: imports go through the package's JobWorker
thread with a dedicated Telethon connection built from the user's stored
session, and search/LLM calls are pushed to worker threads.

A notebook has two kinds of source. A *live* source is only a pointer to a
chat: it is read from Telegram at question time through Telegram's own search,
nothing is copied, and no AI service is called. An *indexed* source is imported
and embedded by the pipeline above. Live is the default because it costs
nothing to keep; indexing is opt-in for chats that need semantic search.
"""
import asyncio
import contextlib
import dataclasses
import logging
import os
import re
from datetime import datetime, timezone
from typing import Annotated, Optional

from pydantic import Field

from . import config


def _bridge_env() -> None:
    """Map this server's config onto the environment names the notebook package reads."""
    pairs = {
        "TELEGRAM_API_ID": str(config.TG_API_ID) if config.TG_API_ID else "",
        "TELEGRAM_API_HASH": config.TG_API_HASH,
        "DATA_DIR": str(config.DATA_DIR),
        "DB_PATH": str(config.DB_PATH),
        "MEDIA_DIR": str(config.DATA_DIR / "media"),
        "SECRETS_KEY": config.APP_SECRET_KEY,
        "APP_NAME": config.APP_NAME,
    }
    for k, v in pairs.items():
        if v and not os.environ.get(k):
            os.environ[k] = v


_bridge_env()

from telegram_notebook import citations  # noqa: E402
from telegram_notebook.clustering import build_topics, label_cluster  # noqa: E402
from telegram_notebook.config import get_settings, model_for, provider_credentials  # noqa: E402
from telegram_notebook.db import Repository, connect  # noqa: E402
from telegram_notebook.embeddings import EmbeddingService  # noqa: E402
from telegram_notebook.export import build_markdown_export  # noqa: E402
from telegram_notebook.extraction import ExtractionService  # noqa: E402
from telegram_notebook.jobs import JobWorker  # noqa: E402
from telegram_notebook.live import LiveNotebook  # noqa: E402
from telegram_notebook.live_query import hashtag  # noqa: E402
from telegram_notebook.live_telegram import SourceInfo  # noqa: E402
from telegram_notebook.llm import generate_text  # noqa: E402
from telegram_notebook.pipeline import FORWARDED_INBOX_URL, IngestionPipeline  # noqa: E402
from telegram_notebook.recent import recent_rows  # noqa: E402
from telegram_notebook.search import SearchService  # noqa: E402
from telegram_notebook.timeline import build_timeline  # noqa: E402
from telegram_notebook.transcription import TranscriptionService  # noqa: E402

from .db import Database, get_db  # noqa: E402
from .tg import ClientPool, chat_id_of, guarded, parse_datetime, resolve  # noqa: E402

log = logging.getLogger("telegram_mcp.notebook")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Notebook:
    def __init__(self, db: Optional[Database] = None, pool: Optional[ClientPool] = None,
                 repository: Optional[Repository] = None):
        self._db = db
        self.pool = pool
        self.settings = get_settings()
        self.repo = repository or Repository(connect(self.settings.db_path))
        self.repo.init()
        self.worker = JobWorker(self.repo, self._run_job)
        # Sources that are read from Telegram at question time (nothing copied).
        self.live = LiveNotebook(
            self.repo,
            max_calls=self.settings.live_max_calls,
            cache_seconds=self.settings.live_cache_seconds,
            floodwait_seconds=self.settings.live_floodwait_seconds,
        )
        self._started = False

    @property
    def db(self) -> Database:
        return self._db or get_db()

    # ---- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        # One import worker per database. A worker requeues every job it finds
        # "running" when it starts, so a second process on the same database
        # restarts the first one's import and it runs (and is paid for) twice.
        # Set NOTEBOOK_JOB_WORKER=0 here when the bot shares this database: it
        # already runs a worker, and picks up jobs queued from this server.
        if config._bool("NOTEBOOK_JOB_WORKER", True):
            self.worker.start()

    def stop(self) -> None:
        if self._started and self.worker.is_alive():
            self.worker.stop()

    # ---- identity -----------------------------------------------------------
    def owner_id(self, user_id: int) -> int:
        u = self.db.get_user(user_id)
        if not u:
            raise ValueError("Account not connected.")
        return int(u["tg_user_id"])

    def bot_user(self, owner_id: int) -> Optional[dict]:
        return self.repo.get_bot_user(bot_user_id=owner_id)

    def sync_login(self, me, phone: str, session: str, api_id: Optional[int], api_hash: Optional[str]) -> None:
        """Mirror a web login into the notebook's bot_users table so bot commands work too."""
        try:
            self.repo.upsert_bot_user(bot_user_id=me.id, chat_id=me.id, username=me.username, first_name=me.first_name)
            custom = api_id and api_id != self.settings.telegram_api_id
            self.repo.save_bot_user_session(
                bot_user_id=me.id, phone=phone, api_id=api_id if custom else None,
                api_hash=api_hash if custom else None, session_string=session, connected_at=_now(),
            )
        except Exception:
            log.exception("sync_login failed for %s", getattr(me, "id", "?"))

    def sync_logout(self, tg_user_id: int) -> None:
        with contextlib.suppress(Exception):
            self.repo.disconnect_bot_user(bot_user_id=tg_user_id)

    def _session_for(self, owner_id: int) -> tuple[str, Optional[int], Optional[str]]:
        u = self.db.get_user_by_tg_id(owner_id)
        if u and u.get("session_ok"):
            s, api_id, api_hash = self.db.user_session(u["id"])
            return s, api_id, api_hash
        bu = self.bot_user(owner_id)
        if bu and bu.get("session_string"):
            return bu["session_string"], bu.get("api_id"), bu.get("api_hash")
        raise ValueError("No Telegram session for this account. Reconnect first.")

    # ---- per-user services ----------------------------------------------------
    def _key(self, user: Optional[dict], provider: str) -> Optional[str]:
        if provider == "nabugate":
            # Deliberately not per-user: the gateway token is the project's, and
            # spend is attributed to the project rather than to whoever asked.
            return self.settings.nabugate_api_key
        if provider == "gemini":
            return (user or {}).get("gemini_api_key") or self.settings.gemini_api_key
        if provider == "openai":
            return (user or {}).get("openai_api_key") or self.settings.openai_api_key
        return None

    def embeddings(self, user: Optional[dict]) -> EmbeddingService:
        s = self.settings
        # base_url follows the provider: the gateway URL for nabugate, Ollama's
        # for ollama, nothing for the cloud vendors. Passing Ollama's URL to the
        # OpenAI client for a gateway call is how requests went to localhost.
        _, base = provider_credentials(s, s.embedding_provider)
        return EmbeddingService(provider=s.embedding_provider, api_key=self._key(user, s.embedding_provider),
                                model=model_for(s, s.embedding_provider, "embedding"), base_url=base)

    def transcription(self, user: Optional[dict]) -> TranscriptionService:
        s = self.settings
        _, base = provider_credentials(s, s.transcription_provider)
        return TranscriptionService(provider=s.transcription_provider,
                                    api_key=self._key(user, s.transcription_provider),
                                    model=model_for(s, s.transcription_provider, "transcription"),
                                    base_url=base)

    def extraction(self, user: Optional[dict]) -> Optional[ExtractionService]:
        key = self._key(user, "gemini")
        if not key:
            return None
        return ExtractionService(provider="gemini", api_key=key, model="gemini-2.5-flash-lite")

    def search(self, user: Optional[dict]) -> SearchService:
        return SearchService(self.repo, self.embeddings(user))

    def llm_kwargs(self, user: Optional[dict]) -> dict:
        s = self.settings
        provider = (s.llm_provider or "ollama").lower()
        _, base = provider_credentials(s, provider)
        return {"provider": provider, "model": model_for(s, provider, "llm"), "base_url": base,
                "api_key": self._key(user, provider), "project_id": s.vertex_project_id,
                "region": s.vertex_region or "us-central1"}

    def llm_available(self, user: Optional[dict]) -> bool:
        provider = (self.settings.llm_provider or "ollama").lower()
        return provider in ("ollama", "local") or bool(self._key(user, provider))

    def pipeline(self, user: Optional[dict]) -> IngestionPipeline:
        return IngestionPipeline(settings=self.settings, repository=self.repo, transcription=self.transcription(user),
                                 embeddings=self.embeddings(user), extraction=self.extraction(user))

    # ---- import jobs (worker thread) ----------------------------------------------
    def _run_job(self, job: dict, on_progress, is_cancelled) -> None:
        owner_id = int(job["owner_id"])
        session, api_id, api_hash = self._session_for(owner_id)
        pipe = self.pipeline(self.bot_user(owner_id))

        async def _do():
            return await pipe.ingest_channel(
                owner_id=owner_id, channel_url=job["channel_url"], limit=job.get("limit_count"),
                api_id=api_id, api_hash=api_hash, session_string=session,
                resume_from=int(job.get("cursor") or 0), progress_cb=on_progress, should_cancel=is_cancelled,
            )
        asyncio.run(_do())

    def queue_import(self, owner_id: int, channel_url: str, limit: Optional[int]) -> int:
        return self.repo.create_job(owner_id=owner_id, channel_url=channel_url, limit=limit, created_at=_now())

    async def import_now(self, owner_id: int, channel_url: str, limit: Optional[int]) -> dict:
        session, api_id, api_hash = self._session_for(owner_id)
        pipe = self.pipeline(self.bot_user(owner_id))

        def _run():
            async def _do():
                return await pipe.ingest_channel(owner_id=owner_id, channel_url=channel_url, limit=limit,
                                                 api_id=api_id, api_hash=api_hash, session_string=session)
            return asyncio.run(_do())
        st = await asyncio.to_thread(_run)
        return {"source": st.channel_url, "title": st.channel_title, "messages_seen": st.processed_messages,
                "items_indexed": st.processed_media, "skipped_media": st.skipped_media}

    async def add_text(self, owner_id: int, *, source_label: str, text: str, key: int,
                       url: Optional[str], date: Optional[str]) -> bool:
        pipe = self.pipeline(self.bot_user(owner_id))

        def _run():
            return asyncio.run(pipe.ingest_forwarded_message(
                owner_id=owner_id, source_label=source_label, text=text, forward_key=key,
                message_url=url, message_date=date))
        return await asyncio.to_thread(_run)

    # ---- dashboard helper ---------------------------------------------------------
    def stats_text(self, owner_id: int) -> Optional[dict]:
        with contextlib.suppress(Exception):
            return self.repo.archive_stats(owner_id=owner_id)
        return None


# --------------------------------------------------------------------------------
# Source reference normalisation
# --------------------------------------------------------------------------------
#: Names for the indexed inbox (notes stored in the database). "saved" and "me"
#: are deliberately not here: they mean the account's Saved Messages, read live.
INDEX_INBOX_ALIASES = ("inbox", "notes", "forwarded")

ASK_INSTRUCTIONS = ("Answer using only the numbered passages. Cite each claim as [n]. "
                    "If they do not contain the answer, say so.")
SUMMARY_INSTRUCTIONS = "Write a structured summary of these items only. Do not add anything that is not in them."
TELEGRAM_MESSAGE_LIMIT = 4096


def _clip(text: Optional[str], limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def source_ref(value: Optional[str]) -> Optional[str]:
    """Map a chat reference to the canonical source URL used in the archive."""
    if not value:
        return None
    v = value.strip()
    if v.lower() in INDEX_INBOX_ALIASES:
        return FORWARDED_INBOX_URL
    if v.startswith(("https://", "http://", "telegram://", "inbox://", "backup://")):
        return v.rstrip("/")
    if re.fullmatch(r"-?\d+", v):
        return f"telegram://channel/{v}"
    m = re.match(r"^(?:t\.me/)?@?([A-Za-z0-9_]{3,})/?$", v)
    if m:
        return f"https://t.me/{m.group(1)}"
    return v


def canonical_source(ent) -> str:
    username = getattr(ent, "username", None)
    if username:
        return f"https://t.me/{username}"
    return f"telegram://channel/{chat_id_of(ent)}"


def _ser_results(results) -> list[dict]:
    return [r.to_dict() for r in results]


# --------------------------------------------------------------------------------
# MCP tools
# --------------------------------------------------------------------------------
def register_tools(mcp, nb: Notebook, pool: ClientPool) -> None:
    from .tools import _err, _ok, content_hash, current_user_id, entry, tool

    Source = Annotated[Optional[str], Field(description="Restrict to one chat: @username, chat id, t.me link, "
                                                        "'me' for Saved Messages, the stored source URL, or "
                                                        "'inbox' for notes kept in the index. The chat does not "
                                                        "have to be a notebook source.")]
    Keywords = Annotated[Optional[list[str]], Field(
        max_length=6,
        description="Extra phrases to search for: synonyms, other spellings, the same idea in another "
                    "language. Telegram search is by word, not by meaning, so supply these yourself.")]
    Scope = Annotated[str, Field(description="'notebook' = the notebook's sources (default). "
                                             "'all_chats' = every chat of the account, live.")]
    AnswerWith = Annotated[str, Field(description="'caller' (default) = you write it from the returned material, "
                                                  "which costs the server nothing. 'server' = the server's "
                                                  "own LLM writes it.")]
    Tag = Annotated[Optional[str], Field(description="Restrict to items carrying this tag.")]
    Account = Annotated[Optional[str], Field(
        description="Which of YOUR connected Telegram accounts this notebook belongs to: a 1-based "
                    "position from telegram_accounts_list, a @username, a phone, or an id. Omit for "
                    "the first connected account. Each account has its own separate archive.")]

    def owner() -> int:
        """The archive to act on: the Telegram id of the caller's selected account.

        current_user_id() reads the `account` the caller passed to this tool, so
        each connected account keeps its own separate notebook rather than every
        account of one person sharing a single archive.
        """
        return nb.owner_id(current_user_id())

    async def route(oid: int, source: Optional[str]):
        """Which engine a `source` argument belongs to.

        ("both", None)        no source: the notebook as a whole
        ("index", url)        an indexed source, searched in the database
        ("live", [source])    any other chat, read from Telegram (in the notebook or not)
        """
        indexed = {c["channel_url"] for c in await asyncio.to_thread(nb.repo.list_channels, owner_id=oid)}
        if not source or not source.strip():
            return "both", None, indexed
        ref = source_ref(source)
        if source.strip().lower() in INDEX_INBOX_ALIASES or ref in indexed:
            return "index", ref, indexed
        ent = await resolve(await entry(), source)
        canonical = canonical_source(ent)
        if canonical in indexed:
            return "index", canonical, indexed
        return "live", [SourceInfo.from_entity(ent)], indexed

    async def gather(oid: int, user, query: str, *, keywords, source, tag, top_k, scope, since=None, until=None,
                     context=0):
        """Search both kinds of source. Returns (live hits, indexed results, warnings, note)."""
        if scope not in ("notebook", "all_chats"):
            raise ValueError("scope must be 'notebook' or 'all_chats'.")
        kind, target, indexed = await route(oid, source)
        live_hits, index_results, warnings, note = [], [], [], None
        has_live = bool(await asyncio.to_thread(nb.live.list_sources, owner_id=oid))
        if kind == "live" or (kind == "both" and (scope == "all_chats" or has_live)):
            en = await entry()
            found = await nb.live.search(
                en.client, owner_id=oid, query=query, extra=keywords, sources=target if kind == "live" else None,
                scope=scope, tag=tag, top_k=top_k, since=parse_datetime(since), until=parse_datetime(until),
                context=context)
            live_hits, warnings = found.hits, list(found.warnings)
        # Nothing indexed means nothing to search there, and no reason to build
        # the embedding service, let alone embed the query.
        if indexed and (kind == "index" or (kind == "both" and scope == "notebook")):
            index_results = await asyncio.to_thread(
                nb.search(user).search, owner_id=oid, query=query,
                channel_url=target if kind == "index" else None, tag=tag, top_k=top_k)
        if kind == "both" and scope == "notebook" and not has_live and not indexed:
            note = ("This notebook has no sources yet. Add a chat with notebook_add_source, "
                    "or pass scope='all_chats' to search every chat of the account.")
        return live_hits, index_results, warnings, note

    def passages(live_hits, index_results, limit: int = 3000) -> list[dict]:
        """Numbered material for an answer: live hits first, then indexed ones."""
        out: list[dict] = []
        for hit in live_hits:
            p = {"n": len(out) + 1, "origin": "telegram_live", "source": hit.source_title, "chat_id": hit.chat_id,
                 "message_id": hit.message_id, "date": hit.date, "sender": hit.sender, "url": hit.url,
                 "text": _clip(hit.text, limit)}
            if hit.context:
                p["context"] = hit.context
            out.append(p)
        for r in index_results:
            out.append({"n": len(out) + 1, "origin": "index", "source": r.channel_title or r.channel_url,
                        "url": r.message_url, "text": _clip(r.chunk_text, limit)})
        return out

    def as_search_result(hit):
        """A live hit in the shape the server LLM prompt expects, with its conversation attached."""
        result = hit.to_search_result()
        if not hit.context:
            return result
        nearby = "\n".join(f"{c.get('sender') or '?'}: {c['text']}" for c in hit.context)
        return dataclasses.replace(result, chunk_text=f"{hit.text}\n(nearby messages)\n{nearby}")

    def match_live(oid: int, source: str):
        """Find a live source by any name a person would use for it, without asking Telegram."""
        key = source.strip().lower()
        for s in nb.live.list_sources(owner_id=oid):
            names = {s.ref.lower(), str(s.chat_id), str(s.bare_id), (s.title or "").lower()}
            if s.username:
                u = s.username.lower()
                names |= {u, f"@{u}", f"t.me/{u}", f"https://t.me/{u}"}
            if s.peer_type == "self":
                names |= {"me", "self", "saved", "saved messages"}
            if key and key in names:
                return s
        return None

    @tool("notebook_add_source", title="Add notebook source", idempotent=True)
    async def notebook_add_source(
        chat: Annotated[str, Field(description="@username, chat id, t.me link, or 'me' for Saved Messages.")],
        mode: Annotated[str, Field(description="'live' (default) = keep only a pointer; the chat is read from "
                                               "Telegram when you ask, nothing is copied, nothing is spent. "
                                               "'index' = import and embed it for semantic search (uses AI).")] = "live",
        limit: Annotated[Optional[int], Field(ge=1, description="index mode only: newest N messages.")] = None,
        account: Account = None) -> str:
        """Attach a chat to the notebook so notebook_search / notebook_ask cover it. Live sources are
        searched with Telegram's own search at question time; they work immediately and cost the
        server nothing. Use mode='index' only for a chat that needs search by meaning."""
        en = await entry()
        ent = await resolve(en, chat)
        oid = owner()
        if mode == "live":
            info = nb.live.add_source(owner_id=oid, entity=ent)
            return _ok({"source": {**info.to_dict(), "mode": "live"},
                        "note": "Nothing was copied. This chat is read from Telegram when you search or ask."})
        if mode == "index":
            src = canonical_source(ent)
            job_id = nb.queue_import(oid, src, limit)
            return _ok({"job_id": job_id, "source": src, "mode": "index", "status": "queued",
                        "hint": "Check progress with notebook_import_jobs; search works as soon as items land."})
        return _err("mode must be 'live' or 'index'.")

    @tool("notebook_transcribe", title="Transcribe voice message", idempotent=True)
    async def notebook_transcribe(
        chat: Annotated[str, Field(description="Chat the message is in.")],
        message_id: Annotated[int, Field(description="Id of a voice message or video note.")],
        account: Account = None) -> str:
        """Turn a voice message or round video note into text with Telegram's own transcription (no
        server-side AI). The text is kept, so asking again is free and notebook_search can find it.
        Accounts without Telegram Premium have a small weekly quota; the reply says what is left."""
        en = await entry()
        ent = await resolve(en, chat)
        out = await nb.live.transcribe(en.client, owner_id=owner(), source=SourceInfo.from_entity(ent),
                                       message_id=message_id)
        status = out["status"]
        if status == "not_found":
            return _err(f"Message {message_id} was not found in that chat.")
        if status == "not_voice":
            return _err("Telegram only transcribes voice messages and video notes; this message is neither.")
        if status == "failed":
            return _err(f"Telegram could not transcribe this message ({out['error']}).")
        payload = {k: out[k] for k in ("status", "text", "cached", "trial_remains_num", "trial_remains_until_date")}
        if status == "pending":
            payload["note"] = "Telegram is still transcribing. Call again in a few seconds."
        elif status == "premium_required":
            payload["note"] = ("This account's free Telegram transcription quota is used up. It resets weekly; "
                               "Telegram Premium removes the limit.")
        return _ok(payload)

    @tool("notebook_import_chat", title="Import chat into notebook", idempotent=True)
    async def notebook_import_chat(
        chat: Annotated[str, Field(description="@username, chat id, or t.me link of the channel/group/chat to index.")],
        limit: Annotated[Optional[int], Field(ge=1, description="Only the newest N messages; omit for the whole history.")] = None,
        wait: Annotated[bool, Field(description="True = run now and return stats (use for small limits, <= 200). "
                                                "False = queue a resumable background job and return its id.")] = False, account: Account = None) -> str:
        """Import and index a chat (the paid path: uses AI for embeddings and media). Prefer
        notebook_add_source, which reads the chat live from Telegram and costs nothing, unless the
        chat needs search by meaning. Indexes every message's text plus
        media turned into text (audio/video transcribed, images/PDF OCR'd when a Gemini key is set,
        DOCX/XLSX parsed). Afterwards use notebook_search / notebook_ask on it. Re-importing is
        incremental (already-indexed items are skipped)."""
        en = await entry()
        ent = await resolve(en, chat)
        src = canonical_source(ent)
        oid = owner()
        if wait:
            if limit is None or limit > 200:
                return _err("For wait=True pass limit <= 200; queue larger imports with wait=False.")
            st = await nb.import_now(oid, src, limit)
            return _ok({"imported": st})
        job_id = nb.queue_import(oid, src, limit)
        return _ok({"job_id": job_id, "source": src, "status": "queued",
                    "hint": "Check progress with notebook_import_jobs; search works as soon as items land."})

    @tool("notebook_import_jobs", title="Import jobs", read_only=True, idempotent=True)
    async def notebook_import_jobs(limit: Annotated[int, Field(ge=1, le=50)] = 10, account: Account = None) -> str:
        """List background import jobs with status and progress."""
        jobs = await asyncio.to_thread(nb.repo.list_jobs, owner_id=owner(), limit=limit)
        return _ok({"jobs": jobs})

    @tool("notebook_cancel_import", title="Cancel import", idempotent=True)
    async def notebook_cancel_import(job_id: int, account: Account = None) -> str:
        """Ask a running/queued import job to stop."""
        ok = await asyncio.to_thread(nb.repo.request_job_cancel, owner_id=owner(), job_id=job_id)
        return _ok({"job_id": job_id, "cancel_requested": ok}) if ok else _err("No active job with that id.")

    @tool("notebook_index_messages", title="Index specific messages", idempotent=True)
    async def notebook_index_messages(
        chat: Annotated[str, Field(description="Chat the messages belong to.")],
        message_ids: Annotated[list[int], Field(min_length=1, max_length=100)], account: Account = None) -> str:
        """Add the text of specific messages (by id) from any chat to the notebook, without
        importing the whole chat. Good for 'remember this' or indexing search hits."""
        en = await entry()
        ent = await resolve(en, chat)
        oid = owner()
        msgs = await en.client.get_messages(ent, ids=message_ids)
        title = getattr(ent, "title", None) or getattr(ent, "first_name", None) or str(chat_id_of(ent))
        username = getattr(ent, "username", None)
        added = skipped = 0
        for m in msgs:
            if m is None or not (m.message or "").strip():
                skipped += 1
                continue
            url = f"https://t.me/{username}/{m.id}" if username else None
            key = content_hash("msg", str(chat_id_of(ent)), str(m.id))
            ok = await nb.add_text(oid, source_label=title, text=m.message, key=key, url=url,
                                   date=m.date.isoformat() if m.date else None)
            added += 1 if ok else 0
            skipped += 0 if ok else 1
        return _ok({"indexed": added, "skipped": skipped})

    @tool("notebook_save_note", title="Save note", idempotent=True)
    async def notebook_save_note(
        text: Annotated[str, Field(min_length=1, description="Text to remember.")],
        title: Annotated[Optional[str], Field(description="Short label for the note.")] = None,
        url: Annotated[Optional[str], Field(description="Optional link to attach as the note's source.")] = None,
        tags: Annotated[Optional[list[str]], Field(max_length=10, description="Tags; written as #hashtags.")] = None,
        store: Annotated[str, Field(description="'telegram' (default) = send it to your own Saved Messages, where "
                                                "Telegram keeps it. 'index' = keep it in the server's index.")] = "telegram",
        account: Account = None) -> str:
        """Remember free text (a summary, a decision, a fact) so later searches and questions find it.
        By default the note is sent as a message to the account's own Saved Messages, tagged
        #notebook, and Saved Messages becomes a live source of the notebook."""
        oid = owner()
        if store == "index":
            key = content_hash("note", text)
            ok = await nb.add_text(oid, source_label=title or "Note", text=text, key=key, url=url, date=_now())
            return _ok({"saved": ok, "store": "index", "note": None if ok else "An identical note already exists."})
        if store != "telegram":
            return _err("store must be 'telegram' or 'index'.")
        hashtags = ["#notebook"] + [h for h in (hashtag(t) for t in tags or []) if h]
        body = "\n".join(part for part in (title, text, url, " ".join(hashtags)) if part)
        if len(body) > TELEGRAM_MESSAGE_LIMIT:
            return _err(f"The note is {len(body)} characters; one Telegram message holds {TELEGRAM_MESSAGE_LIMIT}. "
                        "Shorten it, or pass store='index'.")
        en = await entry()
        msg = await guarded(en, lambda: en.client.send_message("me", body, parse_mode=None, link_preview=False))
        nb.live.add_source(owner_id=oid, entity=await en.client.get_me())
        return _ok({"saved": True, "store": "telegram", "message_id": getattr(msg, "id", None), "hashtags": hashtags,
                    "note": "Sent to your Saved Messages. Nothing is stored on the server."})

    @tool("notebook_sources", title="Notebook sources", read_only=True, idempotent=True)
    async def notebook_sources(account: Account = None) -> str:
        """List the notebook's sources. mode 'live' = read from Telegram when you ask (nothing
        copied); mode 'index' = imported and embedded (chats, and the 'inbox' of indexed notes)."""
        oid = owner()
        indexed = await asyncio.to_thread(nb.repo.list_channels, owner_id=oid)
        live = await asyncio.to_thread(nb.live.list_sources, owner_id=oid)
        rows = [{**s.to_dict(), "mode": "live"} for s in live] + [{**r, "mode": "index"} for r in indexed]
        return _ok({"count": len(rows), "sources": rows})

    @tool("notebook_delete_source", title="Delete source", destructive=True, idempotent=True)
    async def notebook_delete_source(source: Annotated[str, Field(description="Source to remove (see notebook_sources).")], account: Account = None) -> str:
        """Remove a source from the notebook. For a live source this only forgets the pointer;
        nothing is deleted in Telegram. For an indexed source it deletes everything indexed from
        it, which is IRREVERSIBLE (re-import to rebuild)."""
        oid = owner()
        live = await asyncio.to_thread(match_live, oid, source)
        if live is not None:
            await asyncio.to_thread(nb.live.remove_source, owner_id=oid, chat_id=live.chat_id)
            return _ok({"deleted": True, "mode": "live", "note": "Only the pointer was removed; nothing changed in Telegram."})
        ok = await asyncio.to_thread(nb.repo.delete_channel_data, owner_id=oid, channel_url=source_ref(source))
        return _ok({"deleted": ok, "mode": "index"}) if ok else _err("Source not found.")

    @tool("notebook_search", title="Search notebook", read_only=True, idempotent=True)
    async def notebook_search(
        query: Annotated[str, Field(min_length=1)],
        keywords: Keywords = None,
        source: Source = None,
        tag: Tag = None,
        top_k: Annotated[int, Field(ge=1, le=30)] = 8,
        scope: Scope = "notebook",
        since: Annotated[Optional[str], Field(description="Live results only: ISO date, nothing older.")] = None,
        until: Annotated[Optional[str], Field(description="Live results only: ISO date, nothing newer.")] = None,
        context: Annotated[int, Field(ge=0, le=5, description="Neighbouring messages to attach to each live hit.")] = 0,
        text_limit: Annotated[int, Field(ge=100, le=8000, description="Truncate each text to this many characters.")] = 1200,
        account: Account = None) -> str:
        """Search the notebook. Live sources are searched with Telegram's own search (by word: pass
        synonyms in `keywords`); indexed sources by meaning. Each result says where it came from
        (`origin`) and carries its chat id, message id and link. Up to top_k results per origin,
        live first. `tag` matches a #hashtag in live sources and a tag in indexed ones."""
        oid = owner()
        live_hits, index_results, warnings, note = await gather(
            oid, nb.bot_user(oid), query, keywords=keywords, source=source, tag=tag, top_k=top_k, scope=scope,
            since=since, until=until, context=context)
        results = []
        for hit in live_hits:
            row = hit.to_dict()
            row["text"] = _clip(row["text"], text_limit)
            results.append(row)
        for r in index_results:
            row = {**r.to_dict(), "origin": "index"}
            row["chunk_text"] = _clip(row.get("chunk_text"), text_limit)
            results.append(row)
        payload = {"count": len(results), "results": results}
        if warnings:
            payload["warnings"] = warnings
        if note:
            payload["note"] = note
        return _ok(payload)

    @tool("notebook_ask", title="Ask notebook", read_only=True, idempotent=True)
    async def notebook_ask(
        question: Annotated[str, Field(min_length=1)],
        keywords: Keywords = None,
        source: Source = None,
        tag: Tag = None,
        top_k: Annotated[int, Field(ge=1, le=20)] = 6,
        scope: Scope = "notebook",
        answer_with: AnswerWith = "caller",
        account: Account = None) -> str:
        """Get the material to answer a question from the notebook: numbered passages [1]..[n], each
        with its source, date, sender and link, plus instructions. By default YOU write the answer
        from them, citing [n]. Pass answer_with='server' to have the server's LLM write it instead.
        Telegram search is by word, so pass synonyms and other spellings in `keywords`."""
        if answer_with not in ("caller", "server"):
            return _err("answer_with must be 'caller' or 'server'.")
        oid = owner()
        user = nb.bot_user(oid)
        if answer_with == "server" and not nb.llm_available(user):
            return _err("No LLM is configured on the server, so answer_with='server' is unavailable. "
                        "Use answer_with='caller' (the default) and write the answer from the passages.")
        live_hits, index_results, warnings, note = await gather(
            oid, user, question, keywords=keywords, source=source, tag=tag, top_k=top_k, scope=scope, context=None)
        found = passages(live_hits, index_results)
        payload: dict = {"answer": None, "answer_with": answer_with, "passages": found}
        if warnings:
            payload["warnings"] = warnings
        if not found:
            payload["note"] = note or "Nothing relevant was found. Try other words in `keywords`, or another source."
            return _ok(payload)
        if answer_with == "caller":
            payload["instructions"] = ASK_INSTRUCTIONS
            return _ok(payload)
        results = [as_search_result(hit) for hit in live_hits] + list(index_results)
        svc = nb.search(user)
        answer = await asyncio.to_thread(lambda: svc.generate_answer(query=question, results=results, **nb.llm_kwargs(user)))
        payload.update({"answer": answer, "cited": citations.cited_indices(answer, len(results))})
        return _ok(payload)

    @tool("notebook_summarize", title="Summarize", read_only=True, idempotent=True)
    async def notebook_summarize(
        source: Source = None,
        tag: Tag = None,
        answer_with: AnswerWith = "caller",
        limit: Annotated[int, Field(ge=5, le=300, description="How many items to draw on, in total.")] = 60,
        account: Account = None) -> str:
        """Get the material for a summary of the notebook, one source, or one tag. Live sources
        contribute their newest messages, read from Telegram (or, with `tag`, the messages
        carrying that #hashtag); indexed sources contribute stored items. By default YOU write
        the summary from the returned items; answer_with='server' has the server's LLM write it."""
        if answer_with not in ("caller", "server"):
            return _err("answer_with must be 'caller' or 'server'.")
        oid = owner()
        user = nb.bot_user(oid)
        if answer_with == "server" and not nb.llm_available(user):
            return _err("No LLM is configured on the server, so answer_with='server' is unavailable. "
                        "Use answer_with='caller' (the default).")
        kind, target, indexed = await route(oid, source)
        items: list[dict] = []
        warnings: list[str] = []
        chosen = target if kind == "live" else None
        if kind == "live" or (kind == "both" and await asyncio.to_thread(nb.live.list_sources, owner_id=oid)):
            en = await entry()
            if tag:
                found = await nb.live.search(en.client, owner_id=oid, query="", tag=tag, sources=chosen, top_k=limit)
            else:
                found = await nb.live.recent(en.client, owner_id=oid, sources=chosen, limit=limit)
            warnings += found.warnings
            items += [{"channel_title": h.source_title, "text": h.text, "message_url": h.url, "date": h.date}
                      for h in found.hits]
        if indexed and kind in ("index", "both"):
            items += await asyncio.to_thread(
                nb.repo.summary_items, owner_id=oid, channel_url=target if kind == "index" else None, tag=tag, limit=limit)
        label = tag or source or "the whole notebook"
        payload: dict = {"scope": label, "answer_with": answer_with, "summary": None, "items_count": len(items)}
        if warnings:
            payload["warnings"] = warnings
        if answer_with == "server":
            payload["summary"] = await asyncio.to_thread(
                lambda: nb.search(user).summarize(scope_label=label, items=items, **nb.llm_kwargs(user)))
            return _ok(payload)
        payload["items"] = [
            {"n": n, "source": item.get("channel_title") or item.get("channel_url"), "date": item.get("date"),
             "url": item.get("message_url"), "text": _clip(item.get("text"), 1500)}
            for n, item in enumerate(items, 1)]
        payload["instructions"] = SUMMARY_INSTRUCTIONS
        return _ok(payload)

    @tool("notebook_topics", title="Topics", read_only=True, idempotent=True)
    async def notebook_topics(source: Source = None, tag: Tag = None, account: Account = None) -> str:
        """Cluster indexed content into topics (offline, from stored embeddings). Indexed sources only."""
        oid = owner()
        user = nb.bot_user(oid)
        items = await asyncio.to_thread(nb.repo.chunks_with_embeddings, owner_id=oid, channel_url=source_ref(source), tag=tag)
        if not items:
            return _ok({"topics": [], "note": "No embedded content yet."})
        namer = None
        if nb.llm_available(user):
            kw = nb.llm_kwargs(user)

            def namer(texts):  # noqa: F811
                return label_cluster(texts, generate=lambda p: generate_text(prompt=p, **kw))
        topics = await asyncio.to_thread(build_topics, items, namer=namer)
        return _ok({"topics": topics})

    @tool("notebook_timeline", title="Timeline", read_only=True, idempotent=True)
    async def notebook_timeline(
        source: Source = None, tag: Tag = None,
        granularity: Annotated[str, Field(description="'month' or 'day'.")] = "month", account: Account = None) -> str:
        """How many items were indexed per month/day. Indexed sources only."""
        items = await asyncio.to_thread(nb.repo.timeline_items, owner_id=owner(), channel_url=source_ref(source), tag=tag)
        return _ok({"periods": build_timeline(items, granularity="day" if granularity == "day" else "month")})

    @tool("notebook_stats", title="Notebook stats", read_only=True, idempotent=True)
    async def notebook_stats(account: Account = None) -> str:
        """Overview of the notebook: indexed items, sources, tags, media types, date range, and
        how many live sources it has."""
        oid = owner()
        stats = await asyncio.to_thread(nb.repo.archive_stats, owner_id=oid)
        stats["live_sources"] = len(await asyncio.to_thread(nb.live.list_sources, owner_id=oid))
        return _ok({"stats": stats})

    @tool("notebook_recent", title="Recent items", read_only=True, idempotent=True)
    async def notebook_recent(limit: Annotated[int, Field(ge=1, le=100)] = 15, account: Account = None) -> str:
        """Most recently indexed items. For a live source read the chat with telegram_get_messages."""
        items = await asyncio.to_thread(nb.repo.timeline_items, owner_id=owner(), limit=limit)
        return _ok({"items": recent_rows(items, limit=limit)})

    @tool("notebook_get_item", title="Get item", read_only=True, idempotent=True)
    async def notebook_get_item(media_item_id: int, account: Account = None) -> str:
        """Full stored text of one indexed item (id from search results / recent)."""
        item = await asyncio.to_thread(nb.repo.get_media_item, owner_id=owner(), media_item_id=media_item_id)
        return _ok({"item": item}) if item else _err("Item not found.")

    @tool("notebook_export", title="Export markdown", read_only=True, idempotent=True)
    async def notebook_export(
        source: Source = None, tag: Tag = None,
        max_chars: Annotated[int, Field(ge=1000, le=400_000)] = 60_000, account: Account = None) -> str:
        """Export indexed content as Markdown (truncated to max_chars). Indexed sources only."""
        items = await asyncio.to_thread(nb.repo.summary_items, owner_id=owner(), channel_url=source_ref(source), tag=tag, limit=2000)
        md = build_markdown_export(tag or source or "notebook", items, generated_at=_now())
        return _ok({"items": len(items), "markdown": md[:max_chars], "truncated": len(md) > max_chars})

    @tool("notebook_tags", title="Tags", read_only=True, idempotent=True)
    async def notebook_tags(account: Account = None) -> str:
        """List tags and how many items carry each."""
        return _ok({"tags": await asyncio.to_thread(nb.repo.list_tags, owner_id=owner())})

    @tool("notebook_rules", title="Tag rules", read_only=True, idempotent=True)
    async def notebook_rules(account: Account = None) -> str:
        """List auto-tagging rules (keyword -> tag)."""
        return _ok({"rules": await asyncio.to_thread(nb.repo.list_rules, owner_id=owner())})

    @tool("notebook_add_rule", title="Add tag rule", idempotent=True)
    async def notebook_add_rule(
        keyword: Annotated[str, Field(min_length=1, description="Case-insensitive substring to match.")],
        tag: Annotated[str, Field(min_length=1)], account: Account = None) -> str:
        """Add a rule: items whose text contains `keyword` get `tag` on import."""
        rid = await asyncio.to_thread(nb.repo.add_rule, owner_id=owner(), keyword=keyword, tag=tag, created_at=_now())
        return _ok({"rule_id": rid})

    @tool("notebook_remove_rule", title="Remove tag rule", destructive=True, idempotent=True)
    async def notebook_remove_rule(rule_id: int, account: Account = None) -> str:
        """Delete a tag rule by id."""
        ok = await asyncio.to_thread(nb.repo.remove_rule, owner_id=owner(), rule_id=rule_id)
        return _ok({"removed": ok}) if ok else _err("Rule not found.")
