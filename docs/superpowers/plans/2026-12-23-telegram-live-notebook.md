# Telegram Live Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a notebook read straight from Telegram (pointer-only sources, Telegram's own search and transcription, caller-written answers) and ship the MCP server that is already in the repo.

**Architecture:** Three new engine modules under `src/telegram_notebook/`: `live_query.py` (pure text logic), `live_telegram.py` (every Telethon call, client injected), `live.py` (`LiveNotebook`: sources, request budget, cache, FloodWait). `app/notebook.py` and `bot.py` are thin callers. Two small tables in the existing SQLite file.

**Tech Stack:** Python 3.11, Telethon 1.42, `mcp` (FastMCP), SQLite, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-23-telegram-live-notebook-design.md`

## Global Constraints

- `ruff check src/ tests/ app/ server.py` and `pytest -q` pass after every task.
- Tests use no network and no real credentials; Telethon is always a fake passed in.
- In live mode no code path calls an embedding, LLM or transcription service unless the caller passed `answer_with="server"`.
- Live mode persists only `live_sources` rows and `native_transcripts` text. Never message bodies.
- In `app/`, only `app/notebook.py` is edited. Style there follows the file (`Optional[...]`, `timezone.utc`).
- Defaults: `live_max_calls=24`, `live_cache_seconds=120`, `live_floodwait_seconds=15`, at most 3 search requests in flight, at most 6 query variants, global-search switch above 12 sources.
- Work on branch `claude/telegram-live-notebook`; never commit to `main`. Do not edit `CHANGELOG.*.md`.
- Run tools through the venv: `.venv/Scripts/python -m pytest`, `.venv/Scripts/python -m ruff`.

## Review Focus

1. A Persian question typed with Arabic code points (`ي`, `ك`) or without the ZWNJ must still find a message typed the other way. (Task 2 tests.)
2. A query made only of stop words, or empty after trimming, must return an empty result with a warning, not send an empty search to Telegram. (Task 4 test.)
3. A live source the account can no longer open (left, username changed) must be skipped with a warning naming it, and the other sources still searched. (Task 4 test.)
4. A FloodWait longer than the cap in the middle of a fan-out must return the hits already collected plus a warning with the wait, not raise. (Task 4 test.)
5. `notebook_transcribe` on a message that is not a voice message or video note must answer `not_voice` without spending a Telegram request. (Task 3 test.)

---

### Task 1: The MCP server is installable, linted and smoke-tested

**Files:**
- Modify: `requirements.txt`, `pyproject.toml`, `.github/workflows/ci.yml`
- Create: `tests/test_server_smoke.py`

**Interfaces:**
- Produces: `import app` works under pytest; `ruff check app/ server.py` is clean.

- [ ] **Step 1: Write the failing test** in `tests/test_server_smoke.py`. It sets `TG_API_ID=1`, `TG_API_HASH=x`, `PUBLIC_BASE_URL=http://localhost:8000`, `APP_SECRET_KEY` (48 chars) in `os.environ` before importing, builds `FastMCP("t")`, a `ClientPool(Database(tmp db))`, calls `tools.register(mcp, pool)` and `notebook.register_tools(mcp, notebook.Notebook(db, pool), pool)`, then:

```python
names = {t.name for t in asyncio.run(mcp.list_tools())}
assert {"telegram_me", "notebook_search", "notebook_ask", "notebook_sources"} <= names
```

- [ ] **Step 2:** Run `pytest tests/test_server_smoke.py -q`. Expected: FAIL, `ModuleNotFoundError: No module named 'app'`.
- [ ] **Step 3:** `requirements.txt`: add `mcp>=1.12` and `cryptography>=43`. `pyproject.toml`: same two in `dependencies`; `pythonpath = ["src", "."]`; under `[tool.ruff.lint.per-file-ignores]` add `"app/*" = ["UP", "I"]` and `"server.py" = ["UP", "I"]` with a comment that `app/` is a snapshot kept comparable with the upstream project.
- [ ] **Step 4:** `ci.yml`: lint command becomes `ruff check src/ tests/ app/ server.py`.
- [ ] **Step 5:** Run `pytest tests/test_server_smoke.py -q` (PASS) and `ruff check src/ tests/ app/ server.py` (clean). Fix any `E`/`F`/`B` finding in `app/` minimally.
- [ ] **Step 6:** Commit `chore: make the MCP server installable, linted and smoke-tested`.

### Task 2: Query logic (`live_query.py`)

**Files:**
- Create: `src/telegram_notebook/live_query.py`, `tests/test_live_query.py`

**Interfaces:**
- Produces:
  - `normalize(text: str) -> str`
  - `keywords(query: str) -> list[str]`
  - `query_variants(query: str, *, extra: list[str] | None = None, tag: str | None = None, max_variants: int = 6) -> list[str]`
  - `score(text: str, *, terms: list[str], phrase: str, matched: int, age_days: float | None) -> float`
  - `hashtag(tag: str) -> str` — `#` plus the tag with every non-word character replaced by `_`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_normalize_folds_arabic_code_points_and_zwnj():
    assert normalize("كتاب‌هاي عربي ١٢٣ ۴۵") == "کتاب های عربی 123 45"

def test_normalize_drops_diacritics_and_tatweel():
    assert normalize("مُحَمَّـــد") == "محمد"

def test_keywords_drop_stop_words_and_keep_order():
    assert keywords("قیمت خانه در مسقط چقدر است؟") == ["قیمت", "خانه", "مسقط"]
    assert keywords("what is the price of a townhouse") == ["price", "townhouse"]

def test_keywords_keep_hashtags():
    assert keywords("#املاک مسقط") == ["#املاک", "مسقط"]

def test_variants_order_and_arabic_spelling():
    v = query_variants("قیمت خانه در مسقط", extra=["Al Mouj"])
    assert v[0] == "Al Mouj"
    assert v[1] == "قیمت خانه مسقط"
    assert "قيمت" in v            # Arabic-yeh spelling of a keyword
    assert len(v) <= 6 and len(v) == len(set(v))

def test_variants_with_tag():
    assert query_variants("خانه", tag="املاک عمان")[0] == "خانه #املاک_عمان"
    assert query_variants("", tag="x") == ["#x"]

def test_variants_empty_for_stop_words_only():
    assert query_variants("در از به") == []

def test_score_orders_full_match_above_partial():
    full = score("قیمت خانه در مسقط", terms=["قیمت", "خانه"], phrase="قیمت خانه", matched=1, age_days=1)
    part = score("خانه بزرگ", terms=["قیمت", "خانه"], phrase="قیمت خانه", matched=1, age_days=1)
    assert full > part > 0

def test_score_matches_across_spellings():
    assert score("كتاب خوبي", terms=["کتاب"], phrase="کتاب", matched=1, age_days=None) >= 1.0
```

- [ ] **Step 2:** Run `pytest tests/test_live_query.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** `normalize` per the spec (fold `ي→ی ك→ک ة→ه أإآٱ→ا ؤ→و ئ→ی`, strip `\u064B-\u065F\u0670` and tatweel `\u0640`, ZWNJ `\u200c` → space, Persian/Arabic digits → ASCII, lower-case, collapse whitespace). `keywords`: split normalized text on anything that is not a word character or `#`, drop stop words and one-character terms, de-duplicate in order. `query_variants`: `extra` first (stripped, as given); then the keyword set joined by spaces when it has 2–4 terms; then single keywords longest first; after each keyword containing `ی` or `ک`, its spelling with `ي`/`ك`; append ` ` + `hashtag(tag)` to every variant when `tag` is set. `score` = term-coverage fraction + 0.5 if `normalize(phrase)` occurs in the normalized text and has more than one term + `min(0.3, 0.1 * (matched - 1))` + `0.1 * max(0, 1 - age_days / 365)`.
- [ ] **Step 4:** Run the tests (PASS) and ruff.
- [ ] **Step 5:** Commit `feat(live): query normalization, variants and scoring`.

### Task 3: Telethon adapters (`live_telegram.py`)

**Files:**
- Create: `src/telegram_notebook/live_telegram.py`, `tests/test_live_telegram.py`, `tests/live_fakes.py`

**Interfaces:**
- Consumes: `models.SearchResult`.
- Produces:
  - `@dataclass class LiveHit`: `chat_id: int, message_id: int, date: str | None, text: str, sender: str | None, source_title: str | None, source_username: str | None, url: str | None, media_kind: str | None, matched: list[str], score: float = 0.0, context: list[dict], entity: Any = None`; `to_dict()` (omits `entity`, adds `"origin": "telegram_live"`); `to_search_result() -> SearchResult` (`channel_title=source_title`, `channel_url=url of the chat or "telegram://chat/<chat_id>"`, `message_url=url`, `chunk_text=text`, `media_kind=media_kind or "text"`).
  - `peer_id(entity) -> int`, `chat_kind(entity) -> str` (`user|bot|group|supergroup|channel`), `chat_title(entity) -> str`, `chat_ref(entity) -> str` (`@username` or the numeric id as a string, `"me"` for the account itself when `entity.is_self`).
  - `message_text(message) -> str`, `media_kind(message) -> str | None`, `message_url(entity, message_id: int) -> str | None`, `hit_from_message(message, entity) -> LiveHit`.
  - `async search_chat(client, entity, q: str, *, limit: int = 20, since: datetime | None = None, until: datetime | None = None) -> list[LiveHit]`
  - `async search_global(client, q: str, *, limit: int = 50, since=None, until=None) -> list[LiveHit]`
  - `async fetch_context(client, entity, message_id: int, *, before: int = 2, after: int = 2) -> list[dict]` — dicts `{id, date, sender, text}`, oldest first, the hit itself excluded.
  - `async recent_messages(client, entity, *, limit: int = 60) -> list[LiveHit]`
  - `async native_transcribe(client, entity, message_id: int, *, wait_seconds: float = 20.0) -> dict` — keys `status` (`done|pending|premium_required|not_voice|not_found|failed`), `text`, `trial_remains_num`, `trial_remains_until`, `error`.
- `tests/live_fakes.py` produces `FakeEntity`, `FakeMessage`, `FakeLiveClient` (records every `iter_messages`/`get_messages`/`__call__` in `.calls`, supports `add_event_handler`/`remove_event_handler`, and `raise_flood` hooks) for Tasks 3–7.

- [ ] **Step 1: Write the failing tests** in `tests/test_live_telegram.py`:

```python
def test_message_text_includes_caption_filename_preview_and_poll(): ...
    # body "گزارش", file name "report.pdf", web preview title "T"/description "D"
    assert message_text(m) == "گزارش\nreport.pdf\nT\nD"
def test_message_url_public_private_and_basic_group():
    assert message_url(FakeEntity(id=5, username="chan", broadcast=True), 7) == "https://t.me/chan/7"
    assert message_url(FakeEntity(id=5, username=None, broadcast=True), 7) == "https://t.me/c/5/7"
    assert message_url(FakeEntity(id=5, username=None, first_name="A"), 7) is None
def test_search_chat_passes_query_and_respects_since(): ...
    # client yields ids 3 (new), 2 (older than since); only id 3 is returned;
    # the recorded call has search="خانه", limit=20
def test_search_global_uses_message_chat_as_source(): ...
def test_fetch_context_returns_neighbours_oldest_first_without_the_hit(): ...
def test_native_transcribe_done_immediately(): ...          # status "done", text, trial_remains_num == 1
def test_native_transcribe_pending_then_update(): ...       # fake fires UpdateTranscribedAudio with the same transcription_id -> "done"
def test_native_transcribe_pending_times_out(): ...         # wait_seconds=0.01 -> "pending"
def test_native_transcribe_quota_exhausted(): ...           # PremiumAccountRequiredError -> "premium_required"
def test_native_transcribe_not_voice_spends_no_request():
    assert out["status"] == "not_voice" and client.calls_of("request") == []
def test_live_hit_to_search_result_keeps_link_and_text(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Search uses `client.iter_messages(entity_or_None, search=q, limit=limit, offset_date=until)`, dropping messages older than `since`. Context uses `client.get_messages(entity, limit=before + after + 1, offset_id=message_id, add_offset=-(after + 1))`. `native_transcribe`: fetch the message with `client.get_messages(entity, ids=message_id)`; `not_found` if `None`; `not_voice` unless `message.voice` or `message.video_note`; register a `telethon.events.Raw(types.UpdateTranscribedAudio)` handler before sending `functions.messages.TranscribeAudioRequest(peer=entity, msg_id=message_id)`; on `pending` wait up to `wait_seconds` for the update carrying the same `transcription_id`; always remove the handler. `PremiumAccountRequiredError` → `premium_required`; any other `telethon.errors.RPCError` → `failed` with the error name in `error`. Never raises for those.
- [ ] **Step 4:** Run the tests (PASS) and ruff.
- [ ] **Step 5:** Commit `feat(live): Telethon adapters for search, context and native transcription`.

### Task 4: Storage and `LiveNotebook` (`db.py`, `config.py`, `live.py`)

**Files:**
- Modify: `src/telegram_notebook/db.py`, `src/telegram_notebook/config.py`, `src/telegram_notebook/search.py`
- Create: `src/telegram_notebook/live.py`, `tests/test_live_db.py`, `tests/test_live_notebook.py`

**Interfaces:**
- Consumes: Task 2 and Task 3 functions.
- Produces (Repository):
  - `add_live_source(*, owner_id: int, chat_id: int, ref: str, title: str | None, username: str | None, kind: str, joined: bool, added_at: str) -> int` (upsert on `(owner_id, chat_id)`)
  - `list_live_sources(*, owner_id: int) -> list[dict]` (oldest first; `joined` as bool)
  - `remove_live_source(*, owner_id: int, chat_id: int) -> bool`
  - `get_native_transcript(*, owner_id, chat_id, message_id) -> str | None`
  - `save_native_transcript(*, owner_id, chat_id, message_id, text, created_at) -> None`
  - `search_native_transcripts(*, owner_id, terms: list[str], chat_ids: list[int] | None = None, limit: int = 20) -> list[dict]` (`chat_id, message_id, text, created_at`; a row matches when its normalized text contains any normalized term)
- Produces (Settings, appended with defaults): `live_max_calls: int = 24`, `live_cache_seconds: int = 120`, `live_floodwait_seconds: int = 15`, read from `NOTEBOOK_LIVE_MAX_CALLS`, `NOTEBOOK_LIVE_CACHE_SECONDS`, `NOTEBOOK_LIVE_FLOODWAIT_SECONDS`.
- Produces (`live.py`):
  - `@dataclass class LiveResult: hits: list[LiveHit]; warnings: list[str]`
  - `class LiveNotebook(repository, *, max_calls=24, cache_seconds=120, floodwait_seconds=15, concurrency=3, global_above=12, clock=time.monotonic, sleep=asyncio.sleep)`
  - `add_source(*, owner_id: int, entity) -> dict`, `list_sources(*, owner_id: int) -> list[dict]`, `remove_source(*, owner_id: int, chat_id: int) -> bool`, `find_source(*, owner_id: int, chat_id: int) -> dict | None`
  - `async search(client, *, owner_id: int, query: str, resolve: Callable[[str], Awaitable[Any]], extra: list[str] | None = None, entities: list | None = None, scope: str = "notebook", tag: str | None = None, top_k: int = 8, since=None, until=None, context: int | None = 0) -> LiveResult` — `entities` restricts the search to those chats (ad hoc or a subset); `context=None` means 2 for groups and private chats, 0 for broadcast channels.
  - `async recent(client, *, owner_id: int, resolve, entities: list | None = None, limit: int = 60) -> LiveResult`
  - `async transcribe(client, *, owner_id: int, entity, message_id: int, wait_seconds: float = 20.0) -> dict` (adds `"cached": bool`)
- Changes `SearchService.search`: returns `[]` before any embedding call when `repository.list_channels(owner_id=owner_id)` is empty.

- [ ] **Step 1: Write the failing tests.**

`tests/test_live_db.py`: add/list/remove round trip; adding the same chat twice keeps one row and updates the title; sources are per owner; transcript save/get; `search_native_transcripts(terms=["کتاب"])` finds a transcript stored as `"كتاب"`.

`tests/test_live_notebook.py`:

```python
def test_search_ranks_and_dedupes_across_variants(): ...       # same message from two variants appears once, matched has both
def test_budget_caps_requests(): ...                           # 6 sources, max_calls=6 -> exactly 6 search calls
def test_more_than_global_above_sources_uses_global_and_filters(): ...
    # 13 sources -> every call has entity None; hits from other chats are dropped;
    # warnings name the source whose joined flag is False
def test_scope_all_chats_ignores_sources(): ...
def test_cache_serves_second_identical_search(): ...           # second call adds 0 client calls; after clock advance > 120 it calls again
def test_short_floodwait_is_slept_then_retried(): ...          # FloodWait(5) -> sleep called with 6, result complete, no warning
def test_long_floodwait_returns_partial_with_warning(): ...    # FloodWait(600) on 2nd request -> hits from the 1st, warning contains "600"
def test_unresolvable_source_is_skipped_with_warning(): ...    # resolve raises ValueError for one ref -> warning names its title
def test_stop_word_query_returns_warning_without_requests(): ...
def test_cached_transcripts_are_merged_as_hits(): ...
def test_context_auto_fetches_for_groups_not_channels(): ...
def test_transcribe_caches_done_result(): ...                  # 2nd call: cached True, no new TranscribeAudioRequest
def test_transcribe_does_not_cache_pending(): ...
def test_indexed_search_skips_embedding_when_nothing_indexed(): ...
    # SearchService(repo, embeddings that raise on embed).search(owner_id=1, query="x") == []
```

- [ ] **Step 2:** Run both files. Expected: FAIL.
- [ ] **Step 3: Implement storage.** Two `CREATE TABLE IF NOT EXISTS` in `Repository.init()` with the columns from the spec plus `joined INTEGER DEFAULT 1` on `live_sources`; the six methods; the three settings.
- [ ] **Step 4: Implement `LiveNotebook`.** Variants from `query_variants(..., max_variants=6)`. Per-source mode: `variants_used = max(1, max_calls // n_sources)`, requests issued source-by-variant under an `asyncio.Semaphore(concurrency)`, stopping once `max_calls` is reached. Global mode when `scope == "all_chats"`, or when `scope == "notebook"`, no `entities` were given and there are more than `global_above` sources. FloodWait: `seconds <= floodwait_seconds` → `await sleep(seconds + 1)` and retry that request once; otherwise stop issuing requests and add the warning `"Telegram asked to wait {seconds}s; results are partial."`. Cache key `(owner_id, chat_id or 0, variant, limit, since, until)`. Rank with `live_query.score`, keep `top_k`, then fetch context for those only.
- [ ] **Step 5:** Run the two test files and the full suite (PASS), ruff clean.
- [ ] **Step 6:** Commit `feat(live): live sources, transcript cache and the LiveNotebook service`.

### Task 5: MCP tools (`app/notebook.py`)

**Files:**
- Modify: `app/notebook.py`
- Create: `tests/test_app_notebook_live.py`

**Interfaces:**
- Consumes: `LiveNotebook` (Task 4), `app.tools.entry/current_user_id/_ok/_err/tool`, `app.tg.resolve/guarded`.
- Produces: `Notebook.live: LiveNotebook`; tools `notebook_add_source`, `notebook_transcribe`; changed tools per the spec. Tool results stay JSON strings in the `{"ok": ...}` envelope.

Decisions the spec leaves to this task:
- Which engine a `source` argument goes to: if `source_ref(source)` equals the `channel_url` of one of the owner's indexed sources → indexed only. Otherwise resolve it as a chat → live only (ad hoc when it is not in `live_sources`). `"inbox"` is always indexed.
- With no `source`: live search runs when the owner has live sources or `scope="all_chats"`; indexed search runs when `scope="notebook"` and the owner has indexed sources. Results are concatenated live first, each carrying `origin`, cut to `top_k` per origin.
- `notebook_ask` passages: `{"n", "origin", "source", "date", "sender", "url", "text", "context"}`. Instruction text: `"Answer using only the numbered passages. Cite each claim as [n]. If they do not contain the answer, say so."`
- Saved Messages note body: title line (when given), text, link (when given), then `#notebook` followed by `hashtag(t)` for each tag, sent with `parse_mode=None, link_preview=False`.

- [ ] **Step 1: Write the failing tests.** The module fixture sets the env of Task 1, builds a temp `Database` with one user (`upsert_user(tg_user_id=77, ...)`), a `Notebook`, registers the tools on a `FastMCP`, and monkeypatches `app.tools.current_user_id` to return that user id and `app.tools.entry` to return a `ClientEntry` wrapping `FakeLiveClient`. Tools are called through `mcp.call_tool(name, args)` and the JSON decoded.

```python
def test_add_list_delete_live_source(): ...        # mode == "live" in notebook_sources; delete returns deleted True and the client saw no delete request
def test_search_live_only_makes_no_embedding_call(): ...   # nb.embeddings patched to raise if called; origin == "telegram_live"
def test_search_merges_live_and_indexed_with_origin(): ... # one indexed note + one live hit -> origins {"index", "telegram_live"}
def test_search_adhoc_chat_not_in_notebook(): ...
def test_ask_caller_returns_passages_and_no_llm(): ...     # generate_text patched to raise; passages[0]["n"] == 1; "instructions" present
def test_ask_server_without_llm_is_refused(): ...          # ok False, message mentions answer_with
def test_summarize_caller_returns_live_material(): ...
def test_save_note_goes_to_saved_messages_and_adds_me_source(): ...
    # client.sent[0] == ("me", text containing "#notebook" and "#idea"); live sources contain ref "me"
def test_save_note_store_index_keeps_database_path(): ...
def test_transcribe_reports_quota(): ...                   # trial_remains_num surfaced
def test_stats_counts_live_sources(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement** in `app/notebook.py` following the decisions above; keep every Telethon write inside `guarded(...)`.
- [ ] **Step 4:** Run `pytest tests/test_app_notebook_live.py tests/test_server_smoke.py -q` (PASS), full suite, ruff.
- [ ] **Step 5:** Commit `feat(mcp): live sources, Telegram search and caller-side answers in the notebook tools`.

### Task 6: Bot commands (`bot.py`)

**Files:**
- Modify: `src/telegram_notebook/bot.py`
- Create: `tests/test_live_bot.py`

**Interfaces:**
- Consumes: `LiveNotebook`, `telegram_client.resolve_entity`, existing `_connected_user`, `_user_client`, `_async_to_sync`.
- Produces: `NotebookBot._handle_live(chat_id, bot_user_id, args)`; `NotebookBot._live_results(user, bot_user_id, query, source, tag, top_k) -> list[SearchResult]` (returns `[]` when the user is not connected or has no live sources and no `source`; never raises — failures are logged and yield `[]`).

- [ ] **Step 1: Write the failing tests** (the `_Probe` pattern from `tests/test_citations.py`, `probe.loop = asyncio.new_event_loop()`, `probe._user_client = lambda user: FakeLiveClient(...)`):

```python
def test_live_add_list_remove(): ...                 # replies mention the chat title; repo has / no longer has the row
def test_live_requires_connection(): ...             # "Please /connect first."
def test_search_includes_live_results(): ...         # reply contains the live hit text and its t.me link
def test_ask_passes_live_results_to_answer(): ...    # FakeSearch.generate_answer receives results whose first item is the live hit
def test_search_without_live_sources_is_unchanged(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement.** Route `/live` in `_handle_command`; in `_search` and `_ask_brain` prepend `_live_results(...)` to the indexed results and keep the first 5; add `/live add|list|remove <chat> — read a chat live from Telegram (nothing is copied)` to the help text next to `/sources`.
- [ ] **Step 4:** Run the file and the full suite (PASS), ruff.
- [ ] **Step 5:** Commit `feat(bot): /live sources and live results in /search and /ask`.

### Task 7: Deployment and documentation

**Files:**
- Modify: `docker-compose.yaml`, `.env.example`, `README.md`, `README.fa.md`, `CLAUDE.md`

- [ ] **Step 1:** `docker-compose.yaml`: service `mcp` — same image and volume, `command: ["python", "server.py"]`, `expose: ["8000"]`, environment from the shared anchor plus `TG_API_ID: ${TG_API_ID:-${TELEGRAM_API_ID:-}}`, `TG_API_HASH: ${TG_API_HASH:-${TELEGRAM_API_HASH:-}}`, `PUBLIC_BASE_URL: ${PUBLIC_BASE_URL:-}`, `APP_SECRET_KEY: ${APP_SECRET_KEY:-}`, `MCP_PORT: 8000`, and a healthcheck on `http://127.0.0.1:8000/healthz`. The shared anchor gains the three `NOTEBOOK_LIVE_*` variables and `NABUGATE_*`.
- [ ] **Step 2:** `.env.example`: a "MCP server" section (`TG_API_ID`, `TG_API_HASH`, `PUBLIC_BASE_URL`, `APP_SECRET_KEY`, `ALLOWED_PHONES`) and a "Live notebook" section (the three `NOTEBOOK_LIVE_*` with their defaults and one line each).
- [ ] **Step 3:** `README.md` and `README.fa.md`: a section "Live sources vs indexed sources" (what each stores, what each costs, the limits: lexical search, Telegram's transcription quota) and a section "MCP server" (run command, the four required variables, the tool families). `CLAUDE.md` layout list: add `app/` + `server.py` and the lint command.
- [ ] **Step 4:** Run `docker compose config -q` if Docker is available (otherwise parse the file with PyYAML and assert the `mcp` service exists), the full suite and ruff.
- [ ] **Step 5:** Commit `docs: MCP server and live notebook; compose service for the server`.
