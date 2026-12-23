# Telegram live notebook — design

Date: 2026-12-23. Status: approved by the owner in conversation (approach
"live + optional index"). This is project 1 of 2; the Instagram notebook with
high-accuracy Persian transcription is a separate design that builds on the
same engine afterwards.

## Intent

Finish this repo so the notebook works end to end, and make its normal mode
cost us close to nothing by letting Telegram be the database.

Today every imported message costs us: a media download, a transcription call,
an OCR call, one embedding call per chunk, a stored 1536-wide vector, and an
LLM call per answer. The owner's instruction is to use Telegram's own data so
the cost on our side is minimal. Telegram already stores every message, already
has full-text search, and already transcribes voice messages. The model that
calls our MCP tools (Claude, ChatGPT, ...) can already write the answer.

So the default becomes: we keep a pointer to a chat, Telegram does the search,
Telegram does the transcription, and the calling model does the reasoning.

## Goals

1. **Live sources.** A chat can be added to a notebook as a pointer only
   (chat id, title, username, kind). No message is copied, chunked or embedded.
2. **Live search.** `notebook_search` and `notebook_ask` query Telegram's own
   server-side search through the user's connected session, for the notebook's
   live sources, for one ad-hoc chat, or across every chat of the account.
3. **No implicit AI spend.** In live mode no tool makes an embedding,
   transcription or LLM call unless the caller explicitly asks for the server
   to do it.
4. **Telegram-native transcription.** A voice message or video note can be
   turned into text with Telegram's own `messages.transcribeAudio`, and the
   result is cached so the account's quota is never spent twice on one message.
5. **Notes live in Telegram.** `notebook_save_note` writes the note to the
   user's Saved Messages with hashtags instead of into our database.
6. **The MCP server in this repo actually ships.** `server.py` + `app/` get
   their dependencies, a compose service, env documentation, CI and tests.
7. The existing import + embedding path keeps working, unchanged, as an
   explicit opt-in ("index" mode) for sources where semantic search is wanted.

## Non-goals

- Semantic (vector) search over live sources. Live search is lexical.
- A web-dashboard UI for live sources (`telegram_notebook/main.py`).
- Server-side (paid) transcription on demand. That arrives with the Instagram
  project's accurate transcription pipeline.
- Porting to the upstream project. The change is kept inside the engine
  package and `app/notebook.py`, which are the files the two repos share, so
  the port is a file copy done as a follow-up.
- Removing or rewriting the import pipeline.

## Anti-goals

- A live-mode call that silently triggers an embedding, LLM or transcription
  request. If the feature works but does that, it has failed.
- Copying message bodies into our database in live mode. The only things we
  persist are source pointers and the text of Telegram's own transcripts.
- Answers presented without the message link they came from.

## Constraints

- Python 3.11, Telethon 1.42 (TL layer 216). `ruff check` and `pytest -q` must
  pass; tests use no network and no real credentials.
- Telegram search is lexical and matches whole words; a natural-language
  question sent verbatim returns nothing. Persian text in the wild mixes Arabic
  and Persian code points (ي/ی, ك/ک) and uses the zero-width non-joiner
  inconsistently.
- Telegram rate-limits search (FloodWait). One user question must not fan out
  into an unbounded number of requests.
- `messages.transcribeAudio` works on voice messages and video notes only.
  Accounts without Premium get a small weekly trial quota; the reply reports
  what remains. A transcription may come back `pending` and finish through an
  `UpdateTranscribedAudio` update.
- `app/` is a snapshot of the upstream project's `app/`. Edits there are limited to
  `app/notebook.py` so the two stay comparable.
- Deploys happen on push to `main`; work goes on a branch with a PR.

## Approaches considered

1. **Live from Telegram, index optional (chosen).** Pointer-only sources,
   Telegram search, Telegram transcription, caller-side answers. The existing
   import path stays for sources the user explicitly indexes. Near-zero cost,
   nothing to keep in sync, works the moment a chat is added. Trade-off:
   lexical search only, bounded by Telegram's rate limits.
2. **Live only, delete the import path.** Simplest and cheapest, but throws
   away semantic search, topics and the offline export, which already work and
   cost nothing while unused.
3. **Keep importing, but for free.** Copy text into SQLite with a local
   full-text index, no embeddings, no AI. Faster and better-ranked search, but
   it still copies every message to our side, needs an import before anything
   works, and is not "Telegram's own data".

The owner picked 1.

## Design

### Vocabulary

- **Source** — a chat attached to one account's notebook.
- **Live source** — pointer only; read from Telegram at question time.
- **Indexed source** — imported and embedded by the existing pipeline.
- **Owner** — the Telegram user id of the connected account, as today.

### Engine (`src/telegram_notebook/`)

`live_query.py` — pure functions, no I/O.

- `normalize(text)`: lower-case; fold ي→ی, ك→ک, ة→ه, أ/إ/آ/ٱ→ا, ؤ→و, ئ→ی;
  drop Arabic diacritics and tatweel; turn the zero-width non-joiner into a
  space; map Persian and Arabic digits to ASCII; collapse whitespace. Used for
  matching and scoring only, never to change what is shown.
- `keywords(query)`: split into terms, drop a small built-in Persian, Arabic
  and English stop-word list and one-character terms, keep order, de-duplicate.
  A leading `#` on a term is kept (hashtags are searched as hashtags).
- `query_variants(query, extra=None, tag=None, max_variants=6)`: the list of
  strings actually sent to Telegram. In order: each caller-supplied phrase in
  `extra`; the full keyword set joined by spaces when it has 2–4 terms; then
  single keywords, longest first. For a keyword containing ی or ک also emit its
  Arabic-code-point spelling. When `tag` is given, ` #tag` is appended to every
  variant, and `#tag` alone is used when the query has no keywords. Result is
  de-duplicated and cut to `max_variants`.
- `score(hit_text, terms, phrase, matched_variants, age_days)`: fraction of
  query terms present in the normalized text (weight 1.0), plus 0.5 if the
  normalized keyword phrase occurs contiguously, plus 0.1 per additional
  variant that returned the same message (capped at 0.3), plus a recency bonus
  of up to 0.1 that decays to zero at one year.
- `rank(hits, ...)`: de-duplicate by `(chat_id, message_id)`, score, sort by
  score then date, both descending.

`live_telegram.py` — everything that touches Telethon; the client is always
passed in so tests use a fake.

- `LiveHit` dataclass: `chat_id, message_id, date, text, sender, source_title,
  source_username, url, media_kind, matched` (the variants that found it).
- `message_text(message)`: the text Telegram already holds for a message —
  body or caption, plus, when present, the file name, the link preview title
  and description, and a poll's question and options, each on its own line.
- `message_url(entity, message_id)`: `https://t.me/<username>/<id>` for public
  chats, `https://t.me/c/<channel id>/<id>` for private channels and
  supergroups, `None` for basic groups and private chats.
- `search_chat(client, entity, q, limit, since, until)` and
  `search_global(client, q, limit, since, until)`.
- `fetch_context(client, entity, message_id, before, after)`: neighbouring
  messages around a hit, oldest first.
- `native_transcribe(client, entity, message_id, wait_seconds=20)`: calls
  `messages.TranscribeAudioRequest`. If the reply is `pending`, waits for the
  matching `UpdateTranscribedAudio` (by `transcription_id`) up to
  `wait_seconds`. Returns `{status, text, trial_remains_num,
  trial_remains_until}` where status is one of `done`, `pending`,
  `premium_required`, `not_voice`, `failed`. Never raises for those cases.

`live.py` — `LiveNotebook(repository, settings)`, the orchestration.

- Source management over the repository (below).
- `search(client, owner_id, query, *, extra, source_entities, scope, tag,
  top_k, since, until, context)`:
  - `scope="notebook"` (default) searches the owner's live sources, or only
    the ones passed in `source_entities`.
  - `scope="all_chats"` uses global search and ignores the source list.
  - Request budget: at most `live_max_calls` (default 24) Telegram search
    requests per question. With N sources, the number of variants used is
    `max(1, budget // N)`. Above 12 sources the notebook scope is served by
    global search with the results filtered to the source set, and the response
    carries a warning naming any source that global search cannot see (a public
    channel the account has not joined).
  - At most 3 requests in flight. A FloodWait of up to
    `live_floodwait_seconds` (default 15, deliberately shorter than the write
    cap `TG_FLOODWAIT_CAP`, because a search that sleeps for most of a minute
    outlives the caller's patience) is slept through once; a longer one stops
    the fan-out and the partial result is returned with a warning that says
    how long to wait.
  - Results of each `(owner, chat, variant, limit, since, until)` request are
    kept in memory for `live_cache_seconds` (default 120).
  - Cached native transcripts whose text contains a query term are merged in as
    hits, since Telegram's search cannot see inside audio.
  - `context` neighbours are fetched only for the final `top_k` hits.
- `transcribe(client, owner_id, entity, message_id)`: cache lookup, then
  `native_transcribe`, then cache store on `done`.

### Storage (`db.py`)

Two small tables, created by `Repository.init()` like the others.

- `live_sources(id, owner_id, chat_id, ref, title, username, kind, joined,
  added_at, UNIQUE(owner_id, chat_id))`. `ref` is what is handed back to
  Telethon to resolve the chat (`@username` when there is one, otherwise the
  numeric id). `joined` records, at the time the source was added, whether the
  account is a member; it is what lets the global-search path name the sources
  it cannot see without spending a request per source.
- `native_transcripts(owner_id, chat_id, message_id, text, created_at,
  PRIMARY KEY(owner_id, chat_id, message_id))`.

Repository methods: `add_live_source`, `list_live_sources`,
`remove_live_source`, `get_native_transcript`, `save_native_transcript`,
`search_native_transcripts`.

Settings gain `live_max_calls` (`NOTEBOOK_LIVE_MAX_CALLS`, default 24),
`live_cache_seconds` (`NOTEBOOK_LIVE_CACHE_SECONDS`, default 120) and
`live_floodwait_seconds` (`NOTEBOOK_LIVE_FLOODWAIT_SECONDS`, default 15).

`SearchService.search` returns an empty list before making any embedding call
when the owner has no indexed sources, so a notebook that is live-only never
pays for a query embedding, from the MCP tools or from the bot.

### MCP tools (`app/notebook.py`)

New:

- `notebook_add_source(chat, mode="live", limit=None)`. `live` stores the
  pointer and returns immediately. `index` queues the existing import job,
  exactly as `notebook_import_chat(wait=False)` does.
- `notebook_transcribe(chat, message_id)`. Telegram-native transcription with
  the cache. The reply includes the remaining trial quota when Telegram reports
  one, and for `premium_required` says plainly that the quota is used up.

Changed:

- `notebook_sources`: one list; every row carries `mode` (`live` or `index`).
- `notebook_delete_source`: removes a live pointer if the reference matches
  one, otherwise deletes indexed data as before. Deleting a live source deletes
  nothing in Telegram.
- `notebook_search(query, keywords=None, source=None, tag=None, top_k=8,
  scope="notebook", since=None, until=None, context=0)`. `keywords` is a list
  of extra phrases or synonyms the calling model wants tried; this is how
  query expansion gets done without a server-side model. `source` may name a
  chat that is not in the notebook, which searches that chat ad hoc. Live and
  indexed results are returned together, each with `origin` (`telegram_live`
  or `index`). The indexed search — and therefore the query embedding call —
  is skipped entirely when the owner has no indexed sources, or when `source`
  names a live source or `scope="all_chats"`.
- `notebook_ask(..., answer_with="caller")`. Default `caller`: return numbered
  passages `[1]..[n]` with source, date, sender and link, plus a short
  instruction telling the calling model to answer only from them and cite as
  `[n]`. No server LLM call. `answer_with="server"` keeps today's behaviour
  (server LLM writes the answer) and is refused with a clear message when no
  LLM is configured. Context default is 2 neighbours for groups and private
  chats, 0 for broadcast channels.
- `notebook_summarize(..., answer_with="caller", limit=60)`. For a live source
  the material is its newest `limit` messages, read from Telegram. `caller`
  returns the material and an instruction; `server` runs the existing LLM
  summary over it.
- `notebook_save_note(text, title=None, url=None, tags=None,
  store="telegram")`. `telegram` sends one message to the account's Saved
  Messages: title, text, optional link, then `#notebook` and one hashtag per
  tag. It also makes sure Saved Messages is a live source of the notebook, so
  the note is found by search. `store="index"` keeps today's database note.
- `notebook_stats` also reports the number of live sources.

Unchanged: import jobs, `notebook_index_messages`, topics, timeline, recent,
export, tags and rules. They act on indexed sources only, and their
descriptions say so.

### Telegram bot (`bot.py`)

- `/live add <chat>`, `/live list`, `/live remove <chat>` for a connected user.
- `/search` and `/ask` include live results when the user has a connected
  session and at least one live source. Live hits are converted to the
  existing `SearchResult`, so answer generation and citation rendering are
  reused as they are. `/ask` in the bot still uses the configured LLM, because
  there is no calling model there; retrieval is what became free.
- `/help` lists the new command.

### Shipping the MCP server

- `requirements.txt` and `pyproject.toml`: add `mcp` and `cryptography`.
- `docker-compose.yaml`: an `mcp` service running `python server.py`, with
  `TG_API_ID`, `TG_API_HASH`, `PUBLIC_BASE_URL`, `APP_SECRET_KEY`, sharing the
  data volume, exposing 8000 on the internal network like `web`.
- `.env.example`: a section for those variables and the two live settings.
- CI: `ruff check` also covers `app/` and `server.py`. Because `app/` is a
  snapshot kept comparable with the upstream project, the purely stylistic rule
  families (`UP`, `I`) are ignored for those paths; `E`, `F` and `B` apply.
- `pytest` gets `.` on its path so tests can import `app`.
- `README.md` and `README.fa.md`: a section on the MCP server and on live
  versus indexed sources. `CHANGELOG.*.md` are generated and are not edited.

### Error handling

Every tool keeps the existing `{"ok": false, "error": ...}` envelope. Partial
live results are a success with a `warnings` list, never an error. A source
that can no longer be resolved (left the chat, username changed) is reported
in `warnings` by title and skipped; it is not removed automatically.

### Testing

- Pure tests for normalization, keyword extraction, variants, scoring, URLs
  and message text, including Persian cases (ي/ی, ك/ک, ZWNJ, digits).
- Fake-client tests for chat search, global search, context, the request
  budget, the cache, FloodWait handling and native transcription (immediate,
  pending-then-update, quota exhausted, not a voice message).
- Repository tests for both tables.
- `app/notebook.py` tests with a fake pool and a temporary database: add,
  list and delete a live source; search merges origins and skips the embedding
  call when nothing is indexed; ask returns passages without calling the LLM;
  save note sends to Saved Messages.
- Bot tests for `/live` and for `/search` including live results.

## Left to the builder

Exact stop-word lists, the wording of tool descriptions and bot replies,
module-internal helper names, and how the fake Telethon client is shaped in
tests.

## Amendments after the builder check

A reviewer read this document against the code before planning. These are the
resulting decisions; where they differ from the text above, they win. All were
settled by the implementer (none needed the owner).

1. **Locators, not only links.** Private chats, basic groups and Saved Messages
   have no `t.me` link. Every passage and result therefore carries `chat_id`
   and `message_id` and the source title, plus `url` when Telegram has a link.
   The anti-goal reads: no answer without a locator for the message it came
   from.
2. **No resolve requests at search time.** `live_sources` also stores
   `peer_type` (`user`, `chat`, `channel`, `self`), `bare_id` and the peer's
   `access_hash` for the owning account. Searches build the input peer from
   the row, so a cold client (every bot command, every server restart) does
   not call `contacts.ResolveUsername` once per source, which Telegram limits
   tightly. The access hash is a pointer detail, not message content. A source
   whose stored peer no longer opens is skipped with a warning.
3. **FloodWait.** Telethon itself sleeps through any wait up to its
   `flood_sleep_threshold` (60 s by default), so those never reach our code.
   For the duration of a live search the client's threshold is lowered to
   `live_floodwait_seconds` (15) and restored afterwards: short waits are still
   slept through by Telethon, longer ones surface, stop the fan-out, and the
   partial result is returned with the warning. There is no retry logic of our
   own.
4. **A chat that is both live and indexed** is searched through the index
   only; the live fan-out skips it. Live and indexed results are not merged
   into one ranking (their scores are not comparable): each origin contributes
   up to `top_k`, live first.
5. **`source` aliases.** `inbox`, `notes` and `forwarded` mean the indexed
   inbox, as before. `saved` and `me` now mean the account's Saved Messages,
   read live, because that is where notes go by default.
6. **`answer_with="server"`** is refused only when the configured provider
   needs a key that is not set. With the default local provider the request is
   attempted and the provider's own error is returned if it is unreachable.
7. **A transcription still pending after the wait** is returned as `pending`
   and not cached. Calling the tool again asks Telegram again, which returns
   the finished text. There is no persistent update listener.
8. **`notebook_summarize` with no `source`** draws from all live sources:
   `limit` is the total, split evenly with a floor of 5 messages per source;
   sources beyond `limit // 5` are left out and named in a warning.
9. **One import worker per database.** The bot and the MCP server can share a
   database file, and each starts a job worker that requeues "running" jobs at
   startup, so two processes can run one import twice and pay for it twice.
   The server skips its worker when `NOTEBOOK_JOB_WORKER=0`; the compose file
   sets that for the `mcp` service, since the `bot` service already runs one.
   Compose also gives every service the same `SECRETS_KEY`, without which the
   bot cannot read sessions the server stored.
10. The reply field is Telethon's `trial_remains_until_date`.
11. Dependencies: `mcp>=1.26.0,<2` (2.x renamed the server class the code is
    written against), `cryptography>=42`, `python-multipart>=0.0.9` (form
    parsing for the login pages) — the pins the upstream project runs on.
