"""Text logic for live (Telegram-native) search. Pure functions, no I/O.

Telegram's own search is lexical and matches words, so a question typed in
natural language finds nothing if it is sent as-is. This module turns a
question into the handful of short queries worth sending, and scores what comes
back.

Persian is written several ways: the same word appears with Arabic or Persian
code points (ي/ی, ك/ک), with or without the zero-width non-joiner, and with
three sets of digits. Two rules follow, and they are different rules:

* What is *sent* to Telegram is the word as it was typed, then its other
  spellings as further queries. Telegram is not known to fold any of these, so
  a folded word may match nothing at all.
* What is *compared* here (scoring, stop words, de-duplication) is folded with
  ``normalize``, which is lossy on purpose and never leaves this process.
"""

from __future__ import annotations

import re

_FOLD = str.maketrans({
    "ي": "ی", "ى": "ی", "ئ": "ی",
    "ك": "ک",
    "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ؤ": "و",
    "\u200c": " ",  # zero-width non-joiner
    "\u200b": " ", "\u200d": "", "\u00a0": " ",
    "\u0640": "",  # tatweel
    **{chr(0x06F0 + i): str(i) for i in range(10)},  # Persian digits
    **{chr(0x0660 + i): str(i) for i in range(10)},  # Arabic-Indic digits
})
_DIACRITICS = re.compile("[\u064b-\u065f\u0670]")
_SPACE = re.compile(r"\s+")
_ZWNJ = "\u200c"
_TOKEN = re.compile(r"#?[\w\u200c]+")  # over the text as typed: the non-joiner is part of a word
_NON_WORD = re.compile(r"\W+")

_TO_ARABIC = str.maketrans({"ی": "ي", "ک": "ك"})
_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک"})
_ASCII_DIGITS = "0123456789"
_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_TO_PERSIAN_DIGITS = str.maketrans(_ASCII_DIGITS, _PERSIAN_DIGITS)
_TO_ASCII_DIGITS = str.maketrans(_PERSIAN_DIGITS + "٠١٢٣٤٥٦٧٨٩", _ASCII_DIGITS * 2)
# Plural endings that are written attached, or after a non-joiner, or after a space.
_PLURAL_ENDINGS = ("هایی", "های", "ها")
_MIN_STEM = 3

_MAX_PHRASE_TERMS = 4
_VARIANT_BONUS = 0.1
_VARIANT_BONUS_CAP = 0.3
_PHRASE_BONUS = 0.5
_RECENCY_BONUS = 0.1
_RECENCY_DAYS = 365.0


def normalize(text: str) -> str:
    """Fold spelling variants so two renderings of one word compare equal.

    For matching and scoring only: never used to change what is shown.
    """
    folded = _DIACRITICS.sub("", (text or "").translate(_FOLD)).lower()
    return _SPACE.sub(" ", folded).strip()


_STOP_WORDS = frozenset(normalize(w) for w in (
    # Persian
    "و در به از که را با این آن برای تا است هست بود شد شود می نمی ها های ای هم یا اما اگر هر یک "
    "چه چی چرا چطور چگونه چقدر چند کجا کی کدام آیا من تو او ما شما آنها ایشان خود نیز بر هیچ همه "
    "باید دارد دارند داشت کرد کردن کنم کنید کند کنند شده بوده باشد نیست هستند بودند روی زیر بین "
    "پس پیش درباره مورد طور خیلی فقط دیگر همین همان آنجا اینجا مثل بی ولی وقتی چون لطفا بگو بده کن "
    # Arabic
    "في من على إلى عن أن إن كان هذا هذه ذلك التي الذي ما ماذا هل كيف لماذا متى أين مع أو ثم قد "
    "لا لم لن هو هي هم نحن أنا أنت كل بعض عند حتى إذا "
    # English
    "a an the is are was were be been of in on at to for with by from and or but not this that "
    "these those it its as what which who whom when where why how do does did can could should "
    "would will i you he she we they me my your our their about there here any some than then so "
    "if into over under more most very just also tell show give find please"
).split())


def keywords(query: str) -> list[str]:
    """The terms of a question worth searching for: as typed, in order, without repeats.

    A term is dropped when all it amounts to, once folded, is stop words or
    single characters. Two spellings of one word count as the same term.
    """
    seen: set[str] = set()
    out: list[str] = []
    for token in _TOKEN.findall(query or ""):
        token = token.strip(_ZWNJ)
        folded = normalize(token)
        parts = folded.lstrip("#").split()
        if not parts or all(len(part) < 2 or part in _STOP_WORDS for part in parts):
            continue
        if folded in seen:
            continue
        seen.add(folded)
        out.append(token)
    return out


def contains(haystack: str, term: str) -> bool:
    """Whether ``term`` occurs in ``haystack`` once both are folded.

    Tried a second time ignoring spaces, because one writer types "کتاب‌ها",
    another "کتابها" and a third "کتاب ها". That second match has to start
    where a word starts: otherwise "ماه" would be found inside "شما هم".
    """
    needle = normalize(term.lstrip("#"))
    if not needle:
        return False
    text = normalize(haystack)
    if needle in text:
        return True
    joined = needle.replace(" ", "")
    words = text.split()
    return any("".join(words[i:i + len(joined)]).startswith(joined) for i in range(len(words)))


def hashtag(tag: str) -> str:
    """A tag as Telegram writes hashtags: ``#`` then word characters only."""
    body = _NON_WORD.sub("_", (tag or "").strip().lstrip("#")).strip("_")
    return f"#{body}" if body else ""


def _alternates(term: str) -> list[str]:
    """Other ways the same word is written, most likely first. Never includes ``term`` itself."""
    out: list[str] = []

    def add(candidate: str) -> None:
        candidate = candidate.strip()
        if candidate and candidate != term and candidate not in out:
            out.append(candidate)

    # The commonest mismatch by far: the Arabic and Persian code points for yeh and kaf.
    add(term.translate(_TO_ARABIC))
    add(term.translate(_TO_PERSIAN))
    if _ZWNJ in term:
        add(term.replace(_ZWNJ, ""))
        add(term.replace(_ZWNJ, " "))
    else:
        # A plural typed without the non-joiner cannot match one typed with it as
        # a word, but Telegram matches prefixes, so the stem finds both.
        for ending in _PLURAL_ENDINGS:
            if term.endswith(ending) and len(term) - len(ending) >= _MIN_STEM:
                add(term[: -len(ending)])
                break
    add(normalize(term))  # the lossy fold (آ→ا, ئ→ی, diacritics): how many people type it anyway
    add(term.translate(_TO_ASCII_DIGITS))
    add(term.translate(_TO_PERSIAN_DIGITS))
    return out


def query_variants(
    query: str,
    *,
    extra: list[str] | None = None,
    tag: str | None = None,
    max_variants: int = 6,
) -> list[str]:
    """The strings actually sent to Telegram for one question, best first.

    The order matters because a caller with many chats can only afford the
    first one or two per chat:

    1. the question's longest keyword, as typed: the query most likely to find
       anything, and never displaced by what the caller added;
    2. the caller's first phrase (the calling model is the one that knows the
       synonyms);
    3. that keyword's other spelling (ي/ی, ك/ک), so that without caller phrases
       a message typed the other way is found on just two requests per chat;
    4. the caller's remaining phrases;
    5. all the keywords together, the most precise query when few enough for
       one message to hold them;
    6. the remaining keywords with their other spellings, then every rarer
       alternate (non-joiner forms, plural stems, folded spelling, digits).
    """
    terms = keywords(query)
    singles = sorted(terms, key=len, reverse=True)
    extras = [phrase.strip() for phrase in (extra or []) if phrase and phrase.strip()]
    alternates = {term: _alternates(term) for term in singles}

    candidates: list[str] = []
    candidates.extend(singles[:1])
    candidates.extend(extras[:1])
    if singles:
        candidates.extend(alternates[singles[0]][:1])
    candidates.extend(extras[1:])
    if 2 <= len(terms) <= _MAX_PHRASE_TERMS:
        candidates.append(" ".join(terms))
    for term in singles[1:]:
        candidates.append(term)
        candidates.extend(alternates[term][:1])
    for term in singles:
        candidates.extend(alternates[term][1:])

    tag_text = hashtag(tag) if tag else ""
    if tag_text:
        candidates = [f"{c} {tag_text}" for c in candidates] or [tag_text]

    variants: list[str] = []
    for candidate in candidates:
        if candidate not in variants:
            variants.append(candidate)
    return variants[:max_variants]


def score(text: str, *, terms: list[str], phrase: str, matched: int, age_days: float | None) -> float:
    """How well one message answers a query. Zero when no term occurs in it."""
    wanted = [term for term in terms if normalize(term.lstrip("#"))]
    if not wanted:
        return 0.0
    coverage = sum(1 for term in wanted if contains(text, term)) / len(wanted)
    if coverage == 0:
        return 0.0
    needle = normalize(phrase)
    phrase_bonus = _PHRASE_BONUS if " " in needle and needle in normalize(text) else 0.0
    variant_bonus = min(_VARIANT_BONUS_CAP, _VARIANT_BONUS * max(0, matched - 1))
    recency = 0.0
    if age_days is not None:
        recency = _RECENCY_BONUS * max(0.0, 1.0 - max(0.0, age_days) / _RECENCY_DAYS)
    return coverage + phrase_bonus + variant_bonus + recency
