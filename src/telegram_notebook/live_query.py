"""Text logic for live (Telegram-native) search. Pure functions, no I/O.

Telegram's own search is lexical and matches whole words, so a question typed
in natural language finds nothing if it is sent as-is. This module turns a
question into the handful of short queries worth sending, and scores what comes
back. It also folds the spellings Persian text is written in: the same word
appears with Arabic or Persian code points (ي/ی, ك/ک), with or without the
zero-width non-joiner, and with three different sets of digits.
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
_TOKEN = re.compile(r"#?\w+")
_NON_WORD = re.compile(r"\W+")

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
    """The terms of a question worth searching for, in order, without repeats."""
    seen: set[str] = set()
    out: list[str] = []
    for token in _TOKEN.findall(normalize(query)):
        bare = token.lstrip("#")
        if len(bare) < 2 or bare in _STOP_WORDS or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def hashtag(tag: str) -> str:
    """A tag as Telegram writes hashtags: ``#`` then word characters only."""
    body = _NON_WORD.sub("_", (tag or "").strip().lstrip("#")).strip("_")
    return f"#{body}" if body else ""


def _arabic_spelling(term: str) -> str:
    return term.replace("ی", "ي").replace("ک", "ك")


def query_variants(
    query: str,
    *,
    extra: list[str] | None = None,
    tag: str | None = None,
    max_variants: int = 6,
) -> list[str]:
    """The strings actually sent to Telegram for one question, best first.

    Caller-supplied phrases come first (the calling model is the one that knows
    the synonyms). Then the longest keyword alone, which is the query most
    likely to find anything; then all the keywords together, which is the most
    precise when few enough for one message to hold them; then the remaining
    keywords, longest first. The order matters because a caller with many
    chats can only afford the first one or two per chat. A keyword that can be
    written with Arabic code points is also sent that way, because Telegram
    does not fold them.
    """
    terms = keywords(query)
    singles = sorted(terms, key=len, reverse=True)
    candidates: list[str] = [phrase.strip() for phrase in (extra or []) if phrase and phrase.strip()]
    candidates.extend(singles[:1])
    if 2 <= len(terms) <= _MAX_PHRASE_TERMS:
        candidates.append(" ".join(terms))
    for term in singles:
        candidates.append(term)
        candidates.append(_arabic_spelling(term))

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
    haystack = normalize(text)
    wanted = [normalize(term.lstrip("#")) for term in terms]
    wanted = [term for term in wanted if term]
    if not wanted:
        return 0.0
    coverage = sum(1 for term in wanted if term in haystack) / len(wanted)
    if coverage == 0:
        return 0.0
    needle = normalize(phrase)
    phrase_bonus = _PHRASE_BONUS if " " in needle and needle in haystack else 0.0
    variant_bonus = min(_VARIANT_BONUS_CAP, _VARIANT_BONUS * max(0, matched - 1))
    recency = 0.0
    if age_days is not None:
        recency = _RECENCY_BONUS * max(0.0, 1.0 - max(0.0, age_days) / _RECENCY_DAYS)
    return coverage + phrase_bonus + variant_bonus + recency
