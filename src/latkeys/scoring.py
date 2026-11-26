"""Grading of generations (HANDOFF §4.2).

A generation is correct when, after normalization, it *starts* with the answer
or with one of its aliases, ending on a word boundary.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SEPARATORS = re.compile(r"[-‐‑‒–—―/_]")
_WHITESPACE = re.compile(r"\s+")

# Two-letter aliases are dropped (see `clean_aliases`) because prefix matching
# turns them into false positives ("in the ..." would match the alias "in" of
# India). These two are kept: base models write "the US" / "the UK" all the time.
SHORT_ALIAS_WHITELIST = frozenset({"us", "uk"})
MIN_ALIAS_CHARS = 3


def normalize(text: str) -> str:
    """Lowercase, strip accents, drop punctuation and articles, collapse spaces.

    Hyphens, dashes and slashes become spaces ("nu-metal" -> "nu metal"); any
    other non-alphanumeric character is removed ("U.S.A." -> "usa").
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = _SEPARATORS.sub(" ", text)
    text = "".join(ch for ch in text if ch.isalnum() or ch.isspace())
    text = _ARTICLES.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def clean_aliases(answer: str, aliases: Iterable[str]) -> list[str]:
    """Return the accepted surface forms: the canonical answer first, then aliases.

    Aliases are deduplicated by normalized form. Aliases that normalize to fewer
    than `MIN_ALIAS_CHARS` characters are dropped unless whitelisted; this also
    removes emoji flags and empty strings. The canonical answer is always kept
    (unless it normalizes to the empty string, in which case the result is empty
    and the fact should be discarded).
    """
    out: list[str] = []
    seen: set[str] = set()
    canonical = normalize(answer)
    if canonical:
        out.append(answer.strip())
        seen.add(canonical)
    for alias in aliases:
        norm = normalize(alias)
        if not norm or norm in seen:
            continue
        if len(norm) < MIN_ALIAS_CHARS and norm not in SHORT_ALIAS_WHITELIST:
            continue
        seen.add(norm)
        out.append(alias.strip())
    return out


def starts_with_answer(normalized_generation: str, normalized_answer: str) -> bool:
    """Prefix match on a word boundary; both arguments already normalized."""
    if not normalized_answer:
        return False
    if not normalized_generation.startswith(normalized_answer):
        return False
    rest = normalized_generation[len(normalized_answer):]
    return rest == "" or rest[0] == " "


def is_correct(generation: str, answers: Sequence[str]) -> bool:
    """True if the generation starts with any accepted answer."""
    gen = normalize(generation)
    return any(starts_with_answer(gen, normalize(a)) for a in answers)


def matched_answer(generation: str, answers: Sequence[str]) -> str | None:
    """The first accepted answer the generation starts with, or None."""
    gen = normalize(generation)
    for a in answers:
        if starts_with_answer(gen, normalize(a)):
            return a
    return None


def answers_overlap(a: Sequence[str], b: Sequence[str]) -> bool:
    """True if a generation could be graded correct for both answer sets.

    Used to pick donor subjects in the transfer protocol: the two facts must have
    answers that cannot be confused, in either direction.
    """
    na = [normalize(x) for x in a]
    nb = [normalize(x) for x in b]
    for x in na:
        for y in nb:
            if starts_with_answer(x, y) or starts_with_answer(y, x):
                return True
    return False
