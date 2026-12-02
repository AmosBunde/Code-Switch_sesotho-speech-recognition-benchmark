"""Text normalization shared by references and model outputs.

The reference transcripts carry annotation marks that no speech model will
produce, so they must be removed before scoring:

* A period marks a change of language, not the end of a sentence
  (``well. e tlo. depend. -a ka di. sales. tsa hau.``).
* A token that starts with a hyphen is a Sesotho suffix spoken on the end of
  the preceding English word (``depend. -a`` is said "dependa").
* A token that ends with a hyphen is a cut-off word or a prefix (``di-.``).
* Apostrophes mark elided vowels (``k'o``, ``moradi'a``) and English
  contractions (``don't``).

Model outputs go through the same character-level rules, so neither model is
favored by the choice of rules.
"""

from __future__ import annotations

import re
import unicodedata

from num2words import num2words

_APOSTROPHES = "'’‘`´ʼ"
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NOT_WORD = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def _spell_number(match: re.Match[str]) -> str:
    text = match.group(0).replace(",", "")
    try:
        value = float(text) if "." in text else int(text)
    except ValueError:
        return " "
    return " " + num2words(value).replace("-", " ").replace(",", "") + " "


def strip_accents(text: str) -> str:
    """Remove diacritics (``š`` becomes ``s``); the references use none."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    """Normalize free text (a model output) to lower-case words.

    Lower-cases, spells out digits, removes apostrophes and hyphens inside
    words (``don't`` to ``dont``, ``e-mails`` to ``emails``), and drops all
    other punctuation.
    """
    text = strip_accents(text.lower())
    text = text.replace("%", " percent ")
    text = _NUMBER.sub(_spell_number, text)
    for mark in _APOSTROPHES:
        text = text.replace(mark, "")
    # A hyphen with a letter on both sides joins; any other hyphen separates.
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", "", text)
    text = _NOT_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_COMPOUND_NUMBER = re.compile(rf"\b({_TENS})-([a-z]+)\b")


def split_reference(raw: str, suffix: str = "join") -> list[list[str]]:
    """Split a raw reference into language segments of normalized words.

    ``suffix="join"`` attaches a hyphen-led suffix to the word before it
    (``depend. -a`` gives ``dependa``), which is how it is spoken.
    ``suffix="split"`` keeps the suffix as its own word; it is offered only to
    measure how much the choice changes the scores.

    A joined word is returned in the segment of its stem, and marked by a
    trailing ``+`` so the caller can label it as a mixed-language word.

    A segment that held nothing but a joined suffix is returned as an empty
    list, not dropped: the caller needs it to keep the languages alternating.
    """
    if suffix not in ("join", "split"):
        raise ValueError("suffix must be 'join' or 'split'")
    raw = _COMPOUND_NUMBER.sub(r"\1 \2", raw.lower())
    segments: list[list[str]] = []
    for part in raw.split("."):
        words: list[str] = []
        for token in part.split():
            is_suffix = token.startswith("-")
            if "-" in token.strip("-") and not is_suffix:
                # English stem with a Sesotho ending written in one token
                # (``sort-ile``) or a hyphenated English word (``e-mails``).
                stem, ending = token.strip("-").split("-", 1)
                mixed = _is_sesotho_ending(ending)
                word = normalize_text(stem + ending)
                if word:
                    words.append(word + ("+" if mixed else ""))
                continue
            word = normalize_text(token)
            if not word:
                continue
            if is_suffix and suffix == "join":
                target = words if words else (segments[-1] if segments else None)
                if target:
                    target[-1] = target[-1].rstrip("+") + word + "+"
                    continue
            words.append(word)
        if words or part.strip():
            segments.append(words)
    return segments


_SESOTHO_ENDINGS = {"a", "e", "ile", "ang", "eng", "nyana", "ela", "isa"}


def _is_sesotho_ending(ending: str) -> bool:
    return ending in _SESOTHO_ENDINGS


# --- Optional spelling fold -------------------------------------------------
# Sesotho is written two ways: the Lesotho spelling (``oena``, ``ea``,
# ``hau``, ``li``) and the South African spelling (``wena``, ``ya``, ``hao``,
# ``di``). The references mix both. This fold maps the commonest differences
# onto one form so that a correct word in the other spelling is not counted
# as an error. It is approximate and is used only for a sensitivity check.

_WORD_FOLD = {
    "ea": "ya", "oa": "wa", "oena": "wena", "eona": "yona", "ena": "yena",
    "hau": "hao", "u": "o", "oo": "o",
    "li": "di", "eo": "yo",
}
_CHAR_FOLD = [
    (re.compile(r"oe(?=[a-z])"), "we"),
    (re.compile(r"oa(?=[a-z])"), "wa"),
    (re.compile(r"(?<=[a-z])ea\b"), "ya"),
    (re.compile(r"(?<=[a-z])oa\b"), "wa"),
    (re.compile(r"tsh|tš|ch"), "tsh"),
    (re.compile(r"\bli(?=[a-z])"), "di"),
    (re.compile(r"kh"), "kg"),
]


def fold_spelling(text: str) -> str:
    """Map Lesotho and South African spellings onto one form (approximate)."""
    out: list[str] = []
    for word in text.split():
        word = _WORD_FOLD.get(word, word)
        if " " not in word:
            for pattern, replacement in _CHAR_FOLD:
                word = pattern.sub(replacement, word)
        out.append(word)
    return " ".join(out)
