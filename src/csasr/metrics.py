"""Error rates for code-switched speech recognition.

Everything here works on normalized word lists. The word alignment is a plain
Levenshtein alignment written out in full so that each reference word can be
traced to what the model produced for it; that is what makes the per-language
and switch-point measures possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

HIT, SUB, DEL, INS = "hit", "sub", "del", "ins"


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int | None, int | None]]:
    """Align two word lists; return (operation, ref index, hyp index) steps.

    Ties are broken in a fixed order (match or substitute, then delete, then
    insert) so the alignment is the same on every run.
    """
    n, m = len(ref), len(hyp)
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(
                cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
                cost[i - 1, j] + 1,
                cost[i, j - 1] + 1,
            )
    steps: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            steps.append((HIT if ref[i - 1] == hyp[j - 1] else SUB, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            steps.append((DEL, i - 1, None))
            i -= 1
        else:
            steps.append((INS, None, j - 1))
            j -= 1
    return steps[::-1]


@dataclass
class ClipScore:
    """Counts for one clip; sums of these give corpus-level rates."""

    ref_words: int
    word_errors: int
    subs: int
    dels: int
    ins: int
    ref_chars: int
    char_errors: int
    # The same with spaces removed, so word-boundary mistakes do not count.
    ref_letters: int
    letter_errors: int
    # Per reference-word detail, one entry per reference word.
    word_ops: list[str]
    word_hyp: list[str]
    word_char_errors: list[int]
    inserted: list[str]


def score_clip(ref: Sequence[str], hyp: Sequence[str]) -> ClipScore:
    steps = align(ref, hyp)
    ops = [""] * len(ref)
    got = [""] * len(ref)
    inserted: list[str] = []
    for op, i, j in steps:
        if op == INS:
            inserted.append(hyp[j])
        else:
            ops[i] = op
            got[i] = hyp[j] if j is not None else ""
    char_errors = [edit_distance(r, h) for r, h in zip(ref, got)]
    ref_text, hyp_text = " ".join(ref), " ".join(hyp)
    subs, dels = ops.count(SUB), ops.count(DEL)
    return ClipScore(
        ref_words=len(ref),
        word_errors=subs + dels + len(inserted),
        subs=subs,
        dels=dels,
        ins=len(inserted),
        ref_chars=len(ref_text),
        char_errors=edit_distance(ref_text, hyp_text),
        ref_letters=len("".join(ref)),
        letter_errors=edit_distance("".join(ref), "".join(hyp)),
        word_ops=ops,
        word_hyp=got,
        word_char_errors=char_errors,
        inserted=inserted,
    )


def wer(scores: Sequence[ClipScore]) -> float:
    """Corpus word error rate: all word errors over all reference words."""
    return sum(s.word_errors for s in scores) / max(1, sum(s.ref_words for s in scores))


def cer(scores: Sequence[ClipScore]) -> float:
    """Corpus character error rate, spaces included."""
    return sum(s.char_errors for s in scores) / max(1, sum(s.ref_chars for s in scores))


def capped_wer(scores: Sequence[ClipScore]) -> float:
    """Word error rate with each clip's errors capped at its reference length.

    A model that loops on one clip can insert a hundred words and move the
    corpus rate by ten points. Capping makes the worst a clip can score "every
    word wrong", so one runaway output cannot dominate the total.
    """
    errors = sum(min(s.word_errors, s.ref_words) for s in scores)
    return errors / max(1, sum(s.ref_words for s in scores))


def letter_error_rate(scores: Sequence[ClipScore]) -> float:
    """Character error rate with spaces removed from both sides.

    It asks whether the right letters came out in the right order and ignores
    where the model put the word breaks. The gap between this and the ordinary
    character error rate is the cost of wrong word boundaries.
    """
    return sum(s.letter_errors for s in scores) / max(1, sum(s.ref_letters for s in scores))


def by_group(
    scores: Sequence[ClipScore],
    groups: Sequence[Sequence[str]],
    refs: Sequence[Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Error rates for reference words split by a label on each word.

    ``groups[k][i]`` is the label of reference word ``i`` in clip ``k`` (its
    language, or whether it sits next to a language switch).

    Two rates are returned for each label:

    * ``word_miss``: the share of reference words that were substituted or
      deleted. Insertions have no reference word, so they are not in it.
    * ``char_err``: character edits between each reference word and the word
      aligned to it, over reference characters. It gives partial credit for a
      near miss, which matters for Sesotho where spellings vary.
    """
    totals: dict[str, dict[str, float]] = {}
    for score, labels, ref in zip(scores, groups, refs):
        for op, label, word, cerr in zip(score.word_ops, labels, ref, score.word_char_errors):
            t = totals.setdefault(label, {"words": 0, "missed": 0, "chars": 0, "char_errors": 0})
            t["words"] += 1
            t["missed"] += op != HIT
            t["chars"] += len(word)
            t["char_errors"] += min(cerr, max(len(word), 1)) if op == DEL else cerr
    for t in totals.values():
        t["word_miss"] = t["missed"] / max(1, t["words"])
        t["char_err"] = t["char_errors"] / max(1, t["chars"])
    return totals


def letters_by_group(
    refs: Sequence[Sequence[str]],
    hyps: Sequence[Sequence[str]],
    groups: Sequence[Sequence[str]],
) -> dict[str, dict[str, float]]:
    """Letter error rate for each label, without relying on word alignment.

    The word-level rates in ``by_group`` need the model to put its word breaks
    in the right places; when it writes ``ketlatlo`` for ``ke tla tlo`` every
    word counts as wrong although every letter is right. Here the letters of
    the whole clip (spaces removed) are aligned to the letters of the output,
    and each reference letter carries the label of the word it came from. An
    extra letter is charged to the label of the reference letter before it.
    """
    totals: dict[str, dict[str, float]] = {}
    for ref, hyp, labels in zip(refs, hyps, groups):
        ref_letters = [ch for word in ref for ch in word]
        owner = [label for word, label in zip(ref, labels) for _ in word]
        hyp_letters = list("".join(hyp))
        for label in owner:
            totals.setdefault(label, {"letters": 0, "errors": 0})["letters"] += 1
        last = owner[0] if owner else None
        for op, i, _ in align(ref_letters, hyp_letters):
            if op == INS:
                if last is None:
                    continue
                totals[last]["errors"] += 1
            else:
                last = owner[i]
                totals[last]["errors"] += op != HIT
    for t in totals.values():
        t["letter_err"] = t["errors"] / max(1, t["letters"])
    return totals


def word_break_recall(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> dict[str, int]:
    """How many of the reference word breaks the output kept.

    Reference and output are aligned as character strings with single spaces
    between words. A reference space that lines up with an output space is
    kept; any other reference space is missed. Output spaces with no reference
    space behind them are counted as extra.
    """
    kept = missed = extra = 0
    for ref, hyp in zip(refs, hyps):
        ref_chars, hyp_chars = list(" ".join(ref)), list(" ".join(hyp))
        for op, i, j in align(ref_chars, hyp_chars):
            if i is not None and ref_chars[i] == " ":
                kept += op == HIT
                missed += op != HIT
            elif j is not None and hyp_chars[j] == " ":
                extra += 1
    return {"breaks": kept + missed, "kept": kept, "missed": missed, "extra": extra}


def switch_labels(langs: Sequence[str]) -> list[str]:
    """Label each word ``switch`` if a neighbor is in another language."""
    labels = []
    for i, lang in enumerate(langs):
        before = langs[i - 1] if i > 0 else lang
        after = langs[i + 1] if i + 1 < len(langs) else lang
        labels.append("switch" if (before != lang or after != lang) else "inside")
    return labels


def bootstrap(
    statistic: Callable[[np.ndarray], float],
    n_items: int,
    n_boot: int = 2000,
    seed: int = 0,
    clusters: Sequence | None = None,
) -> tuple[float, float]:
    """95% interval for a statistic of clip indices, by resampling.

    With ``clusters`` (one label per clip, here the speaker), whole speakers
    are resampled instead of clips, so that clips from one speaker are not
    treated as independent of each other.
    """
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    if clusters is None:
        for b in range(n_boot):
            values[b] = statistic(rng.integers(0, n_items, n_items))
    else:
        labels = np.asarray(clusters)
        names = np.unique(labels)
        members = {name: np.flatnonzero(labels == name) for name in names}
        for b in range(n_boot):
            chosen = rng.choice(names, len(names), replace=True)
            values[b] = statistic(np.concatenate([members[c] for c in chosen]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
