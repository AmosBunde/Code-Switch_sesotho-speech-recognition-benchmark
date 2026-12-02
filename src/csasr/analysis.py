"""Tables and chart styling used by the notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Clip
from .metrics import DEL, HIT, INS, ClipScore, align, switch_labels
from .report import hypothesis_words

# Colors: one per model family, fixed across every chart, checked for
# color-blind separation. Text stays dark gray; color only marks the series.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    """Quiet chart defaults: thin marks, light grid, no box."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
        "font.family": "DejaVu Sans", "lines.linewidth": 2,
    })


def clip_frame(clips: list[Clip], scores: list[ClipScore], predictions: dict[str, dict]) -> pd.DataFrame:
    """One row per clip: its properties, the model output and its errors."""
    rows = []
    for clip, score in zip(clips, scores):
        pred = predictions[clip.clip_id]
        rows.append({
            "clip_id": clip.clip_id.removesuffix(".wav"),
            "speaker": clip.speaker,
            "gender": clip.gender,
            "seconds": clip.seconds,
            "words": len(clip.words),
            "english_share": float(np.mean([lang != "sot" for lang in clip.langs])),
            "switches": clip.switches,
            "reference": clip.text,
            "output": " ".join(hypothesis_words(pred["text"])),
            "raw_output": pred["text"],
            "detected_language": pred.get("language", ""),
            "confidence": pred["confidence"],
            "word_errors": score.word_errors,
            "wer": score.word_errors / max(1, score.ref_words),
            "cer": score.char_errors / max(1, score.ref_chars),
            "run_seconds": pred["seconds"],
        })
    return pd.DataFrame(rows)


def word_frame(clips: list[Clip], scores: list[ClipScore]) -> pd.DataFrame:
    """One row per reference word: language, position, and what was heard."""
    rows = []
    for clip, score in zip(clips, scores):
        position = switch_labels(clip.langs)
        for i, word in enumerate(clip.words):
            rows.append({
                "clip_id": clip.clip_id.removesuffix(".wav"),
                "word": word,
                "language": clip.langs[i],
                "position": position[i],
                "result": score.word_ops[i],
                "heard": score.word_hyp[i],
                "char_errors": score.word_char_errors[i],
                "length": len(word),
            })
    return pd.DataFrame(rows)


def letter_detail(clips: list[Clip], hyps: list[list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Letter-level view of the errors, free of the model's word breaks.

    Returns two tables. The first has one row per reference word with the
    number of its letters that came out wrong (an extra letter is charged to
    the word before it). The second counts what happened to each reference
    letter: kept, replaced by another letter, or dropped, plus extra letters.
    """
    word_rows, letter_rows = [], []
    for clip, hyp in zip(clips, hyps):
        owner = [k for k, word in enumerate(clip.words) for _ in word]
        ref_letters = [ch for word in clip.words for ch in word]
        hyp_letters = list("".join(hyp))
        wrong = [0] * len(clip.words)
        last = 0
        for op, i, j in align(ref_letters, hyp_letters):
            if op == INS:
                if clip.words:
                    wrong[last] += 1
                    letter_rows.append((clip.langs[last], "", hyp_letters[j]))
                continue
            last = owner[i]
            wrong[last] += op != HIT
            letter_rows.append((clip.langs[last], ref_letters[i], "" if op == DEL else hyp_letters[j]))
        for k, word in enumerate(clip.words):
            word_rows.append({"clip_id": clip.clip_id.removesuffix(".wav"), "word": word,
                              "language": clip.langs[k], "length": len(word), "letters_wrong": wrong[k]})
    letters = pd.DataFrame(letter_rows, columns=["language", "reference", "model"])
    return pd.DataFrame(word_rows), letters


def review_curve(risk: np.ndarray, errors: np.ndarray, cost: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Share of all errors found when clips are reviewed riskiest first.

    ``cost`` is what reviewing each clip costs (its length in seconds); without
    it every clip costs the same. Returns (share of cost spent, share of
    errors found).
    """
    order = np.argsort(-np.asarray(risk), kind="stable")
    cost = np.ones(len(order)) if cost is None else np.asarray(cost, dtype=float)
    found = np.cumsum(np.asarray(errors)[order]) / max(1, float(np.sum(errors)))
    spent = np.cumsum(cost[order]) / cost.sum()
    return np.concatenate([[0.0], spent]), np.concatenate([[0.0], found])


def vowel_share(text: str) -> float:
    """Share of the letters in a transcript that are vowels.

    Sesotho and English both run at about four vowels in ten letters. An
    output far below that is a string of consonants, which is a failure the
    model's confidence does not flag.
    """
    letters = [ch for ch in text if ch.isalpha()]
    return sum(ch in "aeiou" for ch in letters) / len(letters) if letters else 0.0


def rank_correlation(x, y, given=None) -> float:
    """Spearman rank correlation of x and y.

    With ``given``, the partial rank correlation: what is left of the link
    between x and y once the part each shares with ``given`` is taken out.
    """
    ranks = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)})
    if given is None:
        return float(ranks.corr(method="spearman").iloc[0, 1])
    ranks["z"] = np.asarray(given, dtype=float)
    r = ranks.corr(method="spearman")
    xy, xz, yz = r.loc["x", "y"], r.loc["x", "z"], r.loc["y", "z"]
    return float((xy - xz * yz) / np.sqrt((1 - xz**2) * (1 - yz**2)))
