"""Score saved transcripts. Used by ``csasr report`` and by the notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Clip, load_clips
from .metrics import ClipScore, bootstrap, by_group, capped_wer, cer, letter_error_rate, letters_by_group, score_clip, switch_labels, wer
from .models import SYSTEMS
from .normalize import fold_spelling, normalize_text

BOOT_SEED = 20261202
N_BOOT = 2000


def load_predictions(out_dir: str | Path, name: str) -> dict[str, dict]:
    path = Path(out_dir) / "predictions" / f"{name}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return {row["clip_id"]: row for row in map(json.loads, handle)}


def available_systems(out_dir: str | Path) -> list[str]:
    folder = Path(out_dir) / "predictions"
    return [name for name in SYSTEMS if (folder / f"{name}.jsonl").exists()]


def hypothesis_words(text: str, fold: bool = False) -> list[str]:
    text = normalize_text(text)
    return (fold_spelling(text) if fold else text).split()


def reference_words(clip: Clip, fold: bool = False) -> list[str]:
    """Reference words; with ``fold`` each word is folded on its own, so the
    language labels still line up."""
    if not fold:
        return clip.words
    return [fold_spelling(word) for word in clip.words]


def score_system(clips: list[Clip], predictions: dict[str, dict], fold: bool = False) -> list[ClipScore]:
    scores = []
    for clip in clips:
        hyp = hypothesis_words(predictions[clip.clip_id]["text"], fold)
        scores.append(score_clip(reference_words(clip, fold), hyp))
    return scores


def _subset(scores: list[ClipScore], index: np.ndarray) -> list[ClipScore]:
    return [scores[i] for i in index]


def interval(scores: list[ClipScore], rate, speakers: list[str]) -> list[float]:
    """95% interval for an error rate, resampling whole speakers."""
    low, high = bootstrap(lambda idx: rate(_subset(scores, idx)), len(scores), N_BOOT, BOOT_SEED, clusters=speakers)
    return [round(low, 4), round(high, 4)]


def paired_difference(a: list[ClipScore], b: list[ClipScore], rate, speakers: list[str]) -> dict:
    """Difference in an error rate (a minus b) on the same resampled clips."""
    point = rate(a) - rate(b)
    low, high = bootstrap(
        lambda idx: rate(_subset(a, idx)) - rate(_subset(b, idx)), len(a), N_BOOT, BOOT_SEED, clusters=speakers
    )
    return {"difference": round(point, 4), "interval": [round(low, 4), round(high, 4)]}


def summarize(clips: list[Clip], scores: list[ClipScore], hyps: list[list[str]]) -> dict:
    speakers = [clip.speaker for clip in clips]
    refs = [clip.words for clip in clips]
    langs = [clip.langs for clip in clips]
    switch = [switch_labels(clip.langs) for clip in clips]
    words = sum(s.ref_words for s in scores)
    out = {
        "wer": round(wer(scores), 4),
        "wer_interval": interval(scores, wer, speakers),
        "wer_capped": round(capped_wer(scores), 4),
        "wer_capped_interval": interval(scores, capped_wer, speakers),
        "cer": round(cer(scores), 4),
        "cer_interval": interval(scores, cer, speakers),
        "letter_error_rate": round(letter_error_rate(scores), 4),
        "letter_error_rate_interval": interval(scores, letter_error_rate, speakers),
        "substitutions_per_100_words": round(100 * sum(s.subs for s in scores) / words, 1),
        "deletions_per_100_words": round(100 * sum(s.dels for s in scores) / words, 1),
        "insertions_per_100_words": round(100 * sum(s.ins for s in scores) / words, 1),
        "clips_with_no_output": sum(1 for s in scores if s.dels == s.ref_words and s.ins == 0),
        "most_insertions_in_one_clip": max(s.ins for s in scores),
        "by_language": _rounded(by_group(scores, langs, refs), letters_by_group(refs, hyps, langs)),
        "by_switch_position": _rounded(by_group(scores, switch, refs), letters_by_group(refs, hyps, switch)),
    }
    return out


def _rounded(groups: dict, letters: dict) -> dict:
    return {
        label: {
            "words": int(g["words"]),
            "word_miss": round(g["word_miss"], 4),
            "char_err": round(g["char_err"], 4),
            "letter_err": round(letters[label]["letter_err"], 4),
        }
        for label, g in sorted(groups.items())
    }


def write_report(data_dir: str | Path, out_dir: str | Path) -> dict:
    clips = load_clips(data_dir)
    names = available_systems(out_dir)
    report: dict = {"clips": len(clips), "reference_words": sum(len(c.words) for c in clips), "systems": {}}
    for name in names:
        predictions = load_predictions(out_dir, name)
        scores = score_system(clips, predictions)
        hyps = [hypothesis_words(predictions[clip.clip_id]["text"]) for clip in clips]
        entry = summarize(clips, scores, hyps)
        folded = score_system(clips, predictions, fold=True)
        entry["wer_spelling_folded"] = round(wer(folded), 4)
        entry["cer_spelling_folded"] = round(cer(folded), 4)
        split_clips = load_clips(data_dir, suffix="split")
        entry["wer_suffix_split"] = round(wer(score_system(split_clips, predictions)), 4)
        efficiency = Path(out_dir) / "efficiency" / f"{name}.json"
        if efficiency.exists():
            entry["efficiency"] = json.loads(efficiency.read_text())
        report["systems"][name] = entry
        print(f"{name:26s} WER {entry['wer']:.3f}  CER {entry['cer']:.3f}")
    path = Path(out_dir) / "metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    return report
