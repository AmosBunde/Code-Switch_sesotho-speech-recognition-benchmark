"""Load the clips and give every reference word a language label.

The transcripts mark each change of language with a period, so a transcript
is a run of segments that alternate between languages. That leaves one thing
to decide for each clip: which language the first segment is in. It is decided
by scoring both readings against an English word-frequency list and keeping
the better one. A short table of hand corrections covers the few clips where
alternation does not hold (a third language, a spelled-out name).

Labels:

* ``eng``   English word
* ``sot``   Sesotho word (this includes a little Setswana, isiZulu and
            Afrikaans slang that the corpus does not separate)
* ``mixed`` English stem with a Sesotho ending, such as ``dependa``
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from wordfreq import zipf_frequency

from .normalize import split_reference

ENG, SOT, MIXED = "eng", "sot", "mixed"
SAMPLE_RATE = 16_000

# Short Sesotho words that also score as common English words. They are not
# counted as evidence for English.
_SESOTHO_LOOKALIKES = {
    "a", "e", "o", "u", "le", "ha", "ho", "re", "be", "ba", "ke", "ka", "se", "no",
    "me", "la", "sa", "ne", "oa", "ea", "ya", "wa", "mo", "di", "na", "ko", "eh",
    "ah", "ae", "tla", "ile", "ena", "hae", "kae", "fela", "empa", "tsa", "bona",
    "hape", "ene", "a", "ja", "neh", "ache", "hao", "hau", "tse", "eo", "moo",
    "nna", "koo", "lona", "rona", "sharp", "bash",
}


def english_evidence(word: str) -> float:
    """1.0 if the word looks English, 0.0 if it does not."""
    if word in _SESOTHO_LOOKALIKES:
        return 0.0
    return 1.0 if zipf_frequency(word, "en") >= 3.2 else 0.0


# Hand corrections, keyed by clip, giving the language of every segment in
# order. Each was checked by reading the transcript; the reason is noted.
SEGMENT_OVERRIDES: dict[str, list[str]] = {
    # "ja. e. blind just like." -- "ja" is Afrikaans-derived slang, not English.
    "CALEB_139_12.wav": [SOT, SOT, ENG],
    # "... le bona ko. l. a.." -- the letters of "L.A." are split by the marks.
    "CALEB_137_169.wav": [SOT, ENG, SOT, ENG, ENG],
}

# English words spoken inside a segment the annotators left as Sesotho (short
# discourse words such as "like", "if", "maybe"). Keyed by clip, then word.
WORD_OVERRIDES: dict[str, dict[str, str]] = {
    "RENEILWE_13-09-18_230.wav": {"out": ENG},
    "RENEILWE_13-09-27_159.wav": {"ok": ENG, "like": ENG, "for": ENG},
    "MAMPHO_13-11-06_344.wav": {"if": ENG},
    "MAMPHO_13-11-07_81.wav": {"if": ENG},
    "MAMPHO_13-10-04_193.wav": {"maybe": ENG},
    "MAMPHO_13-11-21_204.wav": {"like": ENG},
    "KHUMO_13-09-27_204.wav": {"no": ENG},
}


@dataclass
class Clip:
    clip_id: str
    speaker: str
    gender: str
    path: Path
    seconds: float
    raw: str
    words: list[str]
    langs: list[str]
    segments: int  # number of language segments

    @property
    def text(self) -> str:
        return " ".join(self.words)

    @property
    def switches(self) -> int:
        return self.segments - 1

    def audio(self) -> np.ndarray:
        wave, rate = sf.read(self.path, dtype="float32")
        if rate != SAMPLE_RATE:
            raise ValueError(f"{self.path.name}: expected 16 kHz, found {rate} Hz")
        return wave.mean(axis=1) if wave.ndim > 1 else wave


def label_segments(clip_id: str, segments: list[list[str]]) -> list[str]:
    """Language of each segment: alternate, starting from the better fit."""
    if clip_id in SEGMENT_OVERRIDES:
        labels = SEGMENT_OVERRIDES[clip_id]
        if len(labels) != len(segments):
            raise ValueError(f"{clip_id}: override has {len(labels)} labels for {len(segments)} segments")
        return labels
    fit = {ENG: 0.0, SOT: 0.0}
    for first in (ENG, SOT):
        for k, words in enumerate(segments):
            lang = first if k % 2 == 0 else (SOT if first == ENG else ENG)
            for word in words:
                evidence = english_evidence(word.rstrip("+"))
                fit[first] += evidence if lang == ENG else 1.0 - evidence
    first = ENG if fit[ENG] > fit[SOT] else SOT
    other = SOT if first == ENG else ENG
    return [first if k % 2 == 0 else other for k in range(len(segments))]


def label_words(clip_id: str, raw: str, suffix: str = "join") -> tuple[list[str], list[str], int]:
    """Normalized reference words, their language labels, and segment count."""
    segments = split_reference(raw, suffix=suffix)
    # Labels are always decided on the joined form so that both suffix
    # treatments give each stem the same language.
    joined = split_reference(raw, suffix="join")
    seg_labels = label_segments(clip_id, joined)
    if suffix == "split":
        return _label_split(raw, segments, joined, seg_labels)
    fixes = WORD_OVERRIDES.get(clip_id, {})
    words, langs = [], []
    for seg_words, lang in zip(segments, seg_labels):
        for word in seg_words:
            plain = word.rstrip("+")
            words.append(plain)
            langs.append(MIXED if word.endswith("+") else fixes.get(plain, lang))
    return words, langs, len(segments)


def _label_split(raw, segments, joined, seg_labels):
    """Labels when suffixes are kept as separate words (sensitivity check)."""
    words, langs = [], []
    flat_joined = [(w, lab) for seg, lab in zip(joined, seg_labels) for w in seg]
    k = 0
    pending: str | None = None
    for seg in segments:
        for word in seg:
            if pending is not None and pending.startswith(word):
                # A suffix that was joined onto the stem in the other reading.
                words.append(word)
                langs.append(SOT)
                pending = pending[len(word):] or None
                continue
            target, lab = flat_joined[k]
            k += 1
            target = target.rstrip("+")
            words.append(word.rstrip("+"))
            if target != word.rstrip("+") and target.startswith(word):
                langs.append(ENG)
                pending = target[len(word):]
            else:
                langs.append(MIXED if flat_joined[k - 1][0].endswith("+") else lab)
                pending = None
    return words, langs, len(joined)


def load_clips(data_dir: str | Path, suffix: str = "join") -> list[Clip]:
    """Read ``transcriptions.csv`` and pair each row with its audio file."""
    data_dir = Path(data_dir)
    table = data_dir / "transcriptions.csv"
    if not table.exists():
        raise FileNotFoundError(
            f"{table} not found. Unzip the assessment dataset so that this file "
            "and the .wav clips sit together in one folder (see the README)."
        )
    clips = []
    with table.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = data_dir / row["audio_ids"]
            if not path.exists():
                raise FileNotFoundError(f"audio file missing: {path}")
            words, langs, n_segments = label_words(row["audio_ids"], row["transcript"], suffix)
            info = sf.info(path)
            clips.append(
                Clip(
                    clip_id=row["audio_ids"],
                    speaker=row["user_ids"],
                    gender=row["gender"],
                    path=path,
                    seconds=info.frames / info.samplerate,
                    raw=row["transcript"],
                    words=words,
                    langs=langs,
                    segments=n_segments,
                )
            )
    return sorted(clips, key=lambda c: c.clip_id)
