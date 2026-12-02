"""Run one system over every clip and record text, timing and memory.

Each system runs in its own process (see ``cli.py``), so the memory figures
belong to that system alone and one model cannot warm the cache for another.
Every clip is timed on several passes and the median is kept, because a
single pass on a shared machine can be off by half.
"""

from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .data import load_clips
from .models import SEED, SYSTEMS, load, size_on_disk_mb

THREADS = 4
TIMING_PASSES = 3


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6  # Linux reports KiB


def run_system(name: str, data_dir: str | Path, out_dir: str | Path, passes: int = TIMING_PASSES) -> dict:
    system = SYSTEMS[name]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(THREADS)

    clips = load_clips(data_dir)
    waves = [clip.audio() for clip in clips]

    before = _rss_mb()
    started = time.perf_counter()
    model = load(system)
    load_seconds = time.perf_counter() - started
    loaded = _rss_mb()
    peak_load = _peak_mb()

    model.transcribe(waves[0])  # warm-up, not timed
    warmed = _rss_mb()

    outputs = None
    timings = np.zeros((passes, len(clips)))
    for p in range(passes):
        current = []
        for k, wave in enumerate(waves):
            t0 = time.perf_counter()
            current.append(model.transcribe(wave))
            timings[p, k] = time.perf_counter() - t0
        if outputs is None:
            outputs = current
        else:
            # Greedy decoding has no randomness: every pass must agree.
            assert [o.text for o in current] == [o.text for o in outputs], "output changed between passes"

    seconds = np.median(timings, axis=0)  # per clip, median over passes
    audio = np.array([clip.seconds for clip in clips])

    out_dir = Path(out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "efficiency").mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions" / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for clip, output, sec in zip(clips, outputs, seconds):
            row = {
                "clip_id": clip.clip_id,
                "text": output.text,
                "confidence": round(output.confidence, 5),
                "language": output.language,
                "seconds": round(float(sec), 4),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "system": name,
        "family": system.family,
        "language_setting": system.language,
        "int8": system.int8,
        "parameters_millions": round(model.parameters / 1e6, 1),
        "size_on_disk_mb": round(size_on_disk_mb(model.model), 1),
        "memory_added_by_model_mb": round(loaded - before, 1),
        # Memory the process holds once it is transcribing. This is what a
        # running service needs; the peaks include the moment of loading.
        "memory_after_warmup_mb": round(warmed, 1),
        "memory_after_run_mb": round(_rss_mb(), 1),
        "peak_during_load_mb": round(peak_load, 1),
        "peak_process_memory_mb": round(_peak_mb(), 1),
        "load_seconds": round(load_seconds, 2),
        "clips": len(clips),
        "audio_seconds": round(float(audio.sum()), 2),
        "seconds_per_clip_median": round(float(np.median(seconds)), 4),
        "seconds_per_clip_p95": round(float(np.percentile(seconds, 95)), 4),
        "real_time_factor": round(float(seconds.sum() / audio.sum()), 4),
        "pass_totals_seconds": [round(float(x), 2) for x in timings.sum(axis=1)],
        # Slowest pass over fastest: how much the machine's load moved the timing.
        "pass_spread": round(float(timings.sum(axis=1).max() / timings.sum(axis=1).min()), 3),
        "threads": THREADS,
        "timing_passes": passes,
        "seed": SEED,
        "machine": platform.processor() or platform.machine(),
        "torch": torch.__version__,
    }
    (out_dir / "efficiency" / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
