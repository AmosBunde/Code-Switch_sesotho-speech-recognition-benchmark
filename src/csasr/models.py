"""The two speech recognizers behind one interface.

Both take a 16 kHz mono waveform and return text, a confidence between 0 and
1, and (for Whisper) the language it detected. Decoding is greedy for both, on
one clip at a time, so the timing comparison is like for like.

An 8-bit system is converted once, in a process of its own, and saved to a
cache folder (``prepare_int8``). The benchmark then loads only the converted
model, the way a deployed service would, so its memory figures do not include
the full-precision copy that the conversion needs.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

WHISPER_ID = "openai/whisper-small"
WHISPER_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
MMS_ID = "facebook/mms-1b-all"
MMS_REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
SAMPLE_RATE = 16_000
SEED = 20261202

# Whisper's own guard against runaway repetition: when the output compresses
# too well (it repeats itself), decode again with a little randomness. These
# are the values the transformers documentation gives for it.
FALLBACK_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_RATIO_THRESHOLD = 1.35


@dataclass
class Output:
    text: str
    confidence: float
    language: str = ""


@dataclass(frozen=True)
class System:
    """One row of the benchmark: a model, a language setting, a precision."""

    name: str
    family: str  # "whisper" or "wav2vec2"
    language: str  # Whisper: "auto" or a language code. MMS: adapter code.
    int8: bool = False
    guard: bool = False  # Whisper only: repetition guard (temperature fallback)


SYSTEMS = {
    s.name: s
    for s in [
        System("whisper-small-auto", "whisper", "auto"),
        System("whisper-small-en", "whisper", "en"),
        System("mms-1b-nso", "wav2vec2", "nso"),
        System("mms-1b-eng", "wav2vec2", "eng"),
        System("whisper-small-en-guard", "whisper", "en", guard=True),
        System("whisper-small-en-int8", "whisper", "en", int8=True),
        System("mms-1b-nso-int8", "wav2vec2", "nso", int8=True),
    ]
}


def _quantize(model: torch.nn.Module) -> torch.nn.Module:
    """Store the weights of every linear layer as 8-bit integers."""
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def int8_path(system: System) -> Path:
    """Where the converted 8-bit model of a system is kept."""
    folder = Path(os.environ.get("CSASR_CACHE", Path.home() / ".cache" / "csasr"))
    revision = WHISPER_REVISION if system.family == "whisper" else MMS_REVISION
    return folder / f"{system.name}-{revision[:8]}-torch{torch.__version__}.pt"


def prepare_int8(system: System) -> Path:
    """Convert a system to 8-bit and save it whole. Run in its own process."""
    path = int8_path(system)
    if path.exists():
        return path
    model = _load_float(system)
    parameters = sum(p.numel() for p in model.parameters())
    # A weight-normalized layer cannot be saved whole; store its plain weight
    # and drop the hook that weight normalization leaves on the layer.
    for module in model.modules():
        if torch.nn.utils.parametrize.is_parametrized(module, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            module._load_state_dict_pre_hooks.clear()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save({"model": _quantize(model), "parameters": parameters}, partial)
    partial.replace(path)
    return path


def _load_float(system: System) -> torch.nn.Module:
    if system.family == "whisper":
        from transformers import WhisperForConditionalGeneration

        model = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID, revision=WHISPER_REVISION)
    else:
        from transformers import Wav2Vec2ForCTC

        model = Wav2Vec2ForCTC.from_pretrained(
            MMS_ID, revision=MMS_REVISION, target_lang=system.language, ignore_mismatched_sizes=True
        )
    return model.eval()


def _load_model(system: System) -> tuple[torch.nn.Module, int]:
    """The model to run and its parameter count (counted before conversion)."""
    if not system.int8:
        model = _load_float(system)
        return model, sum(p.numel() for p in model.parameters())
    path = int8_path(system)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `csasr quantize --system {system.name}` first")
    # A file this package wrote itself, so loading it whole is safe.
    saved = torch.load(path, weights_only=False)
    return saved["model"].eval(), saved["parameters"]


def size_on_disk_mb(model: torch.nn.Module) -> float:
    """Megabytes the weights take when saved, which is what a phone downloads."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
        path = handle.name
    try:
        torch.save(model.state_dict(), path)
        return os.path.getsize(path) / 1e6
    finally:
        os.remove(path)


class Whisper:
    def __init__(self, system: System):
        from transformers import WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(WHISPER_ID, revision=WHISPER_REVISION)
        self.model, self.parameters = _load_model(system)
        self.language = None if system.language == "auto" else system.language
        self.guard = system.guard

    @torch.inference_mode()
    def transcribe(self, wave: np.ndarray) -> Output:
        features = self.processor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        if self.guard:
            # The retries sample, so fix the seed for each clip: the output
            # is then the same on every pass and every run.
            torch.manual_seed(SEED)
            decoding = {"temperature": FALLBACK_TEMPERATURES, "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD}
        else:
            decoding = {"do_sample": False}
        out = self.model.generate(
            features,
            language=self.language,
            task="transcribe",
            num_beams=1,
            max_new_tokens=128,
            **decoding,
            return_dict_in_generate=True,
            output_scores=True,
        )
        tokens = out.sequences[0]
        text = self.processor.decode(tokens, skip_special_tokens=True).strip()
        # Mean probability of the tokens the model chose.
        steps = len(out.scores)
        chosen = tokens[-steps:] if steps else tokens[:0]
        logps = [torch.log_softmax(s[0], dim=-1)[t].item() for s, t in zip(out.scores, chosen)]
        logps = [x for x in logps if np.isfinite(x)]
        confidence = float(np.exp(np.mean(logps))) if logps else 0.0
        language = ""
        for token in self.processor.tokenizer.convert_ids_to_tokens(tokens[:4].tolist()):
            if token.startswith("<|") and len(token) in (6, 7) and token[2:-2].isalpha():
                language = token[2:-2]
                break
        return Output(text, confidence, language)


class Wav2Vec2:
    def __init__(self, system: System):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MMS_ID, revision=MMS_REVISION, target_lang=system.language)
        self.model, self.parameters = _load_model(system)
        self.blank = self.processor.tokenizer.pad_token_id

    @torch.inference_mode()
    def transcribe(self, wave: np.ndarray) -> Output:
        inputs = self.processor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        logits = self.model(inputs.input_values).logits[0]
        probs = torch.softmax(logits, dim=-1)
        best_p, best = probs.max(dim=-1)
        text = self.processor.decode(best).strip()
        # Mean probability of the best symbol over the frames that emit one.
        spoken = best != self.blank
        confidence = float(best_p[spoken].mean()) if spoken.any() else float(best_p.mean())
        return Output(text, confidence)


def load(system: System):
    return Whisper(system) if system.family == "whisper" else Wav2Vec2(system)
