# Code-Switch: a speech recognition benchmark for mixed Sesotho and English

Which of two off-the-shelf speech recognizers is the better starting point for transcribing Sesotho mixed with English, for a service used on low-cost phones in Lesotho?

This repository compares **Whisper-Small** with a **Wav2Vec2** model (Meta's MMS-1B) on 97 short clips of code-switched speech, analyzes the errors of the better one, and recommends next steps. The full write-up, with charts, is the notebook: [`notebooks/assessment.ipynb`](notebooks/assessment.ipynb). It opens with a half-page summary.

## Result in brief

| System | WER | WER, runaway outputs capped | Letters wrong (CER, word breaks ignored) | Sesotho letters wrong | English letters wrong | Size on disk | Memory while transcribing |
|---|---|---|---|---|---|---|---|
| Whisper-Small, language detected | 96.4% | 87.0% | 72.1% | 80.5% | 62.3% | 967 MB | 2.0 GB |
| Whisper-Small, told English | 96.1% | 80.0% | 67.2% | 94.1% | 29.8% | 967 MB | 1.9 GB |
| Whisper-Small, told English, repetition guard | 82.1% | 79.4% | 57.9% | 77.6% | 28.9% | 967 MB | 2.1 GB |
| **MMS-1B, Northern Sotho head** | 86.4% | 85.5% | **37.8%** | **38.8%** | 35.5% | 3,859 MB | 8.0 GB |
| MMS-1B, English head | 87.7% | 86.1% | 42.9% | 45.7% | 38.8% | 3,860 MB | 8.1 GB |
| Whisper-Small, told English, 8-bit | 95.6% | 80.4% | 66.9% | 94.6% | 28.9% | 413 MB | 1.4 GB |
| MMS-1B, Northern Sotho head, 8-bit | 86.4% | 86.0% | 38.1% | 39.4% | 35.8% | 1,020 MB | 2.9 GB |

- Neither model is usable as it comes: both have a word error rate above 80%.
- Whisper-Small transcribes the English and replaces the Sesotho with fluent English that nobody said. The Wav2Vec2 model writes roughly what was said in both languages, misspelled and with words run together.
- With plain greedy decoding Whisper loops on two clips, which inflates its error rates. The "repetition guard" row turns on Whisper's own protection against that and is its fair score. On WER it is then slightly ahead of the Wav2Vec2 model; on letters it is 20 points behind (95% interval 14 to 27).
- Neither model has Sesotho support. MMS-1B has no Sesotho output head, so its Northern Sotho head is used.
- The recommendation is the Wav2Vec2 model in 8-bit form on a server, with the phone recording and uploading. The notebook gives the reasons, the review process and the order of next steps.

Speed and memory figures are in section 2.5 of the notebook.

## Layout

```
src/csasr/
  normalize.py   text rules shared by references and model outputs
  data.py        loads clips; labels every reference word Sesotho, English or mixed
  metrics.py     alignment, WER, CER, per-language and switch-point rates, intervals
  models.py      the two recognizers behind one interface; pinned model revisions; 8-bit conversion
  run.py         transcribes every clip; records time, memory and size
  report.py      scores saved transcripts into results/metrics.json
  analysis.py    tables and chart styling used by the notebook
  cli.py         `csasr run`, `csasr report` and `csasr quantize`
tests/           unit tests for normalization, labels and metrics (no data needed)
notebooks/       assessment.ipynb, the write-up
results/         metrics.json, per-system timing files, each system's transcripts, figures
```

## The data is not in this repository

The clips are voice recordings, and the brief asks that voice data be treated as personal information. The audio and the reference transcripts are therefore git-ignored (`data/`).

What each model wrote for each clip is committed in `results/predictions/`, one file per system, so that the scores can be checked without running the models for hours. Those files hold the clip name, the model's text, its confidence and the time it took; they hold no audio and no reference text. The clips are lines from a broadcast drama, not recordings of private people. With real users' recordings I would not commit these files.

To score or rerun, download the dataset from the link in the assessment brief and unzip it so that the files sit here:

```
data/dataset_v2/transcriptions.csv
data/dataset_v2/*.wav          (97 files)
```

SHA-256 of the archive I used (`dataset_v2.zip`): `a151d81ddd396626f70b656cf6de73c61093a7dd5c628b5f7204bb676574d64d`

## Setup

With [uv](https://docs.astral.sh/uv/) (recommended; installs the exact versions in `uv.lock`):

```bash
uv sync
```

With pip, in a Python 3.11 virtual environment:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
pip install pytest==8.3.3 jiwer==3.0.5    # only needed to run the tests
```

No GPU is needed. The first run downloads about 5 GB of model weights from Hugging Face. Running MMS-1B at full precision needs about 8 GB of free memory.

## Rerun the results

```bash
uv run pytest                 # 25 tests, a few seconds
uv run csasr run              # transcribe with all seven systems, three timing passes (about 2.5 hours on a laptop CPU)
uv run csasr report           # score: writes results/metrics.json
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/assessment.ipynb
```

The transcripts are committed, so the last two commands work without the first one: with the dataset in place, scoring and the notebook take under a minute.

`csasr run --passes 1` times each clip once and takes under an hour. `csasr run --system mms-1b-nso` runs one system. The systems are `whisper-small-auto`, `whisper-small-en`, `whisper-small-en-guard`, `mms-1b-nso`, `mms-1b-eng`, `whisper-small-en-int8` and `mms-1b-nso-int8`.

The two 8-bit systems are converted once, in a process of their own, and saved under `~/.cache/csasr/` (1.4 GB; set `CSASR_CACHE` to move it). The benchmark then loads only the converted model, so its memory figures are those of a service that ships the 8-bit model.

Or with Docker, mounting the dataset and a folder for results:

```bash
docker build -t csasr .
docker run --rm -v "$PWD/data:/work/data" -v "$PWD/results:/work/results" -v "$PWD/notebooks:/work/notebooks" csasr
```

## Versions and seeds

| | |
|---|---|
| Python | 3.11.15 |
| torch | 2.5.1 (CPU build) |
| transformers | 4.46.3 |
| numpy / pandas | 1.26.4 / 2.2.3 |
| soundfile | 0.12.1 |
| wordfreq / num2words | 3.1.1 / 0.5.13 |
| Whisper-Small | `openai/whisper-small` at revision `973afd24965f72e36ca33b3055d56a652f456b4d` |
| Wav2Vec2 | `facebook/mms-1b-all` at revision `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd` |
| Seed | `20261202`, for torch, numpy, the 2,000-sample speaker resampling and each clip of the Whisper repetition guard |
| Machine | Intel Core i7-10610U laptop, 4 threads, no GPU, Linux |

Every dependency, direct and indirect, is pinned in `uv.lock` and `requirements.txt`.

**What will reproduce exactly and what will not.** Both models decode greedily, so there is no randomness in the transcripts: accuracy figures should match to the last digit on the same library versions. I ran every system at least twice and the transcripts were identical. The one exception in kind is the Whisper repetition guard, which retries a looping clip with random sampling; the seed is reset for every clip, so it also repeats. A different CPU or torch build can change floating-point rounding and, rarely, flip a letter. Speed figures depend on the machine and on what else it is doing: mine are the median of three passes on a laptop that was in use, the slowest pass took up to 1.9 times as long as the fastest, and they should be read as good to within a factor of two. Memory figures repeat to within a few percent.

## Choices worth knowing about

- **Text rules.** References and model outputs pass through the same normalization (lower case, accents removed, digits spelled out, punctuation dropped). In the references a period marks a change of language and a token such as `-a` is a Sesotho ending on the English word before it; both are handled before scoring. Section 2.1 of the notebook shows examples.
- **Language labels.** Each reference word is labeled from the alternation that the periods mark, with nine clips corrected by hand (listed in `src/csasr/data.py`). They were not checked by a Sesotho speaker.
- **Intervals** resample whole speakers, not clips, because half the clips come from three speakers.
- **Metrics are implemented in this package**, not taken from a library, because the per-language measures need the word-by-word alignment. The tests check the WER and CER against `jiwer`.

## Limits

97 clips, 3.4 minutes of audio, South African soap-opera dialogue. This is a comparison between two models, not a forecast of accuracy for the people the service is meant for. Section 6 of the notebook lists the rest.

## License

MIT for the code. The dataset and the model weights carry their own licenses; MMS-1B is released for non-commercial use (CC-BY-NC 4.0), which needs checking before any deployment.
