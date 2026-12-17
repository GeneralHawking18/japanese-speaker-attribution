# japanese-speaker-attribution (jftlab)

**English** · [Tiếng Việt](README.vi.md)

> **Work in progress — no evaluation results yet.** The pipeline code and its
> unit tests exist. None of the planned experiments (E0–E8) has been run on a
> labelled set, so there are no accuracy, CER or DER numbers to report.

A prototype for turning Japanese conversational audio (the kind used in
listening sections of JFT-style practice tests) into a transcript where each
sentence is attributed to a speaker, including a narrator who reads the
question.

The approach: transcribe with Kotoba-Whisper v2.1, diarize with pyannote
Community-1, then assign each ASR segment to a speaker by time overlap, and
re-transcribe the pieces where speakers change inside one segment.

Design notes and experiment specs are in `docs/design/` and
`docs/runbook.md` (both in Vietnamese).

## Bring your own audio

This repository contains no audio and no labels. Real test audio is
copyrighted and must not be committed; `data/` is gitignored. Put your own
files under `data/<split>/audio/` (`.wav`, `.mp3`, `.m4a` or `.flac`). The
only label in the repo is a made-up sample, `tests/fixtures/label_sample.json`.

## What is built

All of this is in `src/jftlab/` and covered by unit tests that need no models:

- **Adapters:** Kotoba-Whisper v2.1 (`asr_kotoba.py`) and pyannote
  `speaker-diarization-community-1` (`diar_pyannote.py`). Heavy imports happen
  inside the classes so tests run without torch.
- **Turn cleanup** (`turns.py`): drop very short turns, merge close turns from
  the same speaker, renumber speakers.
- **Hallucination filter** (`hallucination.py`): known Whisper filler phrases
  in Japanese (for example `ご視聴ありがとうございました`) and repeated n-grams.
- **Overlap matching** (`matcher.py`): each ASR segment is `direct` (one
  speaker dominates), `ambiguous` (a second speaker overlaps enough to matter)
  or `orphan` (no turn covers it). Ambiguous segments are cut at speaker
  changes into padded pieces; very short pieces are merged into a neighbour.
  Orphans go to the nearest turn if it is close enough, otherwise they are
  dropped.
- **Re-ASR cache** (`reasr_cache.py`): text for re-transcribed pieces is cached
  by time range, so parameter sweeps do not reload the model.
- **Two modes** (`pipeline.py`): `hybrid` (ASR first, then match) and
  `turn_first` (cut audio by diarization turns, then transcribe each turn),
  to be compared in E5.
- **Sentence merge and normalisation** (`merge.py`, `normalize.py`).
- **Narrator rules** (`narrator.py`): position in the clip plus text patterns
  typical of test instructions (`問題`, `質問`, `話しています`, …).
- **Metrics** (`metrics.py`, `evaluate.py`): CER, cpCER, sentence attribution
  accuracy, DER (pyannote.metrics, 0.25 s collar) and timestamp drift.
- **Parameter sweeps** (`sweep.py`): one-at-a-time and full grid.
- **Scripts** (`scripts/`): preprocessing with ffmpeg, cached ASR and
  diarization runs, the pipeline, evaluation, sweeps, inter-annotator
  agreement, and a probe for word-level timestamps.

## What is planned

The experiments are specified in `docs/design/experiment-spec.md`; commands
are in `docs/runbook.md`.

| ID | Question |
|---|---|
| E0 | Smoke test: models load and run on one clip |
| E1 | ASR alone: CER of Kotoba-Whisper v2.1 |
| E2 | Diarization alone: DER, with and without a known speaker count |
| E3 | Hybrid pipeline with default parameters; classify every wrong sentence |
| E4 | Parameter sweep, then confirm the chosen set on a holdout split |
| E5 | `turn_first` vs `hybrid` |
| E6 | Are word timestamps (stable-ts) good enough to replace re-ASR? |
| E7 | Narrator detection rate and false alarms |
| E8 | Speed (real-time factor) on GPU vs CPU/MPS |

A follow-up spec (`docs/design/alignment-experiment-spec.md`) proposes
per-character forced alignment (Qwen3-ForcedAligner) as an alternative to
segment-level matching. Of that spec, only the ASR prerequisites have been
done: pinning `transformers<5` and using Whisper's native long-form decoding.

## Setup

Requires Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
uv sync --group dev                    # pure-Python deps, enough for unit tests
uv run pytest                          # 83 passed, 2 integration tests deselected
```

To run the models:

```bash
uv sync --group dev --extra models     # torch, transformers, pyannote.audio, ...
cp .env.example .env                   # set HF_TOKEN; DEVICE=cuda, mps or cpu
uv run pytest -m integration           # loads the real models
uv run python scripts/env_report.py    # writes results/env.json
```

pyannote Community-1 is a gated model: accept its terms on Hugging Face with
the account that owns `HF_TOKEN`.

## Running on your own audio

From the repo root, with files in `data/dev/audio/`:

```bash
uv run python scripts/preprocess.py --split dev     # → work/dev/wav16k/*.wav (mono, 16 kHz)
uv run python scripts/run_asr.py --split dev        # → work/asr/<id>.json
uv run python scripts/run_diar.py --split dev       # → work/diar/<id>.json
uv run python scripts/run_pipeline.py --run my_run --split dev   # → work/final/my_run/<id>.json
```

Add `--mode turn_first` to `run_pipeline.py` for the other mode. To score a
run you need labels in `data/dev/labels/<id>.json`, in the format of
`tests/fixtures/label_sample.json`:

```bash
uv run python scripts/evaluate.py --run my_run --split dev   # → results/my_run.{json,md}
```

Matching parameters live in `configs/default.yaml`; sweep ranges in
`configs/grid.yaml`.

The unit tests are the only part verified while preparing this repository.
The commands above that load models come from the runbook and were not re-run
here.

## Layout

```
src/jftlab/      pipeline library (pure Python except the two model adapters)
scripts/         command-line entry points
configs/         default matching parameters and sweep grid
tests/           unit tests (integration tests are marked and skipped by default)
docs/design/     design and experiment specs (Vietnamese)
docs/runbook.md  commands for E0–E8 (Vietnamese)
data/, work/, results/, artifacts/   local only, gitignored
```

## License

MIT, see [`LICENSE`](LICENSE). Model weights are not included and keep their
own licenses (Kotoba-Whisper, pyannote).
