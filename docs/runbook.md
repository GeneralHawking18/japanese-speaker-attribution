# Runbook thí nghiệm E0 đến E8

Mọi lệnh chạy từ gốc repo. `dev` có thể thay bằng `holdout`.

## E0 Smoke
    cp .env.example .env && $EDITOR .env
    uv sync --group dev --extra models
    uv run pytest                                   # unit test, không model
    uv run python scripts/env_report.py
    uv run python scripts/preprocess.py --split smoke
    uv run python scripts/smoke_asr.py work/smoke/wav16k/sample.wav
    uv run python scripts/smoke_diar.py work/smoke/wav16k/sample.wav
    uv run pytest -m integration

## Dữ liệu
    uv run python scripts/preprocess.py --split dev
    uv run python scripts/preprocess.py --split holdout
    uv run python scripts/agreement.py --a data/dev/labels_annotator1 --b data/dev/labels_annotator2

## E1 ASR trần
    uv run python scripts/run_asr.py --split dev
    uv run python scripts/evaluate.py --run asr_only --split dev --kind asr_only --append-summary

## E2 Diarization trần
    uv run python scripts/run_diar.py --split dev
    uv run python scripts/evaluate.py --run diar_only --split dev --kind diar_only --append-summary
    uv run python scripts/run_diar.py --split dev --num-speakers-from-meta --out work/diar_numspk
    uv run python scripts/evaluate.py --run diar_numspk --split dev --kind diar_only --diar-dir work/diar_numspk --append-summary

## E3 Hybrid mặc định
    uv run python scripts/run_pipeline.py --run hybrid_default --split dev
    uv run python scripts/evaluate.py --run hybrid_default --split dev --append-summary
    # đọc results/hybrid_default.md, phân loại nguyên nhân từng câu sai vào results/hybrid_default_errors.md

## E4 Quét tham số
    uv run python scripts/sweep.py --split dev                    # one-at-a-time
    uv run python scripts/sweep.py --split dev --full tau_dominance,cut_padding_s
    # bộ chọn được → configs/chosen.yaml, chạy holdout:
    uv run python scripts/run_asr.py --split holdout && uv run python scripts/run_diar.py --split holdout
    uv run python scripts/run_pipeline.py --run hybrid_chosen_holdout --split holdout --config configs/chosen.yaml
    uv run python scripts/evaluate.py --run hybrid_chosen_holdout --split holdout --append-summary

## E5 turn_first
    uv run python scripts/run_pipeline.py --run turn_first --split dev --mode turn_first
    uv run python scripts/evaluate.py --run turn_first --split dev --append-summary

## E6 Word timestamps
    uv run python scripts/probe_word_ts.py work/dev/wav16k/jft_dev_001.wav

## E7 Narrator
    # đọc narrator_detect_ratio và narrator_false_alarm_ratio trong results/hybrid_default.json

## E8 Hiệu năng
    # mean_rtf_total trong results/hybrid_default.json; chạy lại 10 clip với DEVICE=cpu để so sánh
