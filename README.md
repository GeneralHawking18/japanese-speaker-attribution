# jftlab

Prototype để thử nghiệm pipeline gán người nói cho transcript JFT.
Spec: `docs/superpowers/specs/`. Plan: `docs/superpowers/plans/`.

## Cài đặt
    uv sync --group dev              # thư viện thuần, chạy được unit test
    uv sync --group dev --extra models   # thêm model, cần GPU hoặc kiên nhẫn
    cp .env.example .env             # điền HF_TOKEN

## Chạy
    uv run pytest                    # unit test, không cần model
    uv run pytest -m integration     # cần model và .env
    uv run python scripts/env_report.py

## Chạy thí nghiệm
Xem `docs/runbook.md`.
