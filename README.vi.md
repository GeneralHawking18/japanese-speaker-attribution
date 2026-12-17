# jftlab — gán người nói cho transcript hội thoại tiếng Nhật

[English](README.md) · **Tiếng Việt**

> **Đang làm dở — chưa có kết quả đo nào.** Code và unit test đã có; các thí
> nghiệm E0–E8 chưa chạy trên tập có nhãn.

Prototype thử nghiệm pipeline gán người nói cho transcript của các bài nghe
hội thoại tiếng Nhật (dạng đề luyện thi JFT): Kotoba-Whisper v2.1 cho chữ,
pyannote Community-1 cho người nói, rồi ghép hai bên theo độ chồng lấn thời
gian.

Thiết kế và thí nghiệm: `docs/design/`. Các bước chạy thí nghiệm:
`docs/runbook.md`.

Repo không kèm audio hay nhãn nào. Audio đề thi có bản quyền; hãy dùng audio
của chính bạn, đặt vào `data/<split>/audio/` (thư mục `data/` đã được
gitignore).

## Cài đặt
    uv sync --group dev                  # thư viện thuần, chạy được unit test
    uv sync --group dev --extra models   # thêm model, cần GPU hoặc kiên nhẫn
    cp .env.example .env                 # điền HF_TOKEN

## Chạy
    uv run pytest                        # unit test, không cần model
    uv run pytest -m integration         # cần model và .env
    uv run python scripts/env_report.py

## Chạy thí nghiệm
Xem `docs/runbook.md`.
