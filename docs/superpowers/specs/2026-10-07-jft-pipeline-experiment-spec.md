# Spec thử nghiệm: Pipeline gán người nói cho transcript JFT

Ngày: 2026-10-07
Trạng thái: bản nháp chờ duyệt
Spec thiết kế đi kèm: `2026-10-07-jft-speaker-pipeline-design.md`
Artifact minh họa: (private link removed)

Mục đích của tài liệu này: trả lời bằng số đo các câu hỏi mà spec thiết kế còn để ngỏ, trước khi code hệ thống thật. Mọi thứ ở đây là prototype dạng script, không phải code production. Kết quả thử nghiệm quyết định giá trị mặc định và chế độ mặc định trong spec thiết kế.

---

## 1. Câu hỏi cần trả lời

| Mã | Câu hỏi | Quyết định phụ thuộc |
|---|---|---|
| Q1 | Kotoba v2.1 chạy trần trên audio JFT đạt CER bao nhiêu? Timestamp trôi bao nhiêu? | Baseline để so sánh; giá trị `orphan_max_dist_s` |
| Q2 | Community-1 với exclusive mode đạt DER bao nhiêu? Đếm đúng số speaker bao nhiêu phần trăm clip? | Có cần `num_speakers` bắt buộc không |
| Q3 | Hybrid matching với tham số mặc định gán đúng speaker bao nhiêu phần trăm câu? | Nghiệm thu mục tiêu 98% |
| Q4 | Bộ tham số nào tốt nhất khi quét τ, padding, ngưỡng orphan? | Giá trị mặc định cuối |
| Q5 | `turn_first` so với `hybrid`: chính xác hơn hay kém, nhanh hơn hay chậm? | Chế độ mặc định |
| Q6 | stable-ts trong pipeline v2.1 có cho word timestamps dùng được không? | Có thay re-ASR bằng cắt text không |
| Q7 | Rule narrator bắt được bao nhiêu phần trăm clip có narrator? | Giữ rule hay chuyển sang embedding |
| Q8 | Thời gian xử lý trên GPU và trên CPU/MPS là bao nhiêu lần độ dài audio? | Yêu cầu phần cứng |

---

## 2. Chuẩn bị môi trường

### 2.1 Phần cứng

- Ưu tiên: máy Linux có GPU NVIDIA từ 8 GB VRAM, CUDA 12.x.
- Dự phòng: Mac Apple Silicon. Kotoba chạy MPS, pyannote chạy CPU. Chậm hơn nhưng đủ cho 50 clip.
- Dung lượng: 10 GB cho cache model và dữ liệu.

### 2.2 Tài khoản và quyền

Làm trước, vì có thể mất thời gian chờ:

1. Tạo tài khoản Hugging Face, tạo access token loại read tại `hf.co/settings/tokens`.
2. Mở trang `pyannote/speaker-diarization-community-1`, bấm chấp nhận điều khoản. Model gated, không chấp nhận thì không tải được.
3. Kotoba v2.1 không gated, nhưng cần `trust_remote_code=True`.

### 2.3 Cài đặt

```bash
uv init --app jft-pipeline-lab && cd jft-pipeline-lab
uv python pin 3.11
uv add torch torchaudio transformers accelerate
uv add "pyannote.audio>=4.0" "stable-ts==2.16.0" punctuators
uv add jiwer neologdn rapidfuzz scipy pyannote.metrics numpy soundfile pyyaml
brew install ffmpeg        # hoặc apt install ffmpeg
```

Phiên bản `punctuators` lấy theo model card Kotoba v2.1 tại thời điểm cài, kiểm tra lại trước khi pin.

Ghi vào `.env`:

```text
HF_TOKEN=hf_xxx
DEVICE=cuda          # hoặc mps, cpu
```

### 2.4 Smoke test, phải qua trước khi làm gì khác

```bash
uv run python scripts/smoke_asr.py data/smoke/sample.wav
uv run python scripts/smoke_diar.py data/smoke/sample.wav
```

Tiêu chí qua: mỗi script in ra kết quả trong dưới 60 giây, ASR có ít nhất một chunk có timestamp, diarization có ít nhất một turn trong `exclusive_speaker_diarization`.

Lỗi hay gặp và cách xử lý ghi ở mục 9.

### 2.5 Ghi nhận môi trường

Trước khi chạy thí nghiệm, chạy `scripts/env_report.py` để ghi ra `results/env.json`: phiên bản Python, torch, transformers, pyannote.audio, stable-ts, punctuators, tên GPU, commit hash của model (từ `huggingface_hub`). Mọi file kết quả về sau tham chiếu file này.

---

## 3. Chuẩn bị dữ liệu

### 3.1 Tập smoke: 3 clip

Ba clip bất kỳ, chỉ để kiểm tra pipeline chạy. Không cần nhãn.

### 3.2 Tập dev: 50 clip, có nhãn

Chọn clip phân tầng theo bảng sau. Số lượng là tối thiểu mỗi ô.

| Tiêu chí | Nhóm | Số clip |
|---|---|---|
| Số giọng | 2 nhân vật, không narrator | 15 |
| | 2 nhân vật + narrator | 25 |
| | Khác (1 giọng, hoặc hơn 3) | 5 |
| Độ dài | dưới 20 s | 15 |
| | 20 đến 45 s | 20 |
| | trên 45 s | 10 |
| Giới tính cặp nhân vật | nam và nữ | 30 |
| | cùng giới | 10 |
| Nhịp thoại | có câu trả lời ngắn dưới 1 s (はい, ええ, そうですね) | ít nhất 20 |
| | có chỗ hai người nói gần sát nhau, nghỉ dưới 0.3 s | ít nhất 10 |

Hai ô cuối quan trọng nhất vì chúng tạo ra segment ambiguous. Nếu kho clip không đủ, ưu tiên hai ô này.

Giữ thêm 10 clip làm tập holdout, không dùng khi quét tham số, chỉ chạy một lần cuối để xác nhận.

### 3.3 Quy ước đặt tên

```text
data/
├── smoke/
├── dev/
│   ├── audio/       jft_dev_001.wav ... jft_dev_050.wav   (gốc, chưa chuẩn hóa)
│   ├── meta.csv     id, source, duration_s, n_speakers, has_narrator, pair_gender, notes
│   └── labels/      jft_dev_001.json ...
└── holdout/         cấu trúc như dev
```

### 3.4 Định dạng nhãn

Một file JSON cho mỗi clip. Nhãn gồm hai phần: turn người nói theo thời gian, và câu kèm text.

```json
{
  "id": "jft_dev_001",
  "speakers": [
    { "id": "N", "role": "narrator" },
    { "id": "A", "role": "dialogue", "label": "男の人" },
    { "id": "B", "role": "dialogue", "label": "女の人" }
  ],
  "turns": [
    { "speaker": "N", "start": 0.30, "end": 3.20 },
    { "speaker": "A", "start": 4.10, "end": 7.05 }
  ],
  "sentences": [
    { "speaker": "N", "start": 0.30, "end": 3.20, "text": "一番。男の人と女の人が話しています。" },
    { "speaker": "A", "start": 4.10, "end": 7.05, "text": "すみません、この電車は新宿に行きますか？" }
  ]
}
```

`turns` dùng để tính DER. `sentences` dùng để tính CER và tỉ lệ gán đúng speaker. Một turn có thể chứa nhiều sentence.

### 3.5 Hướng dẫn gán nhãn

- Công cụ: Audacity với label track, xuất ra txt rồi script chuyển sang JSON. Hoặc Label Studio nếu có sẵn.
- Ranh giới turn: đặt tại điểm bắt đầu âm thanh lời nói và điểm kết thúc, không tính khoảng thở. Sai số chấp nhận 0.1 giây.
- Backchannel ngắn (はい, うん) chen giữa lời người kia: vẫn gán turn riêng cho người nói nó, dù chỉ 0.3 giây. Khi đánh giá, DER dùng collar 0.25 giây nên không quá khắt khe.
- Hai người nói đè nhau: gán cả hai turn chồng lên nhau. Pipeline dùng exclusive mode nên sẽ chỉ chọn một; đây là chỗ cố ý đo xem mất bao nhiêu.
- Tách câu theo dấu `。？！`. Câu không có dấu kết thì tách theo chỗ ngắt hơi rõ.
- Text: viết đúng chính tả chuẩn, kanji theo cách viết thông thường, số viết bằng kanji nếu người nói đọc bằng tiếng Nhật. Không chuẩn hóa thêm; việc chuẩn hóa để script làm.
- Narrator: mọi giọng đọc đề, đọc câu hỏi, đọc phương án đều gán `N`. Tiếng beep, nhạc hiệu không gán.

### 3.6 Kiểm tra chất lượng nhãn

10 clip trong tập dev được hai người gán độc lập. Chạy `scripts/agreement.py` tính:

- DER giữa hai bộ nhãn, collar 0.25 giây. Ngưỡng chấp nhận: dưới 5%.
- CER giữa hai bộ text sau chuẩn hóa. Ngưỡng: dưới 2%.

Vượt ngưỡng thì họp thống nhất lại hướng dẫn, gán lại 10 clip đó, rồi mới gán 40 clip còn lại.

---

## 4. Prototype

Prototype là bộ script trong `scripts/`, không theo Clean Architecture, không có API. Nguyên tắc duy nhất: kết quả thô của model được cache ra file, để quét tham số không phải chạy lại model.

```text
scripts/
├── env_report.py        ghi results/env.json
├── preprocess.py        data/*/audio → work/*/wav16k (ffmpeg mono 16 kHz PCM16)
├── run_asr.py           wav16k → work/asr/<id>.json   (chunks thô của Kotoba, kèm thời gian chạy)
├── run_diar.py          wav16k → work/diar/<id>.json  (turns thô, cả exclusive và thường, kèm embeddings nếu có)
├── match.py             asr + diar + config → work/match/<run>/<id>.json  (chưa re-ASR)
├── resolve.py           chạy re-ASR cho segment ambiguous → work/resolved/<run>/<id>.json
├── postprocess.py       gộp câu, narrator rule → work/final/<run>/<id>.json
├── run_turn_first.py    chế độ B: cắt theo turn rồi ASR → work/final/turn_first/<id>.json
├── evaluate.py          final + labels → results/<run>.json và results/<run>.md
├── sweep.py             lặp match + resolve + postprocess + evaluate trên lưới tham số
├── probe_word_ts.py     thí nghiệm Q6
├── agreement.py         mục 3.6
├── smoke_asr.py, smoke_diar.py
└── lib/
    ├── matcher.py       đúng thuật toán trong spec thiết kế mục 3.4, 3.5; sẽ copy sang domain sau
    ├── turns.py         dọn turn, đánh số lại
    ├── merge.py         gộp câu
    ├── narrator.py      rule narrator
    ├── normalize.py     chuẩn hóa text tiếng Nhật
    └── metrics.py       CER, attribution accuracy, cpCER, DER
```

`lib/matcher.py` viết kèm unit test ngay từ đầu với 8 ca trong spec thiết kế mục 8. Đây là phần duy nhất của prototype được giữ lại khi code thật.

Mỗi lần chạy có một `run_id` và một file `configs/<run_id>.yaml` chứa toàn bộ tham số. Không sửa tham số bằng tay trong code.

---

## 5. Định nghĩa số đo

Mọi số đo nằm trong `lib/metrics.py`, có test với ví dụ tính tay.

### 5.1 Chuẩn hóa text, dùng cho mọi số đo text

Theo thứ tự: `neologdn.normalize`, bỏ toàn bộ khoảng trắng, bỏ dấu câu `。、？！,.?!`, chuyển số full-width về half-width, chữ hoa Latin về chữ thường. Kanji và kana giữ nguyên, không chuyển kana.

### 5.2 CER

`jiwer.cer` trên text đã chuẩn hóa. Hai mức:

- CER toàn clip: nối mọi câu theo thời gian, không quan tâm speaker. Đo chất lượng ASR thuần.
- cpCER: với mỗi speaker tham chiếu, nối text theo thời gian; với mỗi speaker dự đoán cũng vậy; tìm ánh xạ speaker tối ưu bằng thuật toán Hungarian trên ma trận CER; cpCER là CER tổng sau ánh xạ. Đo cả chữ lẫn người cùng lúc.

### 5.3 Tỉ lệ câu gán đúng speaker

Đây là số đo nghiệm thu chính.

1. Ánh xạ speaker dự đoán sang speaker tham chiếu bằng Hungarian trên tổng thời gian chồng lấn giữa turn tham chiếu và turn dự đoán.
2. Với mỗi câu tham chiếu, tìm segment dự đoán khớp nhất: điểm khớp = 0.5 × tỉ lệ chồng lấn thời gian + 0.5 × độ tương tự text (`rapidfuzz.fuzz.ratio` / 100 trên text chuẩn hóa). Nhận khi điểm từ 0.5 trở lên.
3. Câu được tính đúng khi segment khớp có speaker ánh xạ trùng speaker tham chiếu.
4. Câu không tìm được segment khớp tính là sai, ghi riêng vào `n_missing`.
5. Tỉ lệ = số câu đúng / tổng câu tham chiếu. Tính riêng cho câu dialogue và câu narrator.

### 5.4 DER

`pyannote.metrics.diarization.DiarizationErrorRate` với collar 0.25 giây, `skip_overlap=False`. Tính trên turn exclusive của pipeline so với `turns` tham chiếu. Ghi thêm ba thành phần: missed, false alarm, confusion.

### 5.5 Đếm speaker

Tỉ lệ clip có số speaker dự đoán bằng số speaker tham chiếu, tính riêng cho clip có narrator và không có.

### 5.6 Độ trôi timestamp ASR

Với mỗi câu tham chiếu khớp được với segment dự đoán ở 5.3: `|start_pred − start_ref|` và `|end_pred − end_ref|`. Báo trung vị, phân vị 90, cực đại. Dùng cho Q1 và để đặt `orphan_max_dist_s`.

### 5.7 Số liệu vận hành

Thời gian từng bước (ASR, diarization, re-ASR, tổng) chia cho độ dài audio, gọi là RTF. Số segment theo nhánh: direct, ambiguous, orphan, nearest, dropped. Tỉ lệ ambiguous = ambiguous / tổng segment ASR.

---

## 6. Các thí nghiệm, theo thứ tự

Mỗi thí nghiệm có mã, đầu vào, lệnh, đầu ra, và câu hỏi nó trả lời. Không chạy E3 trở đi khi E1 hoặc E2 chưa đạt ngưỡng tối thiểu, vì kết quả matching sẽ không có ý nghĩa.

### E0. Smoke

Mục 2.4. Qua thì ghi `results/env.json`.

### E1. ASR trần (Q1)

```bash
uv run python scripts/run_asr.py --split dev
uv run python scripts/evaluate.py --run asr_only --metrics cer,timestamp_drift
```

Đầu ra: CER toàn clip, phân bố trôi timestamp, danh sách chunk nghi hallucination (text lặp hoặc khớp mẫu bịa).

Ngưỡng tối thiểu để đi tiếp: CER dưới 10% trên tập dev. Trên mức này, vấn đề nằm ở ASR hoặc audio, không phải matching.

Quan sát ghi lại: những mẫu bịa thực tế xuất hiện, để bổ sung danh sách lọc.

### E2. Diarization trần (Q2)

```bash
uv run python scripts/run_diar.py --split dev --min-speakers 2 --max-speakers 3
uv run python scripts/evaluate.py --run diar_only --metrics der,speaker_count
```

Chạy thêm một lần với `--num-speakers` lấy từ `meta.csv` để so sánh.

Ngưỡng tối thiểu: DER dưới 10%, đếm đúng speaker trên 90% clip. Nếu đếm sai nhiều ở clip có narrator, Q2 trả lời là cần `num_speakers` hoặc rule narrator mạnh hơn.

### E3. Hybrid với tham số mặc định (Q3)

```bash
uv run python scripts/match.py --run hybrid_default --config configs/default.yaml
uv run python scripts/resolve.py --run hybrid_default
uv run python scripts/postprocess.py --run hybrid_default
uv run python scripts/evaluate.py --run hybrid_default --metrics all
```

Đầu ra: toàn bộ số đo mục 5. Đây là kết quả tham chiếu cho mọi thí nghiệm sau.

Phân tích bắt buộc: liệt kê mọi câu gán sai, mỗi câu ghi nhánh nó đi (direct, re_asr, nearest), dominance, coverage. Phân loại nguyên nhân: diarization sai, ASR gộp câu, ngưỡng, mẫu bịa, khác. Bảng này quyết định E4 quét cái gì.

### E4. Quét tham số (Q4)

```bash
uv run python scripts/sweep.py --base configs/default.yaml --grid configs/grid.yaml
```

Lưới:

| Tham số | Giá trị |
|---|---|
| `tau_dominance` | 0.60, 0.70, 0.75, 0.80, 0.85 |
| `cut_padding_s` | 0.10, 0.15, 0.20 |
| `min_piece_s` | 0.20, 0.30, 0.50 |
| `orphan_max_dist_s` | 0.30, 0.50, 0.80 |
| `sentence_merge_gap_s` | 0.30, 0.50, 0.80 |

Quét từng tham số một quanh mặc định trước (one-at-a-time), tổng 17 lần chạy. Chỉ quét lưới đầy đủ cho hai tham số nhạy nhất. Re-ASR được cache theo khóa (start, end) nên các lần quét không đổi padding không chạy lại model.

Tiêu chí chọn: tỉ lệ câu gán đúng cao nhất; hòa trong 0.5 điểm thì chọn bộ có tỉ lệ ambiguous thấp hơn; vẫn hòa thì chọn giá trị mặc định.

Bộ chọn được chạy lại trên holdout một lần. Nếu holdout thấp hơn dev quá 2 điểm thì nghi overfit, quay về mặc định.

### E5. turn_first (Q5)

```bash
uv run python scripts/run_turn_first.py --split dev
uv run python scripts/evaluate.py --run turn_first --metrics all
```

So với E3 trên cùng tập: tỉ lệ câu đúng, CER toàn clip, RTF, số segment bị lọc vì bịa chữ. Ghi riêng CER cho câu dưới 1 giây, vì đây là chỗ turn_first dự kiến yếu.

Quyết định: nếu turn_first không kém hybrid quá 0.5 điểm tỉ lệ câu đúng và không kém CER quá 0.5 điểm, chuyển mặc định sang turn_first vì đơn giản hơn. Ngược lại giữ hybrid.

### E6. Word timestamps từ stable-ts (Q6)

```bash
uv run python scripts/probe_word_ts.py data/dev/audio/jft_dev_00{1..5}.wav
```

Script thử ba cách: đọc trường word-level trong output pipeline nếu có; gọi stable-ts trực tiếp trên model Kotoba; dùng `return_timestamps="word"` của transformers. Với mỗi cách, in ra có hay không, và nếu có thì sai lệch trung vị so với ranh giới turn tham chiếu tại các điểm chuyển người nói.

Quyết định: word timestamps dùng được khi sai lệch trung vị dưới 0.15 giây tại điểm chuyển người. Khi đó mở thí nghiệm E6b: thay re-ASR bằng cắt text theo ranh giới, so với E3.

### E7. Rule narrator (Q7)

Trên 25 clip có narrator và 15 clip không có: tỉ lệ phát hiện đúng, tỉ lệ báo nhầm. Ghi riêng hai dấu hiệu: vị trí và text.

Quyết định: giữ rule khi phát hiện đúng từ 95% và báo nhầm dưới 2%. Thấp hơn thì lên kế hoạch dùng speaker embedding so với mẫu narrator đã biết, ngoài phạm vi đợt này.

### E8. Hiệu năng (Q8)

Lấy RTF từ E3 trên GPU. Chạy thêm 10 clip trên CPU hoặc MPS. Ghi RTF từng bước và VRAM đỉnh.

Mục tiêu: RTF tổng dưới 0.5 trên GPU. Trên CPU chỉ ghi nhận, không có ngưỡng.

---

## 7. Ghi nhận kết quả

Mỗi run sinh ra:

- `results/<run_id>.json`: toàn bộ số đo, tham chiếu `env.json`, đường dẫn config, thời gian chạy.
- `results/<run_id>.md`: bảng tóm tắt và bảng câu sai, để đọc nhanh.
- `results/summary.md`: một dòng cho mỗi run, cập nhật bằng `scripts/evaluate.py --append-summary`.

Bảng tổng kết cuối đợt, một dòng mỗi thí nghiệm:

| Run | Câu đúng (dialogue) | Câu đúng (narrator) | cpCER | CER | DER | Ambiguous % | RTF |
|---|---|---|---|---|---|---|---|

Kèm ba kết luận bằng chữ: giá trị mặc định chọn, chế độ mặc định chọn, và danh sách rủi ro còn lại.

---

## 8. Tiêu chí nghiệm thu đợt thử nghiệm

Đợt thử nghiệm xem là xong khi:

1. E0 đến E8 đều có file kết quả trong `results/`.
2. Có bộ tham số được chọn ở E4 và được xác nhận trên holdout.
3. Có quyết định hybrid hay turn_first ở E5, nêu rõ số đo làm căn cứ.
4. Tỉ lệ câu dialogue gán đúng trên holdout từ 98%. Nếu không đạt, bảng câu sai ở E3 phải chỉ rõ nguyên nhân chiếm đa số, và có đề xuất sửa trong spec thiết kế.
5. Spec thiết kế được cập nhật mục 4 (tham số) và mục 1 (chế độ mặc định) theo kết quả.

---

## 9. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Model Community-1 chưa được cấp quyền | `401` hoặc `GatedRepoError` khi tải | Chấp nhận điều khoản trên trang model, kiểm tra token có quyền read |
| Xung đột phiên bản torch giữa pyannote 4 và transformers | Lỗi import hoặc cảnh báo deprecated hàng loạt | Pin theo `pyproject` của pyannote.audio 4.x, cài torch trước, sau đó mới cài transformers |
| stable-ts 2.16.0 kéo phiên bản whisper hoặc numpy cũ | `uv add` báo không giải được dependency | Thử cài stable-ts sau cùng với `--no-deps` rồi bổ sung thủ công; ghi lại vào env.json |
| Kotoba trên MPS cho kết quả khác CUDA | CER trên Mac lệch GPU trên 1 điểm | Chỉ dùng Mac cho smoke và quét tham số; số đo cuối lấy trên GPU |
| Whisper bịa chữ nhiều hơn dự kiến | `n_dropped` trên 10% segment ở E1 | Bổ sung mẫu vào danh sách lọc, cân nhắc chạy VAD của pyannote để bỏ khoảng lặng trước khi ASR |
| Diarization tách narrator và một nhân vật thành cùng speaker | Đếm speaker sai ở clip có narrator trên 10% | Chạy lại E2 với `num_speakers=3` cho clip có narrator, ghi nhận chênh lệch |
| Tập dev thiếu ca khó | Tỉ lệ ambiguous dưới 3% | Bổ sung clip theo hai ô cuối bảng 3.2 trước khi kết luận |
| Nhãn không nhất quán | Agreement ở 3.6 vượt ngưỡng | Dừng, thống nhất lại hướng dẫn, gán lại |

---

## 10. Checklist chuẩn bị

Trước khi chạy E0:

- [ ] Token HF tạo xong, đã chấp nhận điều khoản Community-1
- [ ] Môi trường cài xong, `env_report.py` chạy được
- [ ] ffmpeg có trong PATH
- [ ] 3 clip smoke trong `data/smoke/`
- [ ] 50 clip dev và 10 clip holdout đã chọn theo bảng 3.2, `meta.csv` điền đủ
- [ ] Hướng dẫn gán nhãn mục 3.5 đã được người gán đọc
- [ ] 10 clip gán kép xong, agreement đạt ngưỡng
- [ ] 40 clip còn lại và holdout gán xong
- [ ] `lib/matcher.py` và `lib/metrics.py` có unit test chạy qua
- [ ] `configs/default.yaml` khớp bảng tham số trong spec thiết kế mục 4

Ước lượng công: chuẩn bị môi trường nửa ngày, chọn và gán nhãn 60 clip khoảng 3 ngày công cho một người, viết prototype 2 ngày, chạy và phân tích E1 đến E8 khoảng 2 ngày. Gán nhãn là phần dài nhất và nên bắt đầu sớm nhất, song song với viết prototype.
