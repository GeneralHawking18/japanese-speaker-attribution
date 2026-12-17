# Thiết kế: Pipeline gán người nói cho transcript JFT

Ngày: 2026-10-07
Trạng thái: bản nháp chờ duyệt
Tài liệu gốc: một bản phác thảo pipeline ban đầu (không đưa vào repo)

---

## 0. Giả định và phạm vi

Những điều bản phác thảo ban đầu không nói rõ được chốt như sau.

| Giả định | Giá trị chọn | Ảnh hưởng nếu khác |
|---|---|---|
| Nguồn audio | Clip nghe JFT-Basic, 10 đến 90 giây, thu studio, tiếng Nhật | Audio dài hoặc ồn cần thêm VAD và chunking riêng |
| Số người nói | 2 nhân vật hội thoại, có thể thêm 1 narrator đọc đề | Hơn 3 người thì nới `max_speakers` |
| Chế độ xử lý | Batch offline, không realtime | Realtime cần kiến trúc streaming khác hẳn |
| Phần cứng | 1 GPU CUDA cho inference; CPU chạy được nhưng chậm | Trên Mac dùng MPS cho Kotoba, pyannote chạy CPU |
| Ưu tiên | Gán đúng người cho đúng câu > CER > timestamp đẹp > tốc độ | |
| Nhãn role (男の人, 店員) | Ngoài phạm vi pipeline lõi, là bước tùy chọn phía sau | |
| Codebase | Project Python mới, FastAPI, theo feature-based Clean Architecture | |

**Thành công nghĩa là:** trên tập dev gán nhãn tay, tỉ lệ câu gán đúng người nói ≥ 98%, CER chuẩn hóa không tệ hơn Kotoba v2.1 chạy trần quá 0.5 điểm, thời gian xử lý ≤ 0.5 lần độ dài audio trên GPU.

---

## 1. Ba hướng tiếp cận đã cân nhắc

### A. ASR toàn file + diarization + ghép theo chồng lấn, re-ASR đoạn mơ hồ (chọn)

Kotoba chạy trên toàn bộ audio nên giữ được ngữ cảnh và chất lượng chữ tốt nhất. Diarization chạy độc lập. Ghép hai dòng thời gian bằng phép đo chồng lấn. Chỉ các segment cắt ngang ranh giới người nói mới bị cắt và nhận dạng lại.

- Ưu: chất lượng ASR cao nhất, số lần gọi model ít, hai nhánh chạy song song.
- Nhược: cần thuật toán ghép có quy tắc biên rõ ràng. Đây là phần bản phác thảo ban đầu còn thiếu và spec này bổ sung.

### B. Diarization trước, ASR theo từng turn

Chạy diarization, cắt audio theo từng turn exclusive, đưa từng mảnh vào Kotoba. Người nói biết trước theo cấu trúc, không cần ghép.

- Ưu: không có bài toán matching, logic đơn giản.
- Nhược: mất ngữ cảnh giữa các câu, nhiều lần gọi model trên mảnh ngắn, Whisper hay sinh chữ bịa với mảnh dưới 1 giây, sai lệch ranh giới diarization cắt mất âm đầu câu.

Giữ B làm chế độ `turn_first` bật bằng cấu hình để đối chiếu trên tập dev. Nếu dữ liệu JFT thực tế cho thấy B đạt độ chính xác tương đương, chuyển mặc định sang B để giảm độ phức tạp. Quyết định này dựa trên số đo, không dựa trên suy đoán.

### C. Gán theo từng từ bằng word timestamps (kiểu WhisperX)

Cần word timestamps đáng tin cậy. Với tiếng Nhật, cross-attention của Whisper cho timestamp mức từ không ổn định, và WhisperX cần thêm model wav2vec2 tiếng Nhật để căn chỉnh. Thêm model, thêm failure point, không cần cho bài toán gán người theo câu. Loại.

---

## 2. Kiến trúc tổng thể

```text
audio (mp3/wav/m4a)
  │
  ▼
[1] Preprocess ──── ffmpeg → wav mono 16 kHz PCM16; đo độ dài, loudness
  │
  ├──────────────────────────────┐
  ▼                              ▼
[2] ASR                      [3] Diarization
Kotoba-Whisper v2.1          pyannote Community-1
chunk 15 s, punctuator       exclusive mode, min 2 / max 3
  │                              │
  ▼                              ▼
ASR segments                 speaker turns
[start, end, text]           [start, end, label]
  │                              │
  ▼                              ▼
[2b] Lọc hallucination       [3b] Dọn turn: gộp gap < 0.3 s,
                                  bỏ turn < 0.15 s, đánh số lại
  │                              │
  └──────────────┬───────────────┘
                 ▼
[4] Match: overlap, coverage, dominance
                 │
    ┌────────────┼────────────────┐
    ▼            ▼                ▼
 direct       ambiguous         orphan
 gán k*       [5] cắt theo      gán turn gần nhất
              turn + re-ASR     hoặc loại
    │            │                │
    └────────────┴────────────────┘
                 ▼
[6] Postprocess: gộp câu cùng speaker, chuẩn hóa dấu câu
                 ▼
[7] Narrator detection (rule) ──► role = narrator | dialogue
                 ▼
[8] Role inference (tùy chọn, LLM) ──► 男の人 / 女の人 / 店員 / 客
                 ▼
JSON response
```

Bước 2 và 3 độc lập, chạy song song bằng hai worker. Bước 8 nằm ngoài pipeline lõi, gọi qua interface riêng và có thể tắt.

---

## 3. Đặc tả từng bước

### 3.1 Preprocess

- Lệnh: `ffmpeg -i in -ac 1 -ar 16000 -c:a pcm_s16le -f wav out.wav`.
- Lý do vẫn chuẩn hóa dù pyannote tự resample: hai model phải nhìn cùng một tín hiệu để timestamp khớp nhau, và Kotoba nhận mảng float32 16 kHz.
- Từ chối file dài hơn 10 phút với lỗi `AudioTooLongError`. Clip JFT không bao giờ dài tới mức này, giới hạn này chặn nhầm input.
- Lưu mảng audio trong bộ nhớ, truyền cho cả hai model và cho bước re-ASR, không ghi file trung gian.

### 3.2 ASR: Kotoba-Whisper v2.1

Đã kiểm chứng trên model card:

- v2.1 = v2.0 + `punctuators` + `stable-ts`, tích hợp qua custom pipeline, cần `trust_remote_code=True`.
- Gọi `pipe(audio, chunk_length_s=15, return_timestamps=True, generate_kwargs={"language": "ja", "task": "transcribe"})`.
- Khởi tạo pipeline với `punctuator=True`, `batch_size=16`, `torch_dtype=float16` trên GPU.
- Output: `result["chunks"]`, mỗi chunk có `text` và `timestamp=(start, end)`. Timestamp ở mức segment. Word-level chưa được model card khẳng định, không thiết kế dựa vào nó.

Lọc hallucination (bước 2b) chỉ nhìn text, nên chạy được trước khi có diarization. Loại segment khi:

1. Text là lặp n-gram: một cụm 2 đến 6 ký tự lặp ≥ 4 lần liên tiếp.
2. Text nằm trong danh sách mẫu bịa quen thuộc của Whisper tiếng Nhật, ví dụ `ご視聴ありがとうございました`, `おやすみなさい`, `チャンネル登録`.

Sửa, không loại: `end` là `None` (Whisper không đóng được chunk cuối) thì cắt `end` về độ dài audio.

Trường hợp segment không có người nói theo diarization được xử lý ở bước 3.4 dưới nhãn `orphan`, không lọc ở đây, để hai tiêu chí không chồng nhau. Ghi log mọi segment bị loại kèm lý do để tinh chỉnh danh sách sau.

### 3.3 Diarization: pyannote Community-1

Đã kiểm chứng trên model card và blog pyannote:

- Model gated, cần chấp nhận điều khoản trên Hugging Face và truyền `token`. Cần `pyannote.audio` 4.x.
- `output.exclusive_speaker_diarization`: tại mỗi thời điểm chỉ một người nói, thiết kế để ghép với timestamp STT kém chính xác. Dùng cái này cho matching. Giữ `output.speaker_diarization` trong diagnostics để biết chỗ có overlap.
- Tham số: `num_speakers` khi request khai báo chắc chắn; mặc định `min_speakers=2, max_speakers=3`.
- Pipeline tự downmix và resample, nhưng ta truyền mảng đã chuẩn hóa dạng `{"waveform": tensor[1, N], "sample_rate": 16000}`.

Dọn turn (bước 3b):

1. Gộp hai turn liên tiếp cùng nhãn nếu khoảng trống dưới 0.3 giây.
2. Turn ngắn hơn 0.15 giây: gộp vào turn liền kề có cùng nhãn, nếu không có thì loại.
3. Đánh số lại nhãn theo thứ tự xuất hiện lần đầu: người nói đầu tiên là `SPEAKER_00`. Nhãn của pyannote không ổn định giữa các file, đánh số lại để output dễ đọc và test dễ viết.

### 3.4 Match: công thức

Segment ASR \(T=[t_s,t_e]\). Turn \(S_i=[s_i,e_i]\) nhãn \(k_i\). Turn exclusive nên không chồng nhau.

\[
\mathrm{overlap}(T,S_i)=\max\bigl(0,\min(t_e,e_i)-\max(t_s,s_i)\bigr)
\]

\[
O_k=\sum_{i:\,k_i=k}\mathrm{overlap}(T,S_i),\qquad O_{(1)}\ge O_{(2)}\ge\dots
\]

\[
\mathrm{coverage}(T)=\frac{O_{(1)}}{t_e-t_s},\qquad
\mathrm{dominance}(T)=\frac{O_{(1)}}{O_{(1)}+O_{(2)}}
\]

Quyết định, theo thứ tự:

| Điều kiện | Nhãn | Hành động |
|---|---|---|
| \(\sum_k O_k < 0.2\,(t_e-t_s)\) | `orphan` | Nghi hallucination. Nếu đã qua lọc 3.2 mà vẫn orphan: gán turn gần nhất khi \(\mathrm{dist}\le 0.5\) s, ngược lại loại. \(\mathrm{dist}(T,S_i)=\max(0,\,s_i-t_e,\,t_s-e_i)\) |
| \(\mathrm{dominance}\ge\tau\) với \(\tau=0.75\) | `direct` | Gán \(k^*=\arg\max_k O_k\) |
| \(O_{(2)}>\max(0.4\text{ s},\,0.25\,(t_e-t_s))\) hoặc \(\mathrm{dominance}<\tau\) | `ambiguous` | Sang bước 3.5 |

Coverage không tham gia quyết định. Nó chỉ được ghi vào diagnostics; coverage trung bình thấp trên một file là dấu hiệu timestamp ASR trôi, cần xem lại.

Lý do bỏ công thức gốc `confidence = max_overlap / duration`: nó đo độ phủ, không đo mức mơ hồ. Câu `はい。` dài 0.5 giây bị trôi 0.2 giây có coverage 0.6 và dominance 1.0; công thức gốc đẩy nó sang re-ASR vô ích.

### 3.5 Giải quyết segment ambiguous

1. Lấy các điểm cắt \(C=\{e_i : t_s < e_i < t_e\}\), tức mọi ranh giới turn nằm trong segment.
2. Tạo các mảnh \([c_j, c_{j+1}]\) với \(c_0=t_s\), \(c_{m+1}=t_e\). Bỏ mảnh ngắn hơn 0.3 giây, nhập phần audio của nó vào mảnh liền kề.
3. Mỗi mảnh được đệm \(\delta=0.15\) giây về hai phía, kẹp trong \([0, \text{duration}]\).
4. Gửi tất cả mảnh vào Kotoba trong một lần gọi batch, tắt `return_timestamps` vì không cần.
5. Mỗi mảnh nhận speaker của turn chứa nó. Qua lọc hallucination 3.2 lần nữa. Mảnh rỗng sau lọc thì bỏ.
6. Thay segment gốc bằng các mảnh mới, giữ thứ tự thời gian, đánh dấu `via="re_asr"`.

Giới hạn an toàn: nếu một file có hơn 40% segment ambiguous, ghi cảnh báo `high_ambiguity` vào diagnostics. Đây là dấu hiệu diarization hoặc ASR lệch hệ thống, không phải đặc tính dữ liệu.

### 3.6 Postprocess

1. Gộp hai segment liên tiếp cùng speaker khi khoảng trống dưới 0.5 giây và segment trước không kết thúc bằng `。？！`.
2. Chuẩn hóa dấu câu về full-width, cắt khoảng trắng đầu cuối, bỏ khoảng trắng giữa các ký tự Nhật.
3. Làm tròn timestamp 2 chữ số thập phân.

### 3.7 Narrator detection

Rule, chạy trước role inference, không cần model:

- Có đúng 3 speaker, và một speaker không xen kẽ với hai speaker kia: mọi turn của nó nằm trước turn đầu tiên hoặc sau turn cuối cùng của hai speaker còn lại.
- Hoặc text của speaker chứa mẫu đề thi: `問題`, `質問`, `正しいもの`, `聞いてください`, `話しています`, `答え`, `番`.

Cần cả hai dấu hiệu để gán `narrator` khi có 3 speaker; chỉ dấu hiệu text thì ghi cảnh báo `narrator_uncertain` vào diagnostics và không gán.

Speaker thỏa điều kiện nhận `role="narrator"`, các speaker còn lại `role="dialogue"`. Khi `num_speakers=2` được khai báo rõ, bỏ qua bước này.

### 3.8 Role inference (tùy chọn)

Nhận transcript đã gán speaker, trả nhãn vai cho từng speaker dialogue. Gọi qua interface `IRoleInferencer`, hiện thực bằng LLM. Nằm ngoài pipeline lõi, bật bằng tham số request `infer_roles=true`. Spec này không chọn nhà cung cấp LLM; quyết định ở bước implement.

---

## 4. Tham số mặc định

Mọi giá trị nằm trong `MatchingConfig`, đọc từ env, tinh chỉnh trên tập dev.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `tau_dominance` | 0.75 | Ngưỡng gán trực tiếp |
| `second_overlap_min_s` | 0.4 | Overlap người thứ hai đáng kể, tuyệt đối |
| `second_overlap_min_ratio` | 0.25 | Overlap người thứ hai đáng kể, tương đối |
| `orphan_speech_ratio` | 0.20 | Dưới mức này coi là không có người nói |
| `orphan_max_dist_s` | 0.5 | Khoảng cách tối đa để gán turn gần nhất |
| `cut_padding_s` | 0.15 | Đệm khi cắt audio re-ASR |
| `min_piece_s` | 0.30 | Mảnh ngắn hơn bị nhập vào mảnh kề |
| `turn_merge_gap_s` | 0.30 | Gộp turn cùng nhãn |
| `turn_min_s` | 0.15 | Turn ngắn hơn bị gộp hoặc loại |
| `sentence_merge_gap_s` | 0.50 | Gộp câu cùng speaker |
| `min_speakers` / `max_speakers` | 2 / 3 | Khi request không khai `num_speakers` |
| `asr_chunk_length_s` | 15 | Theo model card Kotoba |
| `max_audio_s` | 600 | Từ chối file dài hơn |

---

## 5. Giao diện API

`POST /v1/transcriptions` nhận multipart file, trả JSON đồng bộ vì clip ngắn. Tham số query: `num_speakers` (int, tùy chọn), `infer_roles` (bool, mặc định false), `mode` (`hybrid` mặc định, `turn_first` để đối chiếu).

```json
{
  "language": "ja",
  "duration": 7.45,
  "speakers": [
    { "id": "SPEAKER_00", "role": "dialogue", "label": null },
    { "id": "SPEAKER_01", "role": "dialogue", "label": null }
  ],
  "segments": [
    {
      "speaker": "SPEAKER_00",
      "start": 0.31,
      "end": 3.28,
      "text": "すみません、この電車は新宿に行きますか？",
      "via": "direct",
      "dominance": 1.0,
      "coverage": 0.99
    }
  ],
  "diagnostics": {
    "mode": "hybrid",
    "n_segments_asr": 4,
    "n_direct": 4,
    "n_ambiguous": 0,
    "n_orphan": 0,
    "n_dropped": 0,
    "mean_coverage": 0.98,
    "warnings": []
  }
}
```

`label` được điền khi `infer_roles=true`. `via` nhận `direct`, `re_asr`, `nearest`.

Mã lỗi:

| Lỗi | HTTP | Nguồn |
|---|---|---|
| `UnsupportedAudioError` | 415 | ffmpeg không đọc được |
| `AudioTooLongError` | 413 | Dài hơn `max_audio_s` |
| `DiarizationUnavailableError` | 503 | Thiếu token, model chưa được chấp nhận, lỗi tải |
| `AsrUnavailableError` | 503 | Lỗi tải model Kotoba |
| `EmptyTranscriptError` | 422 | Không có speech sau khi lọc |

---

## 6. Cấu trúc code

Theo feature-based Clean Architecture, feature `transcription`.

```text
src/
├── core/                      config.py (pydantic-settings), logging.py (loguru)
├── features/transcription/
│   ├── domain/
│   │   ├── entities/          asr_segment.py, speaker_turn.py, attributed_segment.py, transcript.py
│   │   ├── services/          overlap_matcher.py      ← thuật toán 3.4, Python thuần, test không mock
│   │   │                      turn_cleaner.py, sentence_merger.py, narrator_detector.py
│   │   ├── interfaces/        i_asr_service.py, i_diarization_service.py,
│   │   │                      i_audio_loader.py, i_role_inferencer.py
│   │   └── exceptions.py
│   ├── application/use_cases/ transcribe_audio.py     ← TranscribeAudioCommand + TranscribeAudioUseCase
│   ├── infrastructure/
│   │   ├── audio/             ffmpeg_audio_loader.py
│   │   └── mappers/           transcript_mapper.py
│   ├── ai/
│   │   ├── models/            kotoba_asr_service.py, pyannote_diarization_service.py
│   │   └── providers/         llm_role_inferencer.py (tùy chọn)
│   └── presentation/          controllers/, presenters/, di_container.py
└── shared/
tests/features/transcription/  mirror src, xem mục 8
artifacts/                     cache model (gitignore)
```

Quy tắc áp dụng:

- `domain/services/overlap_matcher.py` không import torch, không import pyannote. Nhận list entity, trả list entity. Đây là chỗ chứa toàn bộ công thức ở mục 3.4 và 3.5 trừ phần gọi model.
- Use case là thin orchestrator: gọi loader, chạy ASR và diarization song song bằng `asyncio.gather` qua interface, gọi matcher, với segment ambiguous gọi lại `IAsrService.transcribe_batch(pieces)`, gọi merger, trả entity.
- Hai model là `providers.Singleton` trong DI container, tải một lần khi app khởi động, kiểm tra token pyannote ngay lúc đó để lỗi lộ sớm.
- Exception typed trong `domain/exceptions.py`, controller map sang HTTP.

Chữ ký interface chính:

```python
class IAsrService(abc.ABC):
    async def transcribe(self, audio: AudioClip) -> list[AsrSegment]: ...
    async def transcribe_batch(self, clips: list[AudioClip]) -> list[str]: ...

class IDiarizationService(abc.ABC):
    async def diarize(self, audio: AudioClip, num_speakers: int | None,
                      min_speakers: int, max_speakers: int) -> DiarizationResult: ...
    # DiarizationResult.exclusive_turns: list[SpeakerTurn]; .turns: list[SpeakerTurn]
```

---

## 7. Thuật toán tham chiếu

Mã dưới đây là bản tham chiếu cho `overlap_matcher.py`, viết để test không cần mock. Khi implement, giữ đúng ngữ nghĩa.

```python
@dataclass(frozen=True)
class MatchDecision:
    segment: AsrSegment
    status: Literal["direct", "ambiguous", "orphan"]
    speaker: str | None
    dominance: float
    coverage: float
    cut_points: list[float]


def match_segment(seg: AsrSegment, turns: list[SpeakerTurn], cfg: MatchingConfig) -> MatchDecision:
    """Gán người nói cho một segment ASR theo chồng lấn với các turn exclusive."""
    dur = seg.end - seg.start
    per_speaker: dict[str, float] = {}
    for t in turns:
        ov = max(0.0, min(seg.end, t.end) - max(seg.start, t.start))
        if ov > 0:
            per_speaker[t.speaker] = per_speaker.get(t.speaker, 0.0) + ov

    total = sum(per_speaker.values())
    if total < cfg.orphan_speech_ratio * dur:
        return MatchDecision(seg, "orphan", None, 0.0, total / dur, [])

    ranked = sorted(per_speaker.items(), key=lambda kv: kv[1], reverse=True)
    top1 = ranked[0][1]
    top2 = ranked[1][1] if len(ranked) > 1 else 0.0
    dominance = top1 / (top1 + top2)
    coverage = top1 / dur

    second_significant = top2 > max(cfg.second_overlap_min_s, cfg.second_overlap_min_ratio * dur)
    if dominance >= cfg.tau_dominance and not second_significant:
        return MatchDecision(seg, "direct", ranked[0][0], dominance, coverage, [])

    cuts = sorted(t.end for t in turns if seg.start < t.end < seg.end)
    return MatchDecision(seg, "ambiguous", None, dominance, coverage, cuts)
```

Việc tạo mảnh, đệm và gọi re-ASR nằm trong use case vì cần `IAsrService`; việc tính toán mảnh từ `cut_points` là hàm thuần `build_pieces(seg, cuts, turns, cfg)` cũng trong domain.

---

## 8. Kiểm thử và đánh giá

### Unit test, không mock, cho domain services

| Test | Input | Kỳ vọng |
|---|---|---|
| direct cơ bản | 4 câu mẫu trong bản phác thảo ban đầu | 4 `direct`, dominance 1.0 |
| trôi timestamp | 4 câu dịch +0.4 s | vẫn `direct`, coverage giảm, speaker không đổi |
| ambiguous | segment 0.2 đến 6.1, turn A 0.2 đến 3.4, B 3.4 đến 6.1 | `ambiguous`, cut_points = [3.4] |
| câu ngắn trôi | `はい。` 0.5 s trôi 0.2 s | `direct`, coverage 0.6 |
| orphan | segment trong vùng không turn, cách turn gần nhất 0.3 s | `orphan`, gán turn gần nhất, via nearest |
| hallucination | text `ご視聴ありがとうございました` trong khoảng lặng | bị lọc ở 3.2, không tới match |
| mảnh ngắn | cut tạo mảnh 0.2 s | mảnh bị nhập vào mảnh kề |
| gộp câu | hai segment cùng speaker, gap 0.3 s, không dấu kết | gộp thành một |
| narrator | 3 speaker, một speaker chỉ ở đầu và cuối | role narrator |

### UseCase test, mock toàn bộ interface

- Chạy đủ nhánh direct, ambiguous, orphan và xác nhận `transcribe_batch` được gọi đúng số mảnh.
- Diarization raise lỗi thì use case raise `DiarizationUnavailableError`, không nuốt lỗi.

### Integration test, đánh dấu `integration`, cần model thật

- 5 clip JFT mẫu với transcript gán tay. Kiểm tra số speaker, tỉ lệ câu gán đúng, không có segment bị loại nhầm.

### Đánh giá trên tập dev

Tập dev ≥ 50 clip, gán tay speaker và text. Script `scripts/evaluate.py` tính:

| Chỉ số | Công cụ | Ngưỡng nghiệm thu |
|---|---|---|
| Tỉ lệ câu gán đúng speaker | so khớp câu bằng alignment text, mapping speaker tối ưu | ≥ 98% |
| cpCER (CER sau khi nối text theo speaker, mapping tối ưu) | tự viết theo định nghĩa cpWER | ≤ CER thuần + 1.0 |
| CER chuẩn hóa | `neologdn` + `jiwer` | không tệ hơn Kotoba trần 0.5 điểm |
| DER | `pyannote.metrics` | tham khảo, không chặn |
| Tỉ lệ segment ambiguous | diagnostics | tham khảo, kỳ vọng dưới 10% |

Quét \(\tau\) trong {0.6, 0.7, 0.75, 0.8, 0.85} và `cut_padding_s` trong {0.1, 0.15, 0.2}, chọn bộ tốt nhất theo tỉ lệ gán đúng, hòa thì chọn ít re-ASR hơn. Chạy cả `mode=turn_first` trên cùng tập để quyết định có giữ hybrid làm mặc định hay không.

---

## 9. Vận hành

- Python 3.11, quản lý bằng `uv`. Phụ thuộc chính: `torch`, `transformers`, `stable-ts==2.16.0`, `punctuators`, `pyannote.audio>=4.0`, `fastapi`, `dependency-injector`, `loguru`, `pydantic-settings`.
- Không cài `kotoba-whisper-v2.2` hoặc `diarizers` trong cùng môi trường: chúng kéo pyannote 3.1, xung đột với 4.x.
- Env: `HF_TOKEN` bắt buộc, `DEVICE` (`cuda`, `mps`, `cpu`), `MODEL_CACHE_DIR=artifacts/`.
- Tải model lúc khởi động, có health check `GET /healthz` báo hai model đã sẵn sàng.
- Mỗi request ghi một dòng log có `duration`, `n_direct`, `n_ambiguous`, `n_orphan`, `mean_coverage`, thời gian từng bước. Đây là dữ liệu để tinh chỉnh ngưỡng về sau.
- GPU: Kotoba fp16, pyannote fp32. Hai model dùng chung một GPU 8 GB là đủ cho clip ngắn.

---

## 10. Lộ trình triển khai

1. Domain entities, config, `overlap_matcher.py`, `turn_cleaner.py`, `sentence_merger.py`, `narrator_detector.py` kèm unit test. Chưa cần model.
2. `kotoba_asr_service.py` và `pyannote_diarization_service.py`, test tải model và chạy trên 1 clip.
3. Use case, DI, API, integration test 5 clip.
4. Script đánh giá, gán nhãn tập dev 50 clip, quét ngưỡng, chốt mặc định và chốt `hybrid` hay `turn_first`.
5. Role inference tùy chọn.

Bước 1 làm được ngay và không phụ thuộc GPU hay token. Bước 4 là bước quyết định độ chính xác thực tế, mọi con số trong spec này là điểm xuất phát chứ chưa phải giá trị cuối.

---

## 11. Những điều chưa chắc, cần đo

- Word timestamps từ stable-ts trong pipeline v2.1 có dùng được không. Nếu có, bước 3.5 có thể cắt text theo ranh giới thay vì re-ASR, rẻ hơn. Kiểm tra ở bước 2 của lộ trình.
- Mức độ trôi timestamp thực tế của Kotoba trên audio JFT. Quyết định `orphan_max_dist_s`.
- Narrator có xuất hiện trong bao nhiêu phần trăm clip, và rule ở 3.7 bắt được bao nhiêu. Nếu dưới 95%, chuyển narrator detection sang dùng speaker embedding so với một bộ mẫu narrator đã biết.
