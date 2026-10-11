# Thí nghiệm: căn giờ từng ký tự có làm pipeline JFT tốt hơn không

Ngày: 2026-10-08
Trạng thái: đã duyệt 2026-10-11, kèm sửa đổi ở mục 10
Liên quan: `2026-10-07-jft-speaker-pipeline-design.md` (thiết kế gốc), `2026-10-07-jft-pipeline-experiment-spec.md` (thí nghiệm E0–E8, định dạng nhãn, số đo)
Artifact: kết quả chạy thử bài 43 (private link removed), so sánh ba hướng (private link removed)

---

## 0. Vì sao có thí nghiệm này

Chạy pipeline hiện tại (Kotoba-Whisper v2.1 + pyannote community-1 + ghép theo chồng lấn) trên bài `jft-basic-01-q43` lộ ra 6 lỗi:

| # | Lỗi | Nguồn |
|---|---|---|
| 1 | Giờ của câu do Whisper ghi nối liền nhau, kể cả lúc im lặng (18/19 cặp câu cách nhau 0,0 s; câu 61,7–71,7 s chỉ có ~4 s có tiếng) | ASR |
| 2 | Người đọc đề không thành một speaker riêng: đầu bài gộp với nhân vật S00, cuối bài thành S02 | diarization |
| 3 | Câu dài 12 s có 3 người nói vẫn gán thẳng cho một người, vì ngưỡng người thứ hai là 25% độ dài câu | ghép |
| 4 | Câu rơi vào chỗ im lặng bị gán theo turn gần nhất, có ca nhiều khả năng sai | ghép |
| 5 | Tiếng nói 0,4–2,0 s đầu bài không có turn nào | diarization |
| 6 | Một câu bị Whisper ghi hai lần, bộ lọc không bắt | ASR + lọc |

Lỗi 1 là gốc của 3, 4, 6. Hướng A đề xuất sửa gốc bằng một model căn giờ (forced aligner): giữ chữ của ASR, gắn giờ cho từng ký tự, gán người theo từng ký tự. Thí nghiệm này trả lời bằng số đo: **A có tốt hơn pipeline hiện tại không, tốt hơn bao nhiêu, và đổi model diarization có sửa được lỗi 2, 5 không.**

Phạm vi: chỉ ASR, căn giờ, diarization và ghép. Gán vai (người đọc đề, 男の人, 女の人) do LLM làm ở task sau, không đo ở đây. Nhưng người đọc đề vẫn phải là **một speaker riêng, nhất quán cả bài**, vì LLM cần điều đó.

Ràng buộc: mọi model tự chạy trên máy chủ, giấy phép cho phép dùng thương mại. Pipeline chạy tự động, không người duyệt.

## 1. Câu hỏi cần trả lời

| # | Câu hỏi | Quyết định phụ thuộc |
|---|---|---|
| H1 | Qwen3-ForcedAligner có căn đúng ký tự tiếng Nhật trong audio JFT không? | Có làm tiếp hướng A không (cửa go/no-go) |
| H2 | Hướng A gán đúng người bao nhiêu phần trăm câu, so với pipeline hiện tại? | Chọn A làm mặc định |
| H3 | Hướng A có làm chữ tệ đi không (câu mất, câu thừa, cpCER)? | Chọn A làm mặc định |
| H4 | Cố định `num_speakers` cho pyannote có tách được người đọc đề và bớt sót đầu bài không? | Có bắt buộc biết trước số người nói không |
| H5 | Qwen3-ASR-1.7B có viết đúng chữ hơn Kotoba v2.1 trên JFT không? | Chọn model ASR (câu hỏi phụ) |
| H6 | Thêm bước căn giờ tốn bao nhiêu thời gian? | Yêu cầu phần cứng |

## 2. Các hệ thống đem so

Ký hiệu `<ghép>/<diarization>`. Mọi hệ thống dùng chung một bản ASR đã cache cho mỗi clip, trừ H5.

| Mã | Ghép | Diarization | Ghi chú |
|---|---|---|---|
| `base` | hybrid hiện tại (`run_hybrid`, tham số mặc định) | pyannote, `min=2, max=3` | Mốc so sánh. Đã có. |
| `tf` | `turn_first` | pyannote, `min=2, max=3` | Hướng C. Đã có, chạy kèm vì không tốn công. |
| `A` | căn giờ từng ký tự (mục 3) | pyannote, `min=2, max=3` | Ứng viên chính. |
| `A-n` | như `A` | pyannote, `num_speakers` lấy từ `meta.csv` | Đo riêng tác dụng của việc cố định số người. |

Hướng B (vá pipeline hiện tại) không đem so ở vòng này. Nếu A thất bại ở cửa H1, quay lại xét B.

DiariZen bị loại vì trọng số theo giấy phép CC BY-NC 4.0, cấm dùng thương mại.

Sortformer v2 (`nvidia/diar_streaming_sortformer_4spk-v2`, ký hiệu `A-s`) **hoãn sang đợt sau**: cần NeMo rất nặng, huấn luyện thiên tiếng Anh, và là biến thứ ba làm nhiễu phép so A với base. Chỉ mở lại nếu `A-n` vẫn không tách được người đọc đề (số đo lỗi 2 dưới 90%).

## 3. Hướng A: thuật toán đem thử

Đầu vào cho mỗi clip: wav 16 kHz mono, các câu ASR (chữ, kèm giờ ước chừng), các turn diarization exclusive đã dọn bằng `clean_turns`.

1. **Lọc chữ bịa trước khi căn.** Bỏ câu ASR mà `is_hallucination` bắt. Bỏ câu trùng câu liền trước: độ tương tự text chuẩn hóa từ 0,9 trở lên (`rapidfuzz.fuzz.ratio`). Ghi lý do vào `dropped`.
2. **Căn giờ.** Nối chữ các câu còn lại theo thứ tự, đưa cả đoạn cùng audio vào Qwen3-ForcedAligner-0.6B (giới hạn 5 phút, đủ cho clip JFT dài tối đa 90 s). Model trả giờ theo đơn vị do nó tự tách (tài liệu ghi "word hoặc character level"); adapter quy mọi đơn vị về **từng ký tự**: đơn vị nhiều ký tự thì chia đều khoảng giờ cho các ký tự trong đó. Dấu câu và khoảng trắng không có tiếng, lấy giờ của ký tự liền trước. T0 ghi nhận thực tế model tách tiếng Nhật ở mức nào.
3. **Gán người cho từng ký tự.** Lấy điểm giữa của ký tự. Nếu nằm trong một turn thì gán người của turn đó. Nếu không, gán người của turn gần nhất trong phạm vi `char_max_dist_s` (mặc định 0,3 s). Xa hơn thì gán `unknown`.
4. **Làm mượt.** Một đoạn liên tiếp các ký tự cùng người, dài dưới `min_run_chars` ký tự (mặc định 2) và nằm kẹp giữa hai đoạn cùng một người khác, thì đổi sang người đó. Cách này tránh câu bị băm vụn vì ranh giới turn lệch vài chục mili-giây.
5. **Dựng câu.** Đi theo ký tự, cắt câu tại dấu kết câu `。？！?!` và tại chỗ đổi người. Mỗi câu lấy người có tổng thời lượng ký tự lớn nhất. Giờ bắt đầu là giờ ký tự đầu, giờ kết thúc là giờ ký tự cuối.
6. **Câu `unknown`.** Câu mà toàn bộ ký tự là `unknown` thì gán người của câu liền sau nếu cách nhau dưới 0,5 s, không thì người của câu liền trước. Đánh dấu `via="unknown_fill"` để đếm.
7. **Kiểm tra tốc độ chữ.** Câu có hơn 15 ký tự mỗi giây sau căn giờ thì đánh dấu `warnings: fast_text` và giữ lại. Ngưỡng này để quan sát, chưa dùng để loại.
8. **Đầu ra** giữ định dạng `work/final/<run>/<id>.json` như pipeline hiện tại, với `via` thuộc `aligned` hoặc `unknown_fill`. Nhờ vậy `evaluate.py` và `sweep.py` dùng lại được nguyên.

Tham số mới vào `MatchingConfig`: `char_max_dist_s=0.3`, `min_run_chars=2`, `dup_text_ratio=0.9`, `max_chars_per_s=15`.

Code: adapter `src/jftlab/aligner_qwen.py` (gọi model, trả `CharStamp(char, start, end)`), thuật toán trong `src/jftlab/aligned.py` với hàm `run_aligned(asr_segs, char_stamps, raw_turns, cfg, audio_dur) -> PipelineResult`, thuần Python, không import model, unit test với chữ và giờ giả như `test_pipeline.py`.

## 4. Dữ liệu

Dùng nguyên định dạng nhãn, hướng dẫn gán nhãn và cách kiểm tra chất lượng nhãn của spec thí nghiệm cũ (mục 3.4 đến 3.6). Khác biệt là quy mô nhỏ hơn để có kết quả sớm:

| Tập | Số clip | Dùng để |
|---|---|---|
| smoke | 1: `jft-basic-01-q43` | Cửa H1. Không cần nhãn đầy đủ, chỉ cần nghe. |
| dev | 20 | So sánh mọi hệ thống, chỉnh tham số mục 3 |
| holdout | 5 | Chạy một lần cuối với tham số đã chốt |

20 clip dev chọn sao cho có ít nhất: 12 clip có người đọc đề, 10 clip có câu trả lời ngắn dưới 1 s, 6 clip có chỗ hai người nói sát nhau (nghỉ dưới 0,3 s), 4 clip cùng giới. Nguồn audio: kho JFT dùng trong sản phẩm (dạng URL như bài 43).

5 clip dev được gán nhãn hai lần độc lập để đo độ nhất quán (DER giữa hai bộ dưới 5%, CER dưới 2%).

Để không thiên vị hệ thống nào, người gán nhãn **không** xem kết quả của bất kỳ hệ thống nào. Được phép bắt đầu từ chữ thô của Kotoba, không kèm người, rồi tự sửa chữ, đặt giờ và gán người.

Công cụ hỗ trợ gán nhãn: `scripts/make_label_template.py` đọc cache Kotoba của mỗi clip, sinh `data/<split>/labels/<id>.json` đúng định dạng nhãn với `speaker` để trống là `"?"`, giờ lấy từ ASR làm điểm xuất phát, chữ thô để sửa. Kèm một trang HTML tĩnh `work/label_ui/<id>.html` có nút nghe từng câu, để người gán chỉnh giờ, chữ và người rồi dán JSON về file nhãn. Trang này không hiện kết quả gán người của hệ thống nào. Audio đặt ở `data/<split>/audio/`, kèm `data/<split>/meta.csv` với cột `id, n_speakers, has_narrator`; `preprocess.py` nhận thêm `--urls <file>` để tải từ danh sách URL.

## 5. Số đo

Dùng lại các số đo của spec cũ (mục 5.1 đến 5.7, đã có trong `src/jftlab/metrics.py`): tỉ lệ câu gán đúng người (tách dialogue và narrator), cpCER, CER toàn clip, DER, đếm đúng số speaker, độ trôi giờ, RTF.

Thêm sáu số đo, mỗi số ứng với một lỗi:

| Lỗi | Số đo | Cách tính |
|---|---|---|
| 1 | Độ trôi giờ câu | Trung vị và phân vị 90 của `|start_pred − start_ref|`, `|end_pred − end_ref|` trên câu khớp (đã có) |
| 2 | Người đọc đề nhất quán | Tỉ lệ clip có người đọc đề mà mọi câu narrator tham chiếu khớp về **cùng một** speaker dự đoán, và speaker đó không chứa câu dialogue nào |
| 3 | Câu trộn người | Số câu dự đoán chồng lấn thời gian với câu tham chiếu của từ hai người trở lên (mỗi người ít nhất 0,3 s) |
| 4 | Câu trong im lặng | Số câu dự đoán có dưới 20% thời lượng nằm trong turn tham chiếu |
| 5 | Câu bị mất | `n_missing` (đã có), tách riêng số câu tham chiếu bắt đầu trong 5 s đầu clip |
| 6 | Câu thừa | Số câu dự đoán không khớp câu tham chiếu nào, cộng số cặp câu dự đoán liền kề có độ tương tự text từ 0,9 |

Tất cả số đo mới có unit test với ví dụ tính tay, như các số đo cũ.

## 6. Các bước

### T0. Cửa go/no-go cho máy căn giờ (H1)

Chạy Qwen3-ForcedAligner trên bài 43, dùng chữ Kotoba đã cache, bằng `scripts/t0_gate.py`.

Môi trường: đã kiểm tra `uv pip install --dry-run qwen-asr` ngày 2026-10-11, gói cài chung được với Kotoba (transformers 4.57.6, torch 2.14.1 giữ nguyên, chỉ đổi accelerate). Thêm `qwen-asr` vào extra `models`, không cần môi trường riêng.

Thiết bị: tài liệu Qwen chỉ ghi CUDA. Trên Mac, thử theo thứ tự `mps` với float32, rồi `cpu`. Ghi vào `results/env.json` thiết bị chạy được và thời gian căn giờ bài 43. Nếu không chạy được trên cả hai thì hướng A **chặn ở đây** cho tới khi có máy GPU; báo lại, không tiếp tục T2.

Kiểm tra bằng mắt và tai, kèm số:

- Ít nhất 90% ký tự (không tính dấu câu) có điểm giữa nằm trong vùng có tiếng, đo bằng âm lượng như trang minh họa (ngưỡng 8/100).
- Câu «2人はこの後…» (ghi 61,7–71,7 s) phải co về vùng có tiếng thật, không còn trải 10 s.
- «そうだね。» (ghi 35,02–35,22 s, nằm trong im lặng) phải được đặt vào sau 35,5 s.

Đạt thì làm tiếp T1 trở đi. Không đạt thì dừng hướng A, viết lại báo cáo và quay về xét hướng B.

### T1. Gán nhãn

Gán 25 clip theo mục 4, song song với T2. Đây là phần tốn công nhất, nên bắt đầu ngay khi T0 đạt.

### T2. Cài hướng A và các bổ sung

- Adapter `aligner_qwen.py` (gọi Qwen3-ForcedAligner, trả giờ từng ký tự) và cache ra `work/align/<id>.json`.
- Thuật toán mục 3 trong một module thuần, không import model, có unit test theo kiểu `test_pipeline.py` (chữ và giờ ký tự giả, turn giả).
- Sáu số đo mới ở mục 5.
- `run_pipeline.py --mode aligned`, đọc `work/align/<id>.json` do `scripts/run_align.py` cache.
- `scripts/make_label_template.py` và trang HTML gán nhãn (mục 4).
- Trang nghe đối chiếu `base` và `A` trên bài 43, để kiểm tra bằng tai trước khi có nhãn.

### T3. Chạy và đo

Chạy 4 hệ thống ở mục 2 trên 20 clip dev, từ cache, rồi `evaluate.py` cho từng hệ thống. Nếu cần, quét `char_max_dist_s` (0,2 / 0,3 / 0,5) và `min_run_chars` (1 / 2 / 3) cho `A`, mỗi lần đổi một tham số.

Nhánh phụ, chỉ làm khi T3 chính đã xong: chạy Qwen3-ASR-1.7B (cùng gói `qwen-asr`) trên 20 clip, so CER toàn clip với Kotoba (H5). Nếu Qwen3-ASR thắng rõ (thấp hơn từ 1 điểm CER trở lên), chạy thêm `A` dùng chữ của Qwen3-ASR.

### T4. Holdout và báo cáo

Chạy hệ thống thắng, với tham số đã chốt, trên 5 clip holdout một lần. Viết báo cáo dạng artifact như trang bài 43: bảng số theo hệ thống, sáu số đo theo lỗi, các câu còn gán sai kèm nút nghe.

## 7. Tiêu chí quyết định

So từng cặp trên cùng 20 clip dev. Hướng A được chọn làm mặc định khi đạt **đủ** các điều sau:

1. Tỉ lệ câu dialogue gán đúng người cao hơn `base` ít nhất 3 điểm phần trăm, hoặc đạt từ 98% trở lên.
2. Trên từng clip, số clip A thắng `base` nhiều hơn số clip A thua (đếm theo tỉ lệ câu đúng; hòa không tính).
3. cpCER không tệ hơn `base` quá 0,5 điểm, và số câu mất (lỗi 5) không tăng.
4. Số câu trộn người (lỗi 3) và câu trong im lặng (lỗi 4) giảm so với `base`.
5. Kết quả holdout không thấp hơn kết quả dev quá 3 điểm.

Model diarization: chọn giữa `A` và `A-n` theo số đo người đọc đề nhất quán (lỗi 2), rồi tới tỉ lệ câu đúng. Nếu `A-n` thắng thì sản phẩm cần biết trước số người nói; ghi điều này vào spec thiết kế.

20 clip là cỡ mẫu nhỏ, nên chênh lệch dưới 2 điểm coi là chưa phân biệt được. Khi đó chọn hệ thống đơn giản hơn.

## 8. Rủi ro

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Aligner đặt ký tự sai khi chữ ASR sai | Đoạn ký tự dồn cục, tốc độ chữ trên 15 ký tự/giây | Đếm `fast_text`; nếu thường xuyên, chỉ căn từng câu trong cửa sổ giờ ước chừng của câu đó ± 2 s thay vì cả đoạn |
| `qwen-asr` làm hỏng Kotoba sau khi cài thật | `smoke_asr.py` lỗi sau khi cài | Ghim lại phiên bản theo `uv.lock` trước khi cài; nếu vẫn hỏng, tách môi trường uv riêng cho aligner, trao đổi qua file JSON |
| Aligner không chạy trên MPS hoặc CPU | Lỗi khi tải hoặc align ở T0 | Chặn hướng A, báo lại để tìm máy GPU |
| Aligner tách tiếng Nhật thành đơn vị dài nhiều ký tự | Đơn vị trung bình trên 3 ký tự ở T0 | Chia đều giờ trong đơn vị; nếu điểm chuyển người hay rơi giữa đơn vị, thử align từng câu để đơn vị ngắn hơn |
| Không có GPU trong môi trường hiện tại | RTF đo trên CPU Mac | Ghi RTF CPU để tham khảo; đo GPU khi có máy, trước khi chốt yêu cầu phần cứng |
| Gán nhãn chậm | T1 kéo dài | T0 và T2 không cần nhãn; kết quả đo chỉ cần 20 clip dev |

## 9. Ngoài phạm vi

- Sortformer v2 và mọi model diarization khác ngoài pyannote (xem mục 2).
- Gán vai bằng LLM.
- Hướng B, trừ khi T0 không đạt.
- Chạy trên GPU và tối ưu tốc độ.
- Chuyển prototype sang FastAPI theo Clean Architecture.

## 10. Sửa đổi ngày 2026-10-11

Sau khi kiểm tra môi trường và tài liệu Qwen3-ForcedAligner, và được duyệt:

1. `qwen-asr` cài chung môi trường, bỏ phương án môi trường riêng. Qwen3-ForcedAligner-0.6B: hỗ trợ tiếng Nhật, Apache-2.0, giới hạn 5 phút, output mỗi đơn vị có `text`, `start_time`, `end_time`.
2. Thêm quy tắc quy đơn vị nhiều ký tự về từng ký tự (mục 3 bước 2) và rủi ro tương ứng.
3. Thiết bị trên Mac: thử `mps` rồi `cpu`; không chạy được thì chặn ở T0.
4. Bỏ nhánh Sortformer v2 khỏi đợt này; còn 4 hệ thống `base`, `tf`, `A`, `A-n`.
5. Thêm công cụ gán nhãn (mục 4) vì người gán nhãn là chính chủ dự án, làm song song với T2.
6. H5 (Qwen3-ASR) thành nhánh phụ, chỉ chạy sau khi T3 chính xong.
7. Hai thay đổi treo trong repo (ghim `transformers<5`, `chunk_length_s=0` cho Kotoba) là tiền đề để ASR chạy, commit trước khi bắt đầu T0.
