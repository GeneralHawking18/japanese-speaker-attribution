# Thí nghiệm: căn giờ từng ký tự có làm pipeline JFT tốt hơn không

Ngày: 2026-10-08
Trạng thái: bản nháp chờ duyệt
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
| H4 | Cố định `num_speakers`, hoặc đổi sang Sortformer v2, có tách được người đọc đề và bớt sót đầu bài không? | Chọn model diarization |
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
| `A-s` | như `A` | Sortformer v2 (`nvidia/diar_streaming_sortformer_4spk-v2`) | Đo model diarization khác. |

Hướng B (vá pipeline hiện tại) không đem so ở vòng này. Nếu A thất bại ở cửa H1, quay lại xét B.

DiariZen bị loại vì trọng số theo giấy phép CC BY-NC 4.0, cấm dùng thương mại.

## 3. Hướng A: thuật toán đem thử

Đầu vào cho mỗi clip: wav 16 kHz mono, các câu ASR (chữ, kèm giờ ước chừng), các turn diarization exclusive đã dọn bằng `clean_turns`.

1. **Lọc chữ bịa trước khi căn.** Bỏ câu ASR mà `is_hallucination` bắt. Bỏ câu trùng câu liền trước: độ tương tự text chuẩn hóa từ 0,9 trở lên (`rapidfuzz.fuzz.ratio`). Ghi lý do vào `dropped`.
2. **Căn giờ.** Nối chữ các câu còn lại theo thứ tự, đưa cả đoạn cùng audio vào Qwen3-ForcedAligner-0.6B (giới hạn 5 phút, đủ cho clip JFT dài tối đa 90 s). Nhận giờ bắt đầu và kết thúc cho từng ký tự. Dấu câu không có tiếng, lấy giờ của ký tự liền trước.
3. **Gán người cho từng ký tự.** Lấy điểm giữa của ký tự. Nếu nằm trong một turn thì gán người của turn đó. Nếu không, gán người của turn gần nhất trong phạm vi `char_max_dist_s` (mặc định 0,3 s). Xa hơn thì gán `unknown`.
4. **Làm mượt.** Một đoạn liên tiếp các ký tự cùng người, dài dưới `min_run_chars` ký tự (mặc định 2) và nằm kẹp giữa hai đoạn cùng một người khác, thì đổi sang người đó. Cách này tránh câu bị băm vụn vì ranh giới turn lệch vài chục mili-giây.
5. **Dựng câu.** Đi theo ký tự, cắt câu tại dấu kết câu `。？！?!` và tại chỗ đổi người. Mỗi câu lấy người có tổng thời lượng ký tự lớn nhất. Giờ bắt đầu là giờ ký tự đầu, giờ kết thúc là giờ ký tự cuối.
6. **Câu `unknown`.** Câu mà toàn bộ ký tự là `unknown` thì gán người của câu liền sau nếu cách nhau dưới 0,5 s, không thì người của câu liền trước. Đánh dấu `via="unknown_fill"` để đếm.
7. **Kiểm tra tốc độ chữ.** Câu có hơn 15 ký tự mỗi giây sau căn giờ thì đánh dấu `warnings: fast_text` và giữ lại. Ngưỡng này để quan sát, chưa dùng để loại.
8. **Đầu ra** giữ định dạng `work/final/<run>/<id>.json` như pipeline hiện tại, với `via` thuộc `aligned` hoặc `unknown_fill`. Nhờ vậy `evaluate.py` và `sweep.py` dùng lại được nguyên.

Tham số mới vào `MatchingConfig`: `char_max_dist_s=0.3`, `min_run_chars=2`, `dup_text_ratio=0.9`, `max_chars_per_s=15`.

## 4. Dữ liệu

Dùng nguyên định dạng nhãn, hướng dẫn gán nhãn và cách kiểm tra chất lượng nhãn của spec thí nghiệm cũ (mục 3.4 đến 3.6). Khác biệt là quy mô nhỏ hơn để có kết quả sớm:

| Tập | Số clip | Dùng để |
|---|---|---|
| smoke | 1: `jft-basic-01-q43` | Cửa H1. Không cần nhãn đầy đủ, chỉ cần nghe. |
| dev | 20 | So sánh mọi hệ thống, chỉnh tham số mục 3 |
| holdout | 5 | Chạy một lần cuối với tham số đã chốt |

20 clip dev chọn sao cho có ít nhất: 12 clip có người đọc đề, 10 clip có câu trả lời ngắn dưới 1 s, 6 clip có chỗ hai người nói sát nhau (nghỉ dưới 0,3 s), 4 clip cùng giới. Nguồn audio: kho JFT dùng trong sản phẩm (dạng URL như bài 43).

5 clip dev được gán nhãn hai lần độc lập để đo độ nhất quán (DER giữa hai bộ dưới 5%, CER dưới 2%).

Để không thiên vị hệ thống nào, người gán nhãn **không** xem kết quả của bất kỳ hệ thống nào. Được phép bắt đầu từ chữ thô của Kotoba, không kèm giờ và không kèm người, rồi tự sửa chữ, đặt giờ và gán người.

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

Chạy Qwen3-ForcedAligner trên bài 43, dùng chữ Kotoba đã cache. Nếu `qwen-asr` xung đột phiên bản `transformers` với Kotoba (đã phải ghim `transformers<5`), chạy aligner trong một môi trường uv riêng và trao đổi qua file JSON.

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
- Adapter Sortformer v2, đầu ra cùng định dạng `work/diar_<tên>/<id>.json` như pyannote.
- Sáu số đo mới ở mục 5.
- `run_pipeline.py --mode aligned`.

### T3. Chạy và đo

Chạy 5 hệ thống ở mục 2 trên 20 clip dev, từ cache, rồi `evaluate.py` cho từng hệ thống. Nếu cần, quét `char_max_dist_s` (0,2 / 0,3 / 0,5) và `min_run_chars` (1 / 2 / 3) cho `A`, mỗi lần đổi một tham số.

Song song: chạy Qwen3-ASR-1.7B trên 20 clip, so CER toàn clip với Kotoba (H5). Nếu Qwen3-ASR thắng rõ (thấp hơn từ 1 điểm CER trở lên), chạy thêm `A` dùng chữ của Qwen3-ASR.

### T4. Holdout và báo cáo

Chạy hệ thống thắng, với tham số đã chốt, trên 5 clip holdout một lần. Viết báo cáo dạng artifact như trang bài 43: bảng số theo hệ thống, sáu số đo theo lỗi, các câu còn gán sai kèm nút nghe.

## 7. Tiêu chí quyết định

So từng cặp trên cùng 20 clip dev. Hướng A được chọn làm mặc định khi đạt **đủ** các điều sau:

1. Tỉ lệ câu dialogue gán đúng người cao hơn `base` ít nhất 3 điểm phần trăm, hoặc đạt từ 98% trở lên.
2. Trên từng clip, số clip A thắng `base` nhiều hơn số clip A thua (đếm theo tỉ lệ câu đúng; hòa không tính).
3. cpCER không tệ hơn `base` quá 0,5 điểm, và số câu mất (lỗi 5) không tăng.
4. Số câu trộn người (lỗi 3) và câu trong im lặng (lỗi 4) giảm so với `base`.
5. Kết quả holdout không thấp hơn kết quả dev quá 3 điểm.

Model diarization: chọn giữa `A`, `A-n`, `A-s` theo số đo người đọc đề nhất quán (lỗi 2), rồi tới tỉ lệ câu đúng. Nếu `A-n` thắng thì sản phẩm cần biết trước số người nói; ghi điều này vào spec thiết kế.

20 clip là cỡ mẫu nhỏ, nên chênh lệch dưới 2 điểm coi là chưa phân biệt được. Khi đó chọn hệ thống đơn giản hơn.

## 8. Rủi ro

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Aligner đặt ký tự sai khi chữ ASR sai | Đoạn ký tự dồn cục, tốc độ chữ trên 15 ký tự/giây | Đếm `fast_text`; nếu thường xuyên, chỉ căn từng câu trong cửa sổ giờ ước chừng của câu đó ± 2 s thay vì cả đoạn |
| Xung đột thư viện giữa `qwen-asr` và Kotoba | Cài đặt hỏng hoặc Kotoba lỗi lại | Môi trường uv riêng cho aligner, trao đổi qua file |
| Sortformer huấn luyện chủ yếu tiếng Anh | DER trên JFT cao hơn pyannote | Chỉ là một nhánh so sánh, không chặn hướng A |
| Không có GPU trong môi trường hiện tại | RTF đo trên CPU Mac | Ghi RTF CPU để tham khảo; đo GPU khi có máy, trước khi chốt yêu cầu phần cứng |
| Gán nhãn chậm | T1 kéo dài | T0 và T2 không cần nhãn; kết quả đo chỉ cần 20 clip dev |

## 9. Ngoài phạm vi

- Gán vai bằng LLM.
- Hướng B, trừ khi T0 không đạt.
- Chạy trên GPU và tối ưu tốc độ.
- Chuyển prototype sang FastAPI theo Clean Architecture.
