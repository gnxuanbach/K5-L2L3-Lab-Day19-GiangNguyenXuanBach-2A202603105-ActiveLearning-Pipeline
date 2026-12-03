# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (cấu hình cố định: `50` epoch, `imgsz=640`, `freeze=23`)
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test, tổng 102 box: `car` = 84, `truck` = 8, `pedestrian` = 10
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Seed42 theo hướng dẫn (`al.py init --seed 42`) để chọn ngẫu nhiên phân tán từ nhiều đoạn ghi, giúp tập train ban đầu có đa dạng bối cảnh
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không có, tuân thủ đầy đủ [docs/GUIDELINE.md](docs/GUIDELINE.md).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.642 | 0.796 | 0.765 | 0.780 | 0.848 | 0.337 | 0.741 |
| round0 | 20 | 0.725 | 0.867 | 0.765 | 0.812 | 0.920 | 0.635 | 0.620 |
| round1 | 35 | 0.768 | 0.845 | 0.853 | 0.849 | 0.922 | 0.639 | 0.742 |
| round2 | 50 | 0.738 | 0.832 | 0.873 | 0.852 | 0.917 | 0.559 | 0.739 |
| round3 | 65 | 0.762 | 0.829 | 0.853 | 0.841 | 0.911 | 0.637 | 0.738 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 47 / 16 / 2 / 16 / 8 | `d19_097.jpg` (uncertainty `0.9401`, 7 box có conf ≥ 0.05): nhiều xe xếp hàng/chồng lấn một phần nên model phân vân độ tin cậy quanh 0.5 ở các xe ở xa. |
| round2 | 15 / 15 | 35 / 6 / 0 / 3 / 1 | `d19_230.jpg` (uncertainty `0.8013`, 5 box có conf ≥ 0.05): cảnh có cả `car` và `pedestrian`, model phân vân ở vật thể nhỏ và người đi bộ. |
| round3 | 15 / 15 | 25 / 0 / 0 / 3 / 2 | `d19_202.jpg` (uncertainty `0.6142`, 2 box có conf ≥ 0.05): ít đối tượng nhưng độ tin cậy box chưa cao; độ bất định tối đa của các vòng giảm dần từ 0.94 xuống 0.61. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau train, `mAP50` tăng rõ rệt từ `0.642` (baseline) lên `0.725` (`round0`), đạt đỉnh `0.768` (`round1`), giảm nhẹ ở `round2` (`0.738`) rồi phục hồi ở `round3` (`0.762`). `Precision` tăng từ `0.796` lên `0.829–0.867`, `Recall` tăng từ `0.765` lên `0.853–0.873`, và `F1` tăng từ `0.780` lên `0.841` (`round3`). Theo từng lớp ở `round3` so với `baseline`: `car` tăng `0.848 → 0.911`, `truck` tăng mạnh `0.337 → 0.637`, còn `pedestrian` gần tương đương (`0.741 → 0.738`, dù từng tụt xuống `0.620` ở `round0` trước khi phục hồi ở `round1`).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (`+0.300` AP50 từ `0.337` lên `0.637`) do COCO hay xe tải theo chuẩn COCO khác với guideline bài lab, khi được train lại theo đúng tiêu chí mới, model giảm hẳn FP của `truck`. Lớp kém nhất về độ cải thiện là `pedestrian` (`0.741 → 0.738`): tập test chỉ có 10 box `pedestrian` (ở `round3` có `tp = 5`, `fn = 5`, `fp = 3`) và các vòng train đầu ít mẫu người đi bộ.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót (FN):** Trong `results/round3/test_predictions.csv`, ảnh `d19_042.jpg` có nhãn test `pedestrian` nhưng model không dự đoán box `pedestrian` nào ở ngưỡng `conf ≥ 0.25`. Ngoài ra `d19_035.jpg` có box `car` nhỏ cũng bị bỏ sót.
  - **Nhận nhầm (FP):** Ảnh `d19_084.jpg` có dự đoán `truck` (`conf = 0.3556`) trong khi `labels/test.xml` không có box `truck` nào ở ảnh này và còn có dự đoán `pedestrian` `conf = 0.2961` đè lên vị trí box `car` nhỏ. Số lượng mẫu `truck` và `pedestrian` ít
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 (`seed 42`) chọn ngẫu nhiên theo khoảng cách thời gian, nên có cả ảnh đơn giản lẫn ảnh ít vật. Từ vòng 1–3, active learning ưu tiên các ảnh có độ bất định cao (`uncertainty` từ `0.9401` giảm dần xuống `0.6142`), tập trung vào các khung hình đông xe, che khuất một phần hoặc có `truck`/`pedestrian` ở xa. Nhờ vậy số lượng chỉnh sửa pre-label giảm mạnh qua từng vòng (`adjusted`: `16 → 6 → 0`, `added`: `16 → 3 → 3`).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Vì chỉ có 30 ảnh từ 3 đoạn ghi, số lượng mẫu cho lớp hiếm rất nhỏ (`truck` chỉ có 8 box, `pedestrian` chỉ có 10 box, còn `car` chiếm 84/102 box). Do đó `mAP50` tổng thể dễ dao động mạnh chỉ vì 1–2 box `truck` hoặc `pedestrian`, và chưa phản ánh đầy đủ khả năng tổng quát hóa sang các đoạn đường hoặc điều kiện ánh sáng khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi đã hoàn thành đến hết vòng 3 (`round3`, 65 ảnh train) và dừng tại đây vì đã đạt mục tiêu bài lab, độ bất định tối đa của các ảnh được chọn đã giảm xuống `0.6142` và số box cần chỉnh ở `round3` chỉ còn rất ít (`adjusted = 0`, `added = 3`, `deleted = 2`). Nếu có thêm hai giờ, tôi sẽ: bổ sung thêm mẫu `truck` và `pedestrian` từ pool (hoặc tiếp tục thêm 1–2 vòng active learning tập trung vào 2 lớp này) để ổn định AP50 của 2 lớp thiểu số..
