# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO). Mọi vòng dùng cùng cấu hình: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, AdamW `lr0=0.001`, `seed=19`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test lấy từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Có 98 box gồm `car` 84, `truck` 4 và `pedestrian` 10. Bộ test đã chốt ở commit `a21ff46` trước khi train, mã băm `fb8a6063bd5ab0795cbbad9462f39d59d68d89c918ea23bad87d32169b996713` khớp trong mọi `metrics.json`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `python tools/al.py init --seed 42` và giữ nguyên danh sách. Lệnh chọn xoay vòng qua 7 đoạn ghi của pool nên mỗi đoạn R01, R02, R03, R07, R08, R09 có 3 ảnh và R10 có 2 ảnh. Hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi giữ cách chọn này vì pool lệch: R01, R03, R07, R08 có 60 ảnh mỗi đoạn, còn R02, R09, R10 chỉ có 6 ảnh. Chọn ngẫu nhiên thuần sẽ gần như bỏ qua ba đoạn ít ảnh. Trải đều giúp tập train đầu có nhiều bối cảnh (đường phố, ánh sáng, mật độ xe) hơn. 20 ảnh này có 48 box: `car` 38, `truck` 5, `pedestrian` 5.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước riêng ngoài [guideline](docs/GUIDELINE.md). Hai điểm tôi áp dụng nhất quán là pickup và SUV luôn gán `car`, và xe đỗ chồng nhau thì gán từng xe còn tách được và cao từ 16 px (ví dụ dãy xe bên trái `d19_024.jpg`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.629 | 0.796 | 0.796 | 0.796 | 0.833 | 0.228 | 0.828 |
| round0 | 20 | 0.667 | 0.752 | 0.806 | 0.778 | 0.887 | 0.417 | 0.698 |
| round1 | 35 | 0.700 | 0.827 | 0.827 | 0.827 | 0.909 | 0.484 | 0.706 |
| round2 | 50 | 0.724 | 0.827 | 0.878 | 0.851 | 0.928 | 0.452 | 0.791 |

mAP50 tăng đều qua từng vòng: +0,038 ở vòng 0, +0,033 ở vòng 1 và +0,024 ở vòng 2. Mức tăng nhỏ dần khi số ảnh train tăng.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 52 / 7 / 2 / 11 / 13 | `d19_012.jpg` (điểm 0,902, 6 box từ conf 0,05) và `d19_085.jpg` (0,887, 9 box). Đây là cảnh đông xe, nhiều xe nhỏ ở xa và xe đỗ chồng nhau. Model chỉ học từ 20 ảnh nên cho nhiều box có độ tin cậy quanh 0,5, và còn lẫn `car`/`truck` (2 box phải đổi lớp, 13 box thừa phải xóa). |
| round2 | 15 / 15 | 44 / 1 / 0 / 3 / 1 | `d19_093.jpg` (0,887, 8 box), đoạn R09 có ít ảnh trong pool và tập train. Các ảnh tiếp theo như `d19_124.jpg` (0,741) và `d19_230.jpg` (0,720) bất định thấp hơn hẳn. Pre-label vòng này tốt hơn nhiều: 44/49 box giữ nguyên, so với 52/85 ở vòng 1. |

Vòng 3: N/A, chưa thực hiện (xem mục 5). Model đã chọn sẵn 15 ảnh trong `selections/round3.txt`. Điểm bất định cao nhất chỉ còn 0,50, gồm hai ảnh không có box gợi ý (`d19_061.jpg`, `d19_080.jpg`) và `d19_211.jpg` (0,499).

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model round2 tăng mAP50 từ 0,629 lên 0,724 (+0,095) và F1 từ 0,796 lên 0,851. Theo lớp, AP50 `car` tăng từ 0,833 lên 0,928, `truck` tăng từ 0,228 lên 0,452, còn `pedestrian` giảm nhẹ từ 0,828 xuống 0,791. Lỗi lớn nhất của baseline là gọi SUV, pickup và xe gần camera là `truck`, vì COCO định nghĩa `truck` rộng hơn guideline (ví dụ `d19_037.jpg`, `d19_070.jpg`, `d19_184.jpg`, `d19_220.jpg`: box `car` bị dự đoán thành `truck` với conf 0,68–0,89). Sau khi train, các ảnh này không còn nhầm lớp.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` tăng nhiều nhất về AP50 (+0,224), vì model học lại ranh giới car/truck theo guideline. Tuy vậy `truck` vẫn kém nhất (0,452, precision 0,40, recall 0,50). Test chỉ có 4 box `truck` nên mỗi box đúng hay sai làm AP50 dao động mạnh (round1 0,484, round2 0,452). Tập train cũng chỉ có 15 box `truck` trên 50 ảnh. `pedestrian` giảm mạnh ở round0 (0,698) rồi hồi lại ở round2 (0,791) nhưng chưa bằng baseline. Có thể vì train chỉ có 13 box `pedestrian`, ít hơn nhiều so với lượng người trong COCO, nên fine-tune làm đầu phát hiện quên bớt lớp này.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - Bỏ sót: `d19_272.jpg` có 2 box `truck` (`[150,118,222,192]` và `[67,130,121,185]`). Model round2 đều dự đoán là `car` (conf 0,57 và 0,41), nên mỗi truck vừa thành FN vừa sinh một FP. Giả thuyết: đây là xe tải nhỏ, hình dáng gần pickup, mà train có rất ít truck nên model nghiêng về `car`. Một ví dụ bỏ sót khác là `d19_253.jpg`: người đi bộ `[259,145,267,173]` rộng 8 px, quá nhỏ và mờ so với các người đi bộ trong tập train.
  - Nhận nhầm: `d19_084.jpg` có box `car` `[105,148,137,181]` với conf 0,80 nhưng không có nhãn test tương ứng. Giả thuyết: đây là một xe bị che phần lớn sau xe gần camera mà lúc gán test tôi đã bỏ theo quy tắc "che gần hết", nên model tự tin nhưng bị tính là FP. Đây là lỗi mơ hồ do nhãn hơn là lỗi model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi, gồm cả các đoạn ít ảnh R02, R09, R10, và trung bình 2,4 box/ảnh. Model chọn ảnh dày đặc xe hơn: vòng 1 có 72 box trên 15 ảnh (4,8 box/ảnh) và toàn bộ lấy từ 4 đoạn dài R01, R03, R07, R08. Vòng 2 có 48 box (3,2 box/ảnh) và bắt đầu lấy R02, R09 khi các cảnh đông xe đã được học. Ảnh model chọn có nhiều xe nhỏ ở xa, xe chồng nhau và xe dễ lẫn car/truck. Đó là chỗ nó dự đoán kém chắc chắn nhất, nên mỗi ảnh mang nhiều thông tin hơn ảnh ngẫu nhiên. Đổi lại, các ảnh này có nhiều box cần sửa nhất (vòng 1 sửa 33/85 box).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 3 đoạn R04, R05, R06, không trùng đoạn nào với pool, nên kết quả đo khả năng tổng quát sang đoạn mới nhưng chỉ đại diện cho ba bối cảnh đó. Số box mỗi lớp rất lệch (84 car, 10 pedestrian, 4 truck). AP50 `truck` và `pedestrian` có thể đổi 0,1–0,2 chỉ vì một hai box, nên chênh lệch nhỏ giữa các vòng (ví dụ truck 0,484 → 0,452) không đủ để kết luận model tốt hơn hay kém hơn. Kết luận đáng tin nhất là xu hướng tăng của `car` và mAP50 tổng. Mỗi vòng chỉ train một lần với một seed nên tôi chưa đo được độ dao động do ngẫu nhiên.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì đã đủ 2 vòng active learning theo yêu cầu, và vòng 3 không đổi điểm rubric. Mức tăng mAP50 cũng đã nhỏ dần (+0,024 ở vòng 2), và điểm bất định cao nhất cho vòng 3 chỉ còn 0,50. Nếu có thêm hai giờ, tôi sẽ: (1) làm vòng 3 với 15 ảnh đã chọn; (2) tìm thêm ảnh có `truck` và `pedestrian` trong pool để cân bằng lớp, vì đây là hai lớp yếu nhất; (3) train lại round2 với vài seed để biết chênh lệch giữa các vòng có vượt mức dao động ngẫu nhiên không; (4) rà lại các ảnh test mơ hồ như `d19_084.jpg` để chắc nhãn test nhất quán với guideline, nhưng làm trước khi xem kết quả vòng mới để không chỉnh test theo model.
