# Phụ lục kết quả và chuẩn bị bảo vệ TAMB-DGNN

## Mạch kế thừa

Đồ án cuối kỳ xử lý Taobao toàn nguồn, kiểm tra split, dựng đồ thị và đánh giá Popularity, BPR-MF, LightGCN và TGN-style theo từng tương tác. Đồ án tốt nghiệp kế thừa dữ liệu đã xác minh cùng SHA-256, chuyển mục tiêu sang xếp hạng sản phẩm mua theo người–ngày và kiểm tra lần lượt các thành phần M0–M3. Bốn đối chứng trọng tâm lấy ý tưởng từ TGN, TGAT, DIF-SR và DGSR. Chỉ số cuối kỳ và chỉ số mua theo người–ngày đi kèm giao thức tương ứng khi trình bày.

## Kết quả bổ sung sau bản Word và slide tham chiếu

| Nguồn | Sự kiện sạch | Lịch Train/Validation/Test | NDCG@20 Test M4 | NDCG@20 Test Popularity |
|---|---:|---:|---:|---:|
| Taobao | 100.095.231 | 6/1/2 ngày | 0,163431 | 0,000472 |
| RetailRocket | 2.740.890 | 95/14/28 ngày | 0,032364 | 0,009398 |

Thực nghiệm toàn nguồn trên bảng này dùng M4 và Popularity. M4 có ba seed, mỗi nguồn chọn checkpoint theo NDCG@20 Validation. Taobao và RetailRocket là hai thực nghiệm riêng với 146 ngày quan sát cộng lại. Yêu cầu 365 ngày cần độ phủ bổ sung từ nguồn thực tế.

## Kết quả benchmark PySpark

Trên cùng mẫu gần 5 triệu dòng Taobao, gom Arrow batch giảm số file Parquet từ **77 xuống 10** và đỉnh RSS trung vị từ **884,01 xuống 841,89 MiB**. Tổng thời gian trung vị của hai cấu hình đều khoảng **33,52 giây**. Kết quả đối soát từng bản ghi và số lần lặp có **0 sai khác ở cả sáu lượt**. Xem số liệu theo công đoạn trong notebook 18 và báo cáo benchmark đi kèm gói.

## Kịch bản bảo vệ thử

1. Mở notebook 00 để giải thích phần kế thừa và dùng 02, 08, 09 để xem EDA, ánh xạ node và đồ thị.
2. Dùng notebook 13 mô tả Time2Vec, GATv2, Behavior Attention, GRU và hai mở rộng M1/M2. Khi được hỏi về M3, trình bày phép đối chứng và giới hạn bằng chứng hiện có.
3. Mở notebook 17, nêu kết quả theo từng nguồn và kích thước dữ liệu. Trình bày M4 là mô hình chấm điểm theo cặp và giữ phạm vi test của M0–M3 theo bảng tương ứng.
4. Mở notebook 18, giải thích lợi ích giảm số file và RSS của cấu hình Spark. Nêu quy mô mẫu và tổng thời gian quan sát được.
5. Mở dashboard, chọn `phase2/M4_13`, người dùng `138`, ngày `01/12/2017` và Top-10. Sản phẩm đứng đầu là `1599445`. Có thể mở kết quả đã lưu ở notebook 18.

Nhóm bổ sung ngày tập, người tham gia và các điều chỉnh sau buổi bảo vệ thử. Thông tin bìa và hội đồng lấy từ văn bản chính thức của trường.
