# Kịch bản bảo vệ TAMB-DGNN theo notebook

Thời lượng dự kiến **14 phút 30 giây**, chưa tính hỏi đáp. Mở project trong PyCharm. **Số ô trong kịch bản đếm từ 1, gồm cả ô Markdown và ô mã**, theo thứ tự từ trên xuống. Dùng tiêu đề hoặc đoạn mã in đậm để tìm nhanh vì nhãn `In [n]` thay đổi theo lần chạy.

Mở sẵn các tab theo bảng. Trong buổi bảo vệ, đọc kết quả đã lưu và giữ `RUN_ETL`, `RUN_LINK_TAOBAO`, `RUN_GRAPH_5K`, `RUN_FULL` và `RUN_ABLATIONS` ở `False`. Nếu dùng bản ZIP, mở trước `demo_offline/START-DEMO.cmd`. Có thể trình bày bằng kết quả đã lưu ở ô 7 của notebook 18.

| Thời gian | Notebook và ô cần mở | Chỉ trên màn hình |
|---|---|---|
| 0:00–0:45 | [00 · Bắt đầu](../notebooks/00_bat_dau.ipynb), ô 1 → 2 | Bài toán và lưu đồ EDA → node/edge |
| 0:45–1:55 | [01 · Đọc và làm sạch](../notebooks/01_doc_va_lam_sach.ipynb), ô 3 → 4 → 6 → 8 | Đường dẫn CSV, năm cột Taobao, quy tắc lọc và số dòng sạch |
| 1:55–3:15 | [02 · EDA](../notebooks/02_eda_taobao.ipynb), ô 2, rồi ô 5 và 6 | Phân bố hành vi và biểu đồ theo ngày |
| 3:15–4:00 | [03 · Chia tập](../notebooks/03_kiem_tra_chia_tap.ipynb), ô 10 → 12 | Số dòng, các mốc thời gian, kiểm tra giao tập |
| 4:00–5:10 | [08 · Ánh xạ node](../notebooks/08_anh_xa_node.ipynb), ô 2 → 11 | Số User/Item và lệnh đánh chỉ số |
| 5:10–7:00 | [09 · Dựng đồ thị](../notebooks/09_dung_do_thi.ipynb), ô 2 → 15 → 17 → 9 | Hình 100.000 node, cặp Train, hai chiều, luồng sự kiện TGN |
| 7:00–7:45 | [11 · Nghiệm thu đồ thị](../notebooks/11_nghiem_thu_do_thi.ipynb), ô 16 | Sáu kiểm tra đạt và quy tắc chống rò rỉ |
| 7:45–8:45 | [12 · Snapshot người–ngày](../notebooks/12_snapshot_nguoi_ngay.ipynb), ô 3 → 5 | Mốc đầu ngày và mục tiêu mua trong ngày |
| 8:45–9:55 | [13 · Mô hình](../notebooks/13_bon_cong_trinh_va_mo_hinh.ipynb), ô 1 | Kiến trúc M0–M3, bốn công trình và cách tính điểm M4 |
| 9:55–10:30 | [15 · Kết quả baseline](../notebooks/15_validation_test_baseline.ipynb), ô 2 | Kết quả Taobao theo từng tương tác đã lưu |
| 10:30–11:45 | [16 · Huấn luyện](../notebooks/16_huan_luyen_goi_y_mua.ipynb), ô 7 | Cột `loss`, `NDCG@20 Validation` và `selected` |
| 11:45–13:30 | [17 · Validation và Test](../notebooks/17_validation_test_va_ablation.ipynb), ô 3 → 4 | Bảng hai nguồn và kết quả theo seed |
| 13:30–14:30 | [18 · Benchmark và demo](../notebooks/18_benchmark_demo_va_bao_ve.ipynb), ô 6 → 7 | Một lượt dự đoán Top-10 và kết luận |

## 00–03 · Từ CSV gốc đến EDA và chia tập

**00, ô 2 — “Từ EDA đến node và edge”.** Chỉ từng khối trên lưu đồ, theo thứ tự CSV → làm sạch → EDA → kiểm tra chia theo ngày → ánh xạ node → hai nhánh đồ thị và sự kiện.

> Kính thưa Hội đồng, đồ án giải quyết bài toán xếp hạng sản phẩm người dùng có khả năng mua trong ngày. Nhóm kế thừa bộ dữ liệu và các baseline Taobao đã làm ở cuối kỳ. Lưu đồ bắt đầu từ CSV gốc, qua làm sạch và EDA để kiểm tra dữ liệu, sau đó chia theo thời gian và ánh xạ ID. Từ bước ánh xạ, một nhánh tạo đồ thị tĩnh từ Train cho LightGCN, nhánh còn lại giữ từng sự kiện và thời điểm cho TGN.

**01, ô 3–4 — bảng “File CSV gốc” và “Taobao · 5 dòng gốc đầu tiên”.** Chỉ vào đường dẫn, rồi chỉ lần lượt `user_id`, `item_id`, `category_id`, `behavior`, `timestamp`. Kéo xuống ô 6 “Quy tắc làm sạch” và ô 8 “Dòng gốc/Dòng sạch”.

> Nhóm đọc CSV Taobao bằng PySpark với schema cố định. Taobao ghi thời gian theo giây, RetailRocket theo mili giây nên hai nguồn được chuẩn hóa trước khi chia tập. Taobao có 100.150.807 dòng gốc. Sau khi loại 55.576 dòng nằm ngoài cửa sổ quan sát, còn 100.095.231 dòng sạch. Lần nghiệm thu tái lập đủ 201 tệp Parquet và đối chiếu số lần xuất hiện của bản ghi. Các lượt tương tác lặp hợp lệ được giữ vì chúng mang thông tin về hành vi.

**02, ô 2 — “Sáu hình EDA để bảo vệ”.** Mở liên kết **Phân bố hành vi** trước, sau đó trở về hình **Tương tác theo ngày** trong ô 2. Nếu cần chỉ mã, dùng ô 5 `BEHAVIOR DISTRIBUTION` và ô 6 `DAILY INTERACTIONS`.

> Hành vi xem chiếm khoảng 89,58% số lượt tương tác, còn mua chiếm khoảng 2,01%. Vì vậy, nhóm dùng các hành vi như xem và thêm giỏ làm tín hiệu lịch sử, còn mua là nhãn cho bài toán tốt nghiệp. Biểu đồ theo ngày xác nhận Taobao có chín ngày và mật độ tương tác thay đổi theo ngày. Hai biểu đồ bậc ở ô 7 và 8 cho thấy số đối tác khác nhau của từng User hoặc Item có phân bố lệch. Đây là mô tả về độ thưa và độ phổ biến của các node.

**03, ô 10 — “Đếm trực tiếp và kiểm tra thời gian, giá trị”.** Chỉ ba dòng của bảng, xuống ô 12 “Chứng minh ba tập không giao nhau”.

> Train có 61.795.767 sự kiện từ 25 đến 30/11/2017. Validation có 10.859.436 sự kiện ngày 01/12. Test có 27.440.028 sự kiện từ 02 đến 03/12. Tất cả dùng UTC+8. Mỗi dòng thuộc đúng một cửa sổ thời gian. Cùng một User hay Item có thể xuất hiện ở nhiều tập, phù hợp với việc dùng lịch sử của họ để dự đoán tương lai.

## 08–11 · Tạo node, cạnh và kiểm tra rò rỉ

**08, ô 2 — “Node trước khi dựng cạnh”, rồi ô 11 có `ROW_NUMBER()` và `is_train_known`.**

> Một ID người dùng là một node User, một ID sản phẩm là một node Item. Nhóm đánh số liên tục từ 0 trong từng loại. ID có trong Train được đánh số trước, sau đó thêm ID mới ở Validation rồi Test vào registry và gắn cờ cold-start. Train có 987.717 User và 3.490.684 Item. Registry của cả ba tập có 987.991 User và 4.161.138 Item. Registry giúp định danh đầy đủ khi đánh giá. Embedding và tập ứng viên huấn luyện dùng những ID đã có trong Train.

**09, ô 2 — “Hình đồ thị dùng trong báo cáo”.** Chỉ hai phía User/Item. Chuyển ô 15 có `GROUP BY 1,2`, ô 17 có `v=NU+i`, rồi ô 9 có `ORDER BY e.timestamp,e.source_record_id`.

> Với LightGCN, nhóm gom những tương tác cùng cặp User–Item trong Train. Ví dụ, một người xem rồi thêm cùng một sản phẩm vào giỏ thì cặp đó sinh một liên kết và lưu số lần tương tác riêng. Có 48.003.309 cặp duy nhất. Mỗi cặp sinh hai chiều truyền thông điệp, thành 96.006.618 cạnh có hướng. Trong mảng cạnh, chỉ số Item được cộng với số User để hai loại node có dải chỉ số riêng. Trọng số mỗi chiều là một chia căn bậc hai của tích bậc User và Item, tính từ đồ thị Train.
>
> Với TGN, các lượt xem, thêm giỏ và mua vẫn là các sự kiện riêng. Mỗi sự kiện có timestamp và loại hành vi. Khi timestamp trùng, mã dòng nguồn giúp sắp thứ tự lưu trữ ổn định. Khi chấm tại thời điểm t, bộ lấy mẫu chỉ lấy lân cận có timestamp nhỏ hơn t. Hình trên màn hình là phần minh họa có 50.000 User, 50.000 Item và 18.000 cạnh thật được chọn để vẽ.

**11, ô 16 — “Nghiệm thu 6/6”.** Dừng ở bảng tổng kết.

> Nhóm kiểm định ánh xạ một-một, quét toàn bộ cạnh LightGCN và đối chiếu đủ 100.095.231 sự kiện TGN về nguồn. Notebook 10 kiểm cả trường hợp sai như lấy hàng xóm cùng timestamp hoặc tương lai. Khâu nghiệm thu đồ thị đạt 6/6.

## 12–16 · Bài toán dự đoán, mô hình và huấn luyện

**12, ô 3 và ô 5 — “Mốc dự đoán và snapshot”.**

> Ở đồ án tốt nghiệp, một truy vấn tương ứng với một người dùng tại đầu ngày D. Đầu vào là lịch sử trước mốc đầu ngày. Nhãn là tập sản phẩm người đó mua trong ngày D. Hệ thống chấm xong mới đưa sự kiện ngày D vào lịch sử. Mỗi nguồn dùng danh mục Train và lịch chia riêng. Taobao chia 6/1/2 ngày, còn RetailRocket chia 95/14/28 ngày, tương ứng Train, Validation, Test.

**13, ô 1 — “Từ dữ liệu đến điểm dự đoán”.** Dùng bảng bốn công trình để trả lời nếu Hội đồng hỏi về các đối chứng.

> Ở TAMB-DGNN Base, Time2Vec mã hóa độ trễ, Temporal GATv2 truyền thông điệp, Behavior Attention gộp các kênh hành vi, GRU cập nhật bộ nhớ và Adaptive Gate kết hợp đầu ra snapshot với trạng thái dài hạn. M1 thêm decay theo ngữ cảnh, M2 thêm mã hóa chuyển tiếp hành vi và M3 kết hợp hai thành phần. Bốn đối chứng lần lượt kiểm tra tín hiệu hành vi theo TGN, độ trễ theo TGAT, tách attention theo DIF-SR và lịch sử liên chuỗi theo DGSR.
>
> Phần chạy toàn nguồn sử dụng M4 và Popularity. M4 chấm điểm từng cặp User–Item từ tần suất và độ mới của các hành vi trong lịch sử. Hàm BPR tối ưu để điểm sản phẩm dương cao hơn điểm sản phẩm âm đã lấy mẫu.

**15, ô 2 — “Kết quả baseline đã lưu”.** Chỉ chú thích biểu đồ hoặc mở bảng theo seed. Khi cần chỉ quy trình, notebook 14 ô 20 chấm Validation; notebook 15 ô 11 khóa cấu hình và ô 15 chấm Test.

> Ở giao thức cuối kỳ, bốn baseline chấm theo từng tương tác Taobao. BPR-MF đạt NDCG@20 Test trung bình khoảng 0,001446 trên 27.440.028 tương tác cho mỗi seed. Bảng tiếp theo sẽ dùng truy vấn người–ngày và nhãn mua, nên mỗi bảng trả lời một câu hỏi đánh giá riêng.

**16, ô 7 — bảng `epoch`, `loss`, `NDCG@20 Validation`, `selected`.** Với seed 13, chỉ hàng được chọn của mỗi nguồn. Ô 4 chứa lệnh chạy toàn nguồn và dùng để giải thích khi được hỏi về mã chạy.

> Train cập nhật trọng số. Validation chấm NDCG@20 để chọn epoch. Test được chấm sau khi đã chốt checkpoint. M4 chạy ba seed 13, 42, 73 và tối đa hai epoch. Cả ba seed Taobao chọn epoch 2, cả ba seed RetailRocket chọn epoch 1. Ví dụ seed 13 có loss khoảng 0,701612 tại checkpoint Taobao và 0,684360 tại checkpoint RetailRocket. Loss đo mục tiêu học thứ hạng cặp trong Train. Chỉ số đánh giá chất lượng xếp hạng trên Validation và Test là NDCG@20, Recall@20 và Hit Rate@20.

## 17–18 · Kết quả, demo và kết luận

**17, ô 3 — bảng tổng hợp.** Lần lượt chỉ hàng Validation và Test của mỗi nguồn. Mở ô 4 nếu Hội đồng hỏi về seed. Ô 5 có bảng theo ngày và nhóm warm/cold.

| Nguồn | Tập | Truy vấn người–ngày | NDCG@20 M4 | NDCG@20 Popularity | Recall@20 M4 |
|---|---|---:|---:|---:|---:|
| Taobao | Validation | 139.971 | 0,160709 | 0,000521 | 0,238755 |
| Taobao | Test | 347.712 | 0,163431 | 0,000472 | 0,245815 |
| RetailRocket | Validation | 1.173 | 0,069713 | 0,015368 | 0,092399 |
| RetailRocket | Test | 2.396 | 0,032364 | 0,009398 | 0,047530 |

> NDCG@20 ưu tiên sản phẩm mua được xếp gần đầu danh sách. Recall@20 đo tỷ lệ sản phẩm mua xuất hiện trong Top-20. Kết quả M4 là trung bình ba seed. Trên Test Taobao, NDCG@20 của M4 là 0,163431 so với 0,000472 của Popularity. Trên RetailRocket, kết quả tương ứng là 0,032364 và 0,009398. M4 cao hơn Popularity trong từng nguồn theo giao thức đã khóa. Các so sánh M0–M3 và ablation trên mẫu Taobao 5.000 người được báo cáo theo phạm vi thực nghiệm của từng bảng.

**18, ô 6 và 7 — “Demo Python và dashboard”.** Chọn `phase2/M4_13`, User **138**, ngày **01/12/2017** và **Top-10**. Chỉ sản phẩm đầu **1599445** và lịch sử đầu vào. Nếu Hội đồng hỏi hiệu năng, mở ô 5 với bảng benchmark.

> Đây là một ca suy luận trên checkpoint demo Taobao 5.000 người. Hệ thống nhận User và ngày dự đoán, đọc lịch sử trước mốc cắt và trả danh sách Top-10, với sản phẩm 1599445 đứng đầu. Đồ án đã tái lập được hơn 100 triệu dòng Taobao sạch, kiểm định đồ thị và đánh giá riêng hai nguồn. Độ phủ thực tế là 9 ngày Taobao và 137 ngày RetailRocket, nên mục tiêu 365 ngày chưa đạt. Em xin cảm ơn Hội đồng.

## Ô dự phòng khi Hội đồng hỏi

| Câu hỏi | Mở ô | Trả lời ngắn |
|---|---|---|
| Đã kiểm tra dòng lỗi và giao tập bằng cách nào? | [04](../notebooks/04_kiem_tra_dong_thoi_gian.ipynb) ô 12 và 14, [05](../notebooks/05_kiem_tra_giao_tap.ipynb) ô 12 và 14 | Quét toàn bộ các tập, kiểm tra giá trị và mốc thời gian rồi đối chiếu từng cặp tập theo khóa tương tác. |
| Làm sao biết duyệt hết CSV? | [06](../notebooks/06_nghiem_thu_du_lieu.ipynb) ô 8, 10 và 16 | Đọc theo khối 500.000 dòng, đối chiếu đủ 201 Parquet và ghi báo cáo nghiệm thu 6/6. |
| Có loại ID mới ở Test không? | [07](../notebooks/07_phan_tich_cold_start.ipynb) ô 10, [08](../notebooks/08_anh_xa_node.ipynb) ô 19 | ID mới có cờ cold-start. User mới dùng Popularity dự phòng. Sản phẩm đích ngoài danh mục Train vẫn được tính trong mẫu số đánh giá người–ngày. |
| Vì sao EDA và LightGCN có số cặp khác nhau? | [02](../notebooks/02_eda_taobao.ipynb) ô 7 và [09](../notebooks/09_dung_do_thi.ipynb) ô 15 | EDA xem toàn bộ dữ liệu sạch, có 75.928.600 cặp. LightGCN xây đồ thị từ Train, có 48.003.309 cặp. |
| Lấy mẫu có dùng thông tin tương lai không? | [10](../notebooks/10_kiem_tra_sampling_ro_ri.ipynb) ô 8 và 18 | Lịch sử Train dùng điều kiện thời gian nhỏ hơn thời điểm truy vấn. Bộ kiểm thử chủ động đưa vào các trường hợp cùng timestamp, tương lai và lẫn tập. |
| Test có cập nhật mô hình không? | [12](../notebooks/12_snapshot_nguoi_ngay.ipynb) ô 5 | Giữ cố định trọng số đã chọn bằng Validation. Sau khi chấm từng ngày, sự kiện ngày đó được đưa vào lịch sử cho truy vấn ngày sau. |
| Vì sao hơn 100 triệu dòng mà vẫn thiếu 365 ngày? | [02](../notebooks/02_eda_taobao.ipynb) ô 2 và [12](../notebooks/12_snapshot_nguoi_ngay.ipynb) ô 7 | Số dòng đo quy mô tương tác, số ngày đo độ phủ theo thời gian. Hai nguồn có thời kỳ quan sát và danh mục riêng. Chia thêm tệp Parquet chỉ đổi cách lưu, độ phủ vẫn là 9 và 137 ngày. |
| Tối ưu Spark được gì? | [18](../notebooks/18_benchmark_demo_va_bao_ve.ipynb) ô 5 | Trên cùng mẫu gần 5 triệu dòng, số Parquet giảm 77 xuống 10 và RSS đỉnh trung vị giảm từ 884,01 xuống 841,89 MiB. Thời gian trung vị hai cấu hình đều khoảng 33,52 giây. Sáu lượt đối soát đều có 0 sai khác. |
| Máy hiện tại chạy lại được hết chưa? | [15](../notebooks/15_validation_test_baseline.ipynb) ô 2 và [17](../notebooks/17_validation_test_va_ablation.ipynb) ô 3 | Pipeline dữ liệu và đồ thị đã tái lập. Các baseline cần CUDA trình bày bằng kết quả đã lưu. M4 và Popularity có thực nghiệm toàn nguồn riêng cho cả hai bộ dữ liệu. |

Notebook 19–22 dành cho phần giải trình mở rộng về lý do dùng đồ thị động, thống kê bậc, lý thuyết message passing và đối chứng PyG. [Vị trí các phụ lục](../notebooks/README.md)

[Lưu đồ EDA](../notebooks/minh_chung/luong_eda_va_do_thi.png) · [Hình User–Item 100.000 node](../notebooks/minh_chung/do_thi/Do_thi_User_Item_100000_node.png) · [Báo cáo thực nghiệm toàn nguồn](../outputs/full_rerun_20261226_232758/report/BAO_CAO_TOAN_BO.md)
