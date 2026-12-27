# Thứ tự chạy đồ án TAMB-DGNN

Mở thư mục dự án trong PyCharm, rồi mở notebook theo thứ tự bên dưới. Mọi bước dùng cùng `data/`, `outputs/` và các module Python của đồ án.

| Bước | Notebook | Việc thực hiện |
|---|---|---|
| 00 | [Bắt đầu](00_bat_dau.ipynb) | Lưu đồ EDA, node/edge và giao thức đánh giá. |
| 01 | [Đọc và làm sạch](01_doc_va_lam_sach.ipynb) | CSV gốc, PySpark, Parquet và liên kết Taobao cho EDA. |
| 02 | [EDA Taobao](02_eda_taobao.ipynb) | Sáu biểu đồ hành vi, ngày và phân bố bậc. |
| 03 | [Kiểm tra chia tập](03_kiem_tra_chia_tap.ipynb) | Số dòng và phạm vi thời gian từng tập. |
| 04 | [Kiểm tra dòng và thời gian](04_kiem_tra_dong_thoi_gian.ipynb) | Giá trị, timestamp và hành vi. |
| 05 | [Kiểm tra giao tập](05_kiem_tra_giao_tap.ipynb) | Giao nhau và độ phủ của ba tập. |
| 06 | [Nghiệm thu dữ liệu](06_nghiem_thu_du_lieu.ipynb) | Tái lập CSV và kiểm tra Clean, split và EDA. |
| 07 | [Phân tích cold-start](07_phan_tich_cold_start.ipynb) | User/Item mới trên Validation và Test. |
| 08 | [Ánh xạ node](08_anh_xa_node.ipynb) | User index, Item index và chính sách cold-start. |
| 09 | [Dựng đồ thị](09_dung_do_thi.ipynb) | Cạnh LightGCN, sự kiện TGN và hình 100.000 node. |
| 10 | [Kiểm tra sampling và rò rỉ](10_kiem_tra_sampling_ro_ri.ipynb) | Temporal neighbors và lấy mẫu âm. |
| 11 | [Nghiệm thu đồ thị](11_nghiem_thu_do_thi.ipynb) | Đối chiếu node, edge, sự kiện và lấy mẫu. |
| 12 | [Snapshot người–ngày](12_snapshot_nguoi_ngay.ipynb) | Snapshot và mốc cắt ở hai nguồn. |
| 13 | [Bốn công trình và mô hình](13_bon_cong_trinh_va_mo_hinh.ipynb) | TGN, TGAT, DIF-SR, DGSR và M0–M8. |
| 14 | [Huấn luyện baseline](14_huan_luyen_baseline.ipynb) | Popularity, BPR-MF, LightGCN và TGN-style. |
| 15 | [Validation và Test baseline](15_validation_test_baseline.ipynb) | Chọn bằng Validation và chấm Test theo tương tác. |
| 16 | [Huấn luyện gợi ý mua](16_huan_luyen_goi_y_mua.ipynb) | M4 và Popularity toàn nguồn, GNN trên mẫu. |
| 17 | [Validation, Test và ablation](17_validation_test_va_ablation.ipynb) | Kết quả theo nguồn, seed, nhóm và đối chứng. |
| 18 | [Benchmark và demo](18_benchmark_demo_va_bao_ve.ipynb) | Đo PySpark, demo checkpoint và checklist. |
| 19 | [Phụ lục giới thiệu](19_phu_luc_gioi_thieu.ipynb) | Rubric giới thiệu. |
| 20 | [Phụ lục dữ liệu](20_phu_luc_du_lieu.ipynb) | Rubric dữ liệu và đồ thị. |
| 21 | [Phụ lục lý thuyết](21_phu_luc_ly_thuyet.ipynb) | Rubric lý thuyết. |
| 22 | [Phụ lục đối chứng PyG](22_phu_luc_doi_chung_pyg.ipynb) | Đối chứng encoder và demo baseline. |

**Khi bảo vệ:** Mở 00 → 01 → 02 → 08 → 09 → 13 → 17 → 18. Các notebook dài có hình, bảng hoặc biên bản sẵn để trình bày.

[Kịch bản bảo vệ 14 phút 30 giây theo từng ô notebook](../handoff/KICH_BAN_BAO_VE_THEO_NOTEBOOK.md)

**Khi tái lập:** Bật ETL hoặc liên kết dữ liệu tại 01 khi có CSV gốc. Sau 02, xem sáu PNG và PDF trong `outputs/taobao_eda_outputs/`, rồi chạy `python -m tools.verify_eda --reviewed` trước 06. Bước 14–15 và 22 cần môi trường CUDA và các kiểm chứng trung gian. [Hướng dẫn tái lập baseline](../handoff/HUONG_DAN_TAI_LAP_BASELINE.md)
