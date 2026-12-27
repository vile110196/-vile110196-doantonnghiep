# Đồ án cuối kỳ, nền tảng Taobao

Thư mục này nhập từ `Source_code-20261226T165841Z-1-001.zip`, SHA-256 `09cb4302014a77da78206edb8bac25807abac6d98db2ba6678d65f93156ba3cd`. ZIP có **85 tệp nguồn, gồm 16 notebook**. CSV và checkpoint được quản lý riêng.

Các notebook 02–11 kiểm tra dữ liệu, ánh xạ ID, dựng đồ thị và kiểm tra rò rỉ. Notebook 14–15 chạy Popularity, BPR-MF, LightGCN và TGN-style theo **từng tương tác**. Notebook 19–22 lưu phần lý thuyết, đối chứng và minh chứng demo. [Hướng dẫn tái lập cuối kỳ](HUONG_DAN_TAI_LAP_BASELINE.md)

## Dữ liệu Taobao dùng chung

Hai giai đoạn dùng cùng CSV Taobao, SHA-256 `46fdd7d389c1ddc7922eb7d9014af5573a4a3045da28c6c46197636873d8f1a9`. Từ thư mục gốc của repo, dùng Python của môi trường huấn luyện và chạy:

```powershell
python -m tools.datn_lien_ket_cuoi_ky data/taobao.csv data/taobao_spark --prepare
```

Thay hai đường dẫn nếu CSV và Parquet toàn bộ nằm nơi khác. Lệnh kiểm SHA-256, kiểm số dòng và tạo định dạng Parquet tương thích trong `data/`. Dữ liệu CSV gốc dùng chung qua đường dẫn đã lưu trong `taobao_shared.json`. Parquet tương thích được dựng tại chỗ từ CSV và split hiện có, với `behavior_id` theo tập cuối kỳ. Các thư mục có sẵn được giữ nguyên.

Mở notebook theo thứ tự trong thư mục `notebooks/`. Các gate Stage 1–4 của cuối kỳ yêu cầu EDA, đồ thị và checkpoint đúng giao thức. Notebook huấn luyện TGN và nghiệm thu Stage 3–4 cần môi trường GPU của đồ án cuối kỳ. Kết quả đã kiểm chứng để trình bày nằm trong [minh chứng cuối kỳ](../notebooks/minh_chung/metrics_summary.csv). Các kết quả đồ án tốt nghiệp nằm ở [thư mục notebook chung](../notebooks/README.md).
