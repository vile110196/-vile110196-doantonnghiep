# TAMB-DGNN

Đồ án gợi ý sản phẩm có khả năng được mua vào đầu ngày từ lịch sử tương tác. Mã xử lý Taobao và RetailRocket, huấn luyện M0–M8 cùng năm baseline, đánh giá Top-K và chạy dashboard FastAPI/React. Mã kế thừa từ [nhánh cdtn-tamb-dgnn](https://github.com/vile110196/phatichmohinhmangxahoi/tree/cdtn-tamb-dgnn), commit `e153cc2`.

| Đường dẫn | Nội dung |
|---|---|
| `cdtn/` | ETL, mô hình, huấn luyện, đánh giá, CLI và FastAPI. |
| `tools/` | Thống kê thời gian, tạo snapshot và kiểm tra dữ liệu. |
| `dashboard/` | Giao diện gợi ý, bảng kết quả và kiểm thử Playwright theo Page Object Model. |
| `tests/` | Kiểm thử dữ liệu, chia tập, xếp hạng và mô hình. |

## 1. Cài đặt trên Windows

Cần Git, **Python 3.11** và **Node.js 20 trở lên**. Chạy các lệnh sau trong PowerShell. PySpark dùng Java 17 từ `jdk4py` khi chưa đặt `JAVA_HOME`. Các lệnh huấn luyện bên dưới dùng CPU.

```powershell
git clone https://github.com/vile110196/-vile110196-doantonnghiep.git
Set-Location -LiteralPath './-vile110196-doantonnghiep'
python -m venv .venv
$py = './.venv/Scripts/python.exe'
& $py -m pip install -r requirements-cdtn.txt
npm.cmd ci --prefix dashboard
```

Các đoạn lệnh tiếp theo chạy từ thư mục repo và dùng lại `$py`. Khi mở PowerShell mới, đặt lại biến này.

## 2. Chuẩn bị CSV gốc

Tạo thư mục `data` và đặt hai CSV theo tên dưới đây. Dữ liệu, checkpoint, Parquet và báo cáo được lưu trong `data/`, `outputs/` và `evidence/` trên máy chạy.

| Nguồn | Đầu vào | Lịch chia thực nghiệm |
|---|---|---|
| [Taobao UserBehavior](https://tianchi.aliyun.com/dataset/649) | `data/taobao.csv`, tệp `UserBehavior.csv` có 5 cột và không có hàng tiêu đề | Train 25–30/11/2017, Validation 01/12/2017, Test 02–03/12/2017, múi giờ UTC+8. |
| [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | `data/retailrocket-events.csv`, tệp `events.csv` có hàng tiêu đề | Train 04/05–06/08/2015, Validation 07–20/08/2015, Test 21/08–17/09/2015, múi giờ UTC. |

## 3. Chạy thử từ Taobao đến demo

Tạo mẫu 5.000 người dùng từ Train, chạy M4 seed 13 và đánh giá Test. Dùng thư mục đích mới cho lần chạy này.

```powershell
& $py -m cdtn.prepare data/taobao.csv data/taobao_5k --users 5000 --strict
& $py -m cdtn.run data/taobao_5k outputs/quick/phase2 --models M4 --update snapshot --dim 32 --batch 65536 --epochs 5 --patience 2 --seeds 13 --test
& $py -m cdtn.demo outputs/quick/phase2/M4_13 --data data/taobao_5k --user 138 --day 6 -k 10
& $py -m cdtn.api --data data/taobao_5k --outputs outputs/quick --port 8766
```

Mở [dashboard cục bộ](http://127.0.0.1:8766). Chọn `phase2/M4_13`, người dùng `138`, ngày `01/12/2017` và **Top-10**. Sản phẩm đứng đầu dự kiến là `1599445`. Dashboard sử dụng React cục bộ đã cài ở bước 1. Dừng máy chủ bằng `Ctrl+C`.

## 4. Tái lập thực nghiệm

### Taobao

PySpark lọc toàn bộ nguồn. Bước kiểm chứng độc lập dùng DuckDB để đối chiếu số lần xuất hiện của từng bản ghi giữa CSV đã lọc và Parquet. Hai vòng huấn luyện trên mẫu 5.000 người gồm 27 lượt mô hình cơ sở và baseline, rồi 18 lượt vòng 2.

```powershell
& $py -m cdtn.prepare data/taobao.csv data/taobao_spark --engine spark --users 0 --strict
& $py -m cdtn.verify_full data/taobao.csv data/taobao_spark evidence/repro_e2e/taobao_spark_audit.json

# Chạy prepare nếu chưa có data/taobao_5k từ phần chạy thử.
& $py -m cdtn.prepare data/taobao.csv data/taobao_5k --users 5000 --strict
& $py -m tools.cdtn_snapshots --source data/taobao_5k/train --output data/taobao_snapshots
& $py -m tools.cdtn_temporal_eda --source data/taobao_5k/train --output evidence/repro_e2e/eda

& $py -m cdtn.run data/taobao_5k outputs/full5k --dim 32 --batch 65536 --epochs 5 --patience 2 --seeds 13 42 73 --test
& $py -m cdtn.audit5k data/taobao_5k outputs/full5k evidence/repro_e2e/taobao_full5k
& $py -m cdtn.run data/taobao_5k outputs/phase2 --models M4 M0 M5 M6 M7 M8 --dim 32 --batch 65536 --update snapshot --epochs 5 --patience 2 --seeds 13 42 73 --test
& $py -m cdtn.audit5k data/taobao_5k outputs/phase2 evidence/repro_e2e/taobao_phase2
```

### RetailRocket

Lịch 95/14/28 ngày dùng 137 ngày UTC trọn vẹn. Ma trận chạy 14 mô hình với seed `13`, `42`, `73`. Bước `audit` kiểm tra điểm theo truy vấn và ghi các bảng `scoreboard.csv`, `by_seed.csv`, `by_week.csv` và `paired_test.csv`.

```powershell
& $py -m cdtn.retailrocket_long data/retailrocket-events.csv data/retailrocket
& $py -m cdtn.retail_matrix train data/retailrocket/full outputs/retail_models
& $py -m cdtn.retail_matrix audit data/retailrocket/full outputs/retail_models --evidence evidence/repro_e2e/retailrocket
```

### Đối chứng thành phần

Các phép đối chứng dùng Validation, một epoch và ba seed cho mỗi biến thể. Chép CSV tổng hợp sang thư mục dashboard đọc.

```powershell
New-Item -ItemType Directory -Force -Path evidence/ablation5k | Out-Null
foreach ($group in 'H1_H2', 'H3_H4', 'base', 'decay', 'windows') {
    & $py -m cdtn.suite $group data/taobao_5k "outputs/ablation5k/$group" --epochs 1
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed: $group" }
    Copy-Item -LiteralPath "outputs/ablation5k/$group/paired.csv" -Destination "evidence/ablation5k/$group.csv"
}
```

Để mở dashboard với các kết quả toàn bộ, chạy `& $py -m cdtn.api --data data/taobao_5k --outputs outputs --port 8766`. Để tiếp tục một lượt Taobao bị gián đoạn, thêm `--resume` vào đúng lệnh `cdtn.run` đã dùng. Với RetailRocket, chạy lại cùng lệnh `retail_matrix train`.

## 5. Kiểm thử

```powershell
& $py -m pytest tests -q
Push-Location dashboard
npx.cmd playwright install chromium
npm.cmd run test:e2e
Pop-Location
```

Các ca mặc định tự bật API và kiểm tra giao diện với một bản checkout chỉ có mã nguồn. Để chạy thêm ca với checkpoint thật, khởi động dashboard ở cổng `8766` rồi chạy các lệnh sau ở PowerShell khác.

```powershell
$env:CDTN_DASHBOARD_URL = 'http://127.0.0.1:8766'
$env:CDTN_LIVE_CHECKPOINT = '1'
npm.cmd run test:e2e --prefix dashboard
```
