# Setup và chạy đồ án Taobao

Giải nén ZIP vào một đường dẫn ngắn trên Windows x64. Mở PowerShell tại thư mục gốc có `README.md`, `requirements-baselines.txt` và `start-local.ps1`. Đầu vào nằm trong `data/`. Kết quả chạy mới nằm trong `outputs/`.

Gói nguồn chứa notebook 00–22 cùng mã xử lý dữ liệu, dựng đồ thị, huấn luyện, đánh giá, đối chứng và demo. Các hình và bảng đã lưu nằm cùng notebook. [Thứ tự chạy và đầu ra](../notebooks/README.md)

## 1. Cài Python và phụ thuộc

Cài **Python 3.11 x64** và kiểm tra bằng `python --version`. Huấn luyện và kiểm chứng cần **GPU NVIDIA** với driver và kiến trúc GPU chạy được PyTorch CUDA 12.6. Cài **Microsoft Visual C++ Redistributable x64**. Nên chừa khoảng **50 GiB** cho hai môi trường, dữ liệu, chỉ mục, checkpoint, tệp tạm và kết quả. Bước cài đặt cần truy cập các kho gói. [Python cho Windows](https://www.python.org/downloads/windows/), [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/), [PyTorch 2.10.0](https://pytorch.org/get-started/previous-versions/#v2100)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-windows.ps1
```

[Script cài đặt](setup-windows.ps1) dùng `python` trên PATH. Nếu máy có nhiều bản Python, truyền đường dẫn tuyệt đối của Python 3.11 x64.

Nếu pip báo lỗi `Windows Long Path` khi cài PyTorch, giải nén lại ZIP ở đường dẫn ngắn như `C:\Users\<tên bạn>\Taobao` và chạy cài đặt tại đó để tạo môi trường mới. Windows cũng có tùy chọn hỗ trợ đường dẫn dài nếu quản trị viên máy bật. [Giới hạn đường dẫn Windows](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-windows.ps1 -PythonExecutable 'C:\Python311\python.exe'
```

Tiếp tục khi script in `CUDA and NVRTC: OK` và liệt kê cả `taobao-local` và `taobao-gpu`. Khai báo hai biến dưới đây để dùng các lệnh tiếp theo và khai báo lại khi mở PowerShell mới.

```powershell
$localPython = (Resolve-Path '.venv/Scripts/python.exe').Path
$gpuPython = (Resolve-Path '.venv-gpu/Scripts/python.exe').Path
```

## 2. Chuẩn bị dữ liệu Taobao

Đặt bản sao dữ liệu phiên bản 1 có sẵn vào cấu trúc dưới đây, hoặc tải bằng KaggleHub.

| Nguồn Kaggle phiên bản 1 | Đường dẫn tương đối | Dữ liệu cần có |
|---|---|---|
| `huy2008/taobao-00` | `data/kaggle-cache/datasets/huy2008/taobao-00/versions/1/UserBehavior.csv` | 100.150.807 dòng |
| `huy2008/taobao-clean` | `data/kaggle-cache/datasets/huy2008/taobao-clean/versions/1/taobao_clean/` | 201 Parquet và `cleaning_report.json` |
| `huy2008/dataset-trainvalidationtest` | `data/kaggle-cache/datasets/huy2008/dataset-trainvalidationtest/versions/1/taobao_temporal_split/` | `train/` 61.795.767 dòng, `validation/` 10.859.436 dòng, `test/` 27.440.028 dòng |

```powershell
& $localPython .\tools\prepare_source_data.py
```

[Script kiểm tra dữ liệu](../tools/prepare_source_data.py) đọc CSV cục bộ và đối chiếu số dòng từ metadata các Parquet. Để tạo bố cục tương thích từ dữ liệu Taobao gốc của đồ án, làm theo [hướng dẫn liên kết](NGUON_TAOBAO_VA_BASELINE.md). Tiếp tục khi script in `Taobao input files: OK`.

Nếu Kaggle yêu cầu xác thực, chạy `& $localPython -c "import kagglehub; kagglehub.login()"`, đăng nhập rồi chạy lại bước chuẩn bị. Nếu không tải được từ tài khoản hiện tại, chép bản dữ liệu phiên bản 1 mà bạn đã có theo bảng đường dẫn trên và dùng `--check-only`. Có thể đặt `$env:TAOBAO_RAW_CSV` thành đường dẫn tuyệt đối của `UserBehavior.csv` trong PowerShell dùng để kiểm tra dữ liệu và mở JupyterLab. [Hướng dẫn KaggleHub](https://github.com/Kaggle/kagglehub#authentication)

## 3. Chạy notebook theo thứ tự

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-local.ps1
```

Script khởi động JupyterLab từ thư mục dự án và đặt đường dẫn mặc định cho GPU và cache. Mở URL có token do JupyterLab in ra. Chọn **Python (Taobao local)** cho phần dữ liệu và **Python (Taobao GPU)** cho 14–15. Số cell dưới đây đếm các ô mã gốc sau ô cấu hình thư mục, bỏ qua các ô Markdown. Sau khi 14 hoàn tất, tắt kernel của 14 để giải phóng VRAM trước 15 nếu cần.

| Thứ tự | Việc cần làm | Đầu ra cần kiểm tra |
|---|---|---|
| [02 – EDA](../notebooks/02_eda_taobao.ipynb), cell 1–7 | Tính thống kê hành vi, tương tác theo ngày và phân bố bậc. Cuộn theo nhãn `CELL 1` đến `CELL 7` trong mã. Tạo biên bản ở mục 4. | `outputs/taobao_eda_outputs/`, 6 PNG, 6 PDF và 9 CSV |
| [03](../notebooks/03_kiem_tra_chia_tap.ipynb) → [04](../notebooks/04_kiem_tra_dong_thoi_gian.ipynb) → [05](../notebooks/05_kiem_tra_giao_tap.ipynb) | Kiểm tra split, mốc thời gian UTC+8, schema, số dòng, giá trị và giao nhau. | Báo cáo trong `outputs/01_split_validation/`, `outputs/04_row_time_value_validation/` và `outputs/05_split_disjointness/` có `PASS`. |
| [06 – Nghiệm thu dữ liệu](../notebooks/06_nghiem_thu_du_lieu.ipynb) | So sánh Clean dựng lại từ CSV với Clean tham chiếu. Cell 5 đọc hồ sơ EDA cùng kết quả của 03 và 05. | `outputs/stage01_data_completion/stage_completion_report.json` có `STAGE_COMPLETE`, 6/6. |
| [07](../notebooks/07_phan_tich_cold_start.ipynb) → [08](../notebooks/08_anh_xa_node.ipynb) → [09](../notebooks/09_dung_do_thi.ipynb) → [10](../notebooks/10_kiem_tra_sampling_ro_ri.ipynb) | Xử lý cold-start, ánh xạ ID, dựng đồ thị, xuất sự kiện và kiểm tra rò rỉ. Notebook 09 vẽ đồ thị 100.000 nút và hình cận cảnh 500 nút từ cặp Train. | `outputs/02_user_item_cold_start/`, `03_id_mapping/`, `04_graph_temporal/`, `05_sampling_leakage/` dưới `outputs/`. |
| [11 – Nghiệm thu đồ thị](../notebooks/11_nghiem_thu_do_thi.ipynb) | Đối chiếu kết quả của 07–10. | `outputs/stage02_graph_acceptance/stage_completion_report.json` có `STAGE_COMPLETE`, 6/6. |
| [14 – Huấn luyện](../notebooks/14_huan_luyen_baseline.ipynb), cell 1–10 | Chạy cell 1–3 và làm bước ở mục 5 trước cell 4. Fit Popularity, BPR-MF, LightGCN và TGN. Cell 9 chấm toàn bộ Validation. | `outputs/stage03_models_training/stage_completion_report.json` có `STAGE_COMPLETE`, 7/7. |
| [15 – Thực nghiệm](../notebooks/15_validation_test_baseline.ipynb), cell 1–9 | Cell 3–4 chọn bằng Validation, cell 5 huấn luyện các seed và khóa checkpoint, cell 6 chấm Test, cell 7–8 tổng hợp, cell 9 nghiệm thu. | `outputs/stage04_experiments/metrics_summary.csv`, `metrics.csv`, `figures/` và `stage_completion_report.json` có `STAGE_COMPLETE`, 7/7. |

Notebook 15 dùng các seed `20261118`, `20261119` và `20261120`. Mỗi seed đánh giá 27.440.028 tương tác Test với Recall@20 và NDCG@20 trên toàn danh mục Train. Chạy từng tác vụ GPU, giữ checkpoint và shard để tiếp tục khi gián đoạn. Log nằm trong `.local/`.

## 4. Tạo biên bản EDA trước khi chạy notebook 06

Sau notebook 02, mở 6 PNG và 6 PDF để kiểm tra hình, nhãn và khả năng đọc. Khi hình đạt yêu cầu, chạy đoạn dưới để đối chiếu số dòng, tính SHA-256 và tạo `outputs/eda-validation.json` cùng `outputs/EDA_verified_bundle.zip`.

```powershell
@'
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

out = Path("outputs")
eda = out / "taobao_eda_outputs"
files = sorted(p for p in eda.iterdir() if p.is_file() and p.suffix in {".png", ".pdf", ".csv"})
assert Counter(p.suffix for p in files) == {".png": 6, ".pdf": 6, ".csv": 9}

def read_csv(name):
    with (eda / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

total = sum(int(r["interactions"]) for r in read_csv("01_behavior_distribution.csv"))
daily = {r["date"]: int(r["interactions"]) for r in read_csv("02_daily_interactions.csv")}
users, = read_csv("03_user_degree_statistics.csv")
items, = read_csv("04_item_degree_statistics.csv")
edges = int(float(users["unique_user_item_edges"]))
assert total == sum(daily.values()) == 100095231
assert edges == int(float(items["unique_user_item_edges"]))
split = {
    "train_2017-11-25_to_2017-11-30": sum(n for d, n in daily.items() if d < "2017-12-01"),
    "validation_2017-12-01": daily["2017-12-01"],
    "test_2017-12-02_to_2017-12-03": daily["2017-12-02"] + daily["2017-12-03"],
}
assert tuple(split.values()) == (61795767, 10859436, 27440028)
records = []
bundle = out / "EDA_verified_bundle.zip"
with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
    for p in files:
        data = p.read_bytes()
        records.append({"name": p.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        archive.writestr(f"taobao_eda_outputs/{p.name}", data)
with ZipFile(bundle) as archive:
    assert archive.testzip() is None

report = {
    "status": "passed",
    "total_interactions": total,
    "total_users": int(users["total_users"]),
    "total_items": int(items["total_items"]),
    "unique_user_item_edges": edges,
    "counts_inferred_from_daily_eda_not_split_files": split,
    "png_visual_review": "passed",
    "pdf_render_visual_review": "passed",
    "files": records,
}
(out / "eda-validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
'@ | & $localPython -
```

### Tạo kết quả bootstrap cho Bảng 2.4

Sau khi notebook 02 xuất hai histogram bậc User và Item, chạy [script kiểm định phân phối bậc](../tools/check_degree_power_law.py) từ thư mục dự án.

```powershell
& $localPython .\tools\check_degree_power_law.py --seed 20261121 --bootstrap 199 --min-tail 500 --grid-size 96
```

Script chọn ngưỡng theo KS nhỏ nhất trên lưới tối đa 96 vị trí cách đều theo thang logarit của chỉ số các bậc quan sát có ít nhất 500 nút ở đuôi. Lưới gồm hai đầu mút, làm tròn chỉ số và bỏ trùng. Đọc kết quả tại `outputs/report_validation/degree_power_law.json`. Bảng 2.4 lấy ngưỡng, số nút và số mũ trong `refit_tail`, lấy giá trị p từ `bootstrap.p_value`.

## 5. Tạo biên bản kiểm chứng TGN trước cell 4 notebook 14

Cell 4 cần biên bản so sánh CUDA fused với PyTorch từ checkpoint đã huấn luyện đủ Train. Sau cell 1–3, mở PowerShell khác tại cùng thư mục, đợi các tác vụ GPU khác kết thúc và chạy các lệnh sau. Nếu đã có checkpoint hoàn tất trên cùng dữ liệu và cấu hình seed, dim, epoch bên dưới, chỉ chạy lệnh kiểm chứng.

```powershell
$gpuPython = (Resolve-Path '.venv-gpu/Scripts/python.exe').Path
& $gpuPython -u .\run_experiment.py train --model tgn --epochs 1 --dim 16 --seed 20261118 --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Huấn luyện TGN chưa hoàn tất.' }
& $gpuPython -u .\tools\verify_stage3_tgn_oracle.py
if ($LASTEXITCODE -ne 0) { throw 'Kiểm chứng fused TGN chưa đạt.' }
```

[Script kiểm chứng](../tools/verify_stage3_tgn_oracle.py) tạo `outputs/stage03_models_training/fused_inference_real_oracle_report.json` sau khi kiểm tra điểm và cách đếm hạng. Quay lại notebook 14 chạy cell 4–10. Cell 8 dùng lại checkpoint này.

## 6. Chạy demo suy luận và nghiệm thu đối chứng

1. Sau notebook 15, chạy [19 – Giới thiệu](../notebooks/19_phu_luc_gioi_thieu.ipynb), [20 – Dữ liệu](../notebooks/20_phu_luc_du_lieu.ipynb) và [21 – Lý thuyết](../notebooks/21_phu_luc_ly_thuyet.ipynb). Kiểm tra `acceptance.json` có `COMPLETE` ở `01/`, `02/` và `03/` dưới `outputs/assignment_revision/`.
2. Xuất và mở demo từ checkpoint Stage 4 bằng [script xuất tài sản](../tools/export_portable_demo.py) và [server](../demo/portable_server.py).

   ```powershell
   & $gpuPython .\tools\export_portable_demo.py
   & $gpuPython -m demo.portable_server --assets outputs/portable_demo/assets --device cuda
   ```

   Mở [demo Taobao](http://127.0.0.1:8766). Khi server đang chạy, trong PowerShell thứ hai, đặt lại `$gpuPython` và chạy `& $gpuPython .\tools\check_portable_demo.py`. [Script kiểm tra demo](../tools/check_portable_demo.py) ghi `outputs/assignment_revision/portable_acceptance.json` với `PASS`. Dừng server bằng `Ctrl+C` trước khi chạy đối chứng GPU.
3. Tạo chẩn đoán độ sâu, chạy unit test và bắt đầu đối chứng `time_on` / `time_off`.

   ```powershell
   New-Item -ItemType Directory -Force -Path '.local','outputs/assignment_revision/04' | Out-Null
   & $gpuPython -X utf8 -m assignment.depth_diagnostic
   if ($LASTEXITCODE -ne 0) { throw 'Chẩn đoán độ sâu chưa hoàn tất.' }
   & $gpuPython -X utf8 -c "import sys, unittest; suite = unittest.defaultTestLoader.discover('tests'); result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite); sys.exit(not result.wasSuccessful())" |
       Set-Content -Encoding UTF8 -LiteralPath 'outputs/assignment_revision/04/unit_tests.log'
   if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra unit_tests.log trước khi tiếp tục.' }
   powershell -NoProfile -ExecutionPolicy Bypass -File .\assignment\start-runs.ps1
   ```

   `unit_tests.log` phải ghi `Ran 29 tests` và dòng cuối `OK`. Cắm nguồn cho laptop khi chạy đối chứng. Nếu trạng thái là `WAITING_FOR_POWER`, cắm nguồn rồi gọi lại `start-runs.ps1` để tiếp tục từ checkpoint.

4. Theo dõi `outputs/assignment_revision/04/pipeline_status.json` và log `time_on-*.log`, `time_off-*.log` trong cùng thư mục. Cả hai nhánh dùng seed `20261121`, Train đầy đủ và đánh giá trên Validation. Khi `ablation_result.json` có `COMPLETE`, chạy [16 – Triển khai](../notebooks/22_phu_luc_doi_chung_pyg.ipynb). Cell 7–8 kiểm tra biên bản demo cùng kết quả hai nhánh. Kết quả nghiệm thu là `outputs/assignment_revision/04/acceptance.json`.

## 7. Đối chiếu kết quả với báo cáo

| Nội dung trong báo cáo | Nguồn tạo kết quả |
|---|---|
| Bảng 2.4 | Notebook 02 và lệnh bootstrap ở mục 4 |
| Bảng 3.1 | Notebook 21 xuất `outputs/assignment_revision/03/vector_update_trace.json` từ checkpoint TGN |
| Hình 4.2 và 4.3 | Notebook 09, cell 10 và 11 |
| Hình 4.5–4.8 và 5.1 | Notebook 15, cell 8. Các hình tương ứng nằm trong `outputs/stage04_experiments/figures/`. |
| Bảng 5.2 và 5.3 | Notebook 15, cell 7. Đọc `metrics_summary.csv` và `metrics.csv` trong `outputs/stage04_experiments/`. |
