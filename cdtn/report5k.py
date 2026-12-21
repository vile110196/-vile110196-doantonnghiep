"""Build a standalone Vietnamese report from verified CSVs. No query identifiers exported."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from .audit5k import MODELS, SEEDS


NAMES = {"popularity":"Popularity","mf":"BPR-MF","lightgcn":"LightGCN",
         "tgn":"TGN-style","mbgcn":"MBGCN rút gọn"}


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def num(value,digits=6):
    return f"{value:.{digits}f}".replace(".",",")


def table(headers,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in r)
            +'</tr>' for r in rows)+'</tbody></table></div>')


def build(out):
    diagnosis = json.loads((out/"diagnosis.json").read_text())
    daily = csv_rows(out/"daily.csv")
    profile = csv_rows(out/"validation_profile.csv")
    training = csv_rows(out/"training.csv")
    probe = csv_rows(out/"probe_M0.csv")
    paired = csv_rows(out/"paired_vs_M0.csv")
    if len(training)!=27 or len(daily)!=81:
        raise ValueError("Need all 27 runs")
    html = """<!doctype html><html lang="vi"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Taobao · Gợi ý mua hàng trên mẫu 5.000 người</title>
    <style>
    *{box-sizing:border-box}body{margin:auto;max-width:1120px;padding:3vw;color:#19344a;
    font:16px/1.55 Segoe UI,Arial,sans-serif;background:#fafcfd}h1,h2{line-height:1.2}
    h1{font-size:clamp(28px,4vw,46px);margin:.4em 0}h2{margin-top:1.6em}
    header{border-top:6px solid #08786c;padding-top:16px}small,summary{color:#08665e;font-weight:650}
    summary{cursor:pointer;padding:12px 0}details{border-bottom:1px solid #b8cad3}
    .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white}
    th,td{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #d2e0e4;
    font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}th{background:#17374c;color:white}
    tr:hover{background:#edf7f6}b{font-weight:650}i{display:inline-block;height:10px;background:#178879;margin-right:8px}
    article{border-left:4px solid #178879;padding:12px 18px;background:#eaf6f5;margin:14px 0}
    li{margin-bottom:10px}p{max-width:96ch}@media print{details>*{display:block!important}table{font-size:11px}tr{break-inside:avoid}}
    </style><header><small>ĐỒ ÁN TỐT NGHIỆP &nbsp; / &nbsp; TAOBAO 2017 &nbsp; / &nbsp; MẪU 5.000 NGƯỜI</small>
    <h1>Mô hình có đưa sản phẩm sắp mua vào Top-20?</h1></header>
    <p>9 mô hình · 3 seed 13, 42, 73 · 311.095 sự kiện Train · 169.226 sản phẩm.
    Dự đoán đầu ngày theo UTC+8, chỉ cập nhật lịch sử sau ngày đã chấm. Mỗi truy vấn là một người có mua trong ngày.
    Cho phép mua lại. Đích ngoài danh mục vẫn tính vào mẫu số.</p>"""
    for split,title in [("test","Test · 02–03/12"),("validation","Validation · 01/12"),
                        ("day7","Test · 02/12"),("day8","Test · 03/12")]:
        subset = [r for r in daily if r["split"]==split or split=="test" and r["split"].startswith("day")]
        first = [r for r in subset if r["model"]=="M0" and int(r["seed"])==13]
        q,known,targets = [sum(int(r[k]) for r in first) for k in ("queries","known","targets")]
        result = []
        for m in MODELS:
            byseed = [[r for r in subset if r["model"]==m and int(r["seed"])==s] for s in SEEDS]
            nd,rec,hr = [[sum(float(r[k])*int(r["queries"]) for r in rows)/q for rows in byseed]
                         for k in ("NDCG@20","Recall@20","HR@20")]
            hits = [int(sum(float(r["hits"]) for r in rows)) for rows in byseed]
            result.append((mean(nd),NAMES.get(m,m),stdev(nd),mean(rec),mean(hr),hits,nd))
        result.sort(key=lambda x:-x[0])
        peak = max(result[0][0],1e-12)
        if split=="test":
            html += f"""<article><b>{result[0][1]}</b> đạt NDCG@20 trung bình cao nhất trong 9 mô hình trên Test,
            {num(peak)} ± {num(result[0][2])}. Kiểm tra số truy vấn trúng trước khi diễn giải chênh lệch.</article>
            <h2>So sánh trên cùng tập ứng viên</h2>"""
        html += ('<details open>' if split=="test" else '<details>')+f"""<summary>{title} · {q} truy vấn ·
            {known}/{targets} đích có trong Train ({num(100*known/targets,2)}%)</summary>"""
        html += table(["Mô hình","NDCG@20 ± SD","Recall@20","HR@20","Trúng theo seed"],
                      [[m,f'<i style="width:{80*v/peak:.1f}px"></i>{num(v)} ± {num(sd)}',num(rec),num(hr),
                        " / ".join(map(str,hits))] for v,m,sd,rec,hr,hits,_ in result])
        html += "</details>"
    html += """<p>Điểm Test gộp theo số truy vấn từng ngày rồi lấy trung bình ba seed. SD là độ lệch chuẩn mẫu giữa seed.
    Cột trúng đếm truy vấn có ít nhất một sản phẩm mua xuất hiện trong Top-20 theo thứ tự 13, 42, 73.
    Độ dài thanh chỉ so sánh trong từng bảng. Popularity đếm sự kiện, không học trọng số.</p>
    <h2>Vì sao NDCG@20 thấp?</h2>
    <p><b>1. Giới hạn của danh mục.</b> Trong 1.039 đích Validation, 465 ngoài Train, 311 có trong Train nhưng
    người đó chưa từng tương tác và 263 từng tương tác. 264/712 truy vấn không có đích hợp lệ.
    Nếu xếp mọi đích có thể gợi ý lên đầu, NDCG@20 tối đa là 0,575233. Khoảng cách còn lại cần giải thích bằng cách xếp hạng.</p>
    <p><b>2. Tín hiệu từng tương tác chưa được khai thác tốt.</b> Trong 263 đích đã gặp, 149 từng thêm giỏ,
    141 tương tác vào ngày Train cuối, chỉ 22 từng mua. Các nhóm có thể giao nhau.
    Ba quy tắc dưới đây chỉ dùng lịch sử Train, bổ sung sản phẩm phổ biến khi thiếu 20 ứng viên.
    Đây là phép chẩn đoán trên Validation, chưa chấm Test.</p>"""
    html += table(["Quy tắc Validation","NDCG@20","Recall@20","HR@20"],
                  [[label]+[num(diagnosis["controls"][mode][k]) for k in ("NDCG@20","Recall@20","HR@20")]
                   for mode,label in [("recent","Gần nhất"),("frequent","Tương tác nhiều lần"),
                                      ("intent","Giỏ hàng, yêu thích, rồi độ mới")]])
    html += """<p><b>3. Danh sách thiếu cá nhân hóa.</b> Mỗi seed cho 14.240 vị trí gợi ý trên Validation.
    Bảng ghi trung bình số vị trí trùng lịch sử, số vị trí từng thêm giỏ và số người nhận sản phẩm xuất hiện nhiều nhất.</p>"""
    html += table(["Mô hình","Trùng lịch sử","Đã thêm giỏ","Người nhận cùng SP","Số SP khác nhau"],
                  [[NAMES.get(m,m)]+[num(mean(float(r[k]) for r in profile if r["model"]==m),1)
                   for k in ("seen_slots","cart_slots","most_common_count","unique_items")] for m in MODELS])
    html += """<p>Thử đổi cách chấm điểm trên cùng checkpoint M0. Trừ trung bình dùng toàn bộ vector Train làm mốc.
    Số sản phẩm đa dạng hơn không bảo đảm tăng độ chính xác.</p>"""
    html += table(["Cách chấm M0","NDCG@20","Số SP khác nhau","Người nhận cùng SP"],
                  [[label]+[num(mean(float(r[k]) for r in probe if r["method"]==mode),digits)
                    for k,digits in [("NDCG@20",6),("unique_items",1),("max_users",1)]]
                   for mode,label in [("dot","Tích vô hướng"),("cosine","Cosine"),("center","Trừ trung bình")]])
    html += """<p><b>4. Học ít bước và tín hiệu mua thưa.</b> Buy chỉ có 6.405 sự kiện so với 279.179 lượt xem.
    Sau nhân trọng số, buy chiếm khoảng 14,13% tổng trọng số danh nghĩa, pv chiếm 61,60%. Đây không phải tỷ lệ gradient.
    Mỗi epoch chỉ gọi Adam một lần. Có 112.548 sản phẩm chỉ xuất hiện một lần trong Train.</p>
    <p><b>5. Giới hạn cơ chế suy giảm.</b> Khi cập nhật sản phẩm, 226.614/245.490 nhóm theo ngày và hành vi có một người duy nhất.
    Khi cập nhật người dùng, 11.232/36.093 nhóm có một sản phẩm duy nhất. Nếu mọi cạnh đưa cùng vector giá trị,
    thay trọng số softmax không đổi tổng. Đó là một cơ chế có thể làm M1 gần M0, cần đối chứng để xác nhận.</p>
    <h2>Thứ tự thí nghiệm tiếp theo</h2><ol>
    <li>Giữ quy tắc giỏ hàng làm mốc. Thêm nhánh tính điểm cho từng cặp người–sản phẩm với độ mới, số lần xem, giỏ và yêu thích.
    So sánh nhánh riêng, GNN riêng và tổng hai điểm. Đo riêng nhóm có đích đã gặp và nhóm chỉ có đích chưa gặp trong danh mục.</li>
    <li>Đối chứng loss trung bình theo từng hành vi, thêm âm khó từ cùng danh mục và giỏ chưa mua.
    Chỉ dùng tiền tố, loại đích dương cùng cửa sổ. Thử cập nhật theo snapshot với phát lại trạng thái và giám sát số bước Adam thực tế.</li>
    <li>So sánh suy giảm trên thông điệp với trên attention và cả hai. Theo dõi riêng nhóm một láng giềng.
    Kiểm tra cosine và nhánh nối tắt embedding ID trước khi tăng độ sâu.</li>
    <li>Giữ nguyên 5.000 người đánh giá, mở rộng danh mục và lịch sử cộng tác từ Train. Báo cáo thành giao thức riêng.
    Khóa cấu hình bằng Validation và dùng tập kiểm tra độc lập cho kết luận mới.</li></ol>
    <details><summary>Độ bất định của chênh lệch Test so với M0</summary>
    <p>Bootstrap 2.000 lần theo người, giữ cả hai ngày cùng nhau, trung bình ba seed cố định.
    Khoảng phân vị 95% mang tính thăm dò, chưa hiệu chỉnh nhiều so sánh và không đo bất định do chọn seed.</p>"""
    html += table(["Mô hình","Δ NDCG@20","Cận dưới","Cận trên"],
                  [[NAMES.get(r["model"],r["model"])]+[num(float(r[k])) for k in ("delta","lower","upper")]
                   for r in paired])
    html += """</details><details><summary>Huấn luyện và chọn checkpoint</summary>
    <p>Embedding 32, cửa sổ 24 giờ, một lớp, một đầu, Adam 0,003, một mẫu âm, tối đa 5 epoch, patience 2.
    Chọn epoch sớm nhất có NDCG@20 Validation cao nhất. Thời gian là thời gian huấn luyện thực đo trên CPU,
    có thể bị ảnh hưởng bởi tải máy. MBGCN và TGN-style là các bản rút gọn trong dự án.</p>"""
    html += table(["Mô hình","Seed","Epoch đã chạy","Epoch chọn","Giây train"],
                  [[NAMES.get(r["model"],r["model"]),r["seed"],r["epochs"],r["best_epoch"],
                    num(float(r["train_seconds"]),2)] for r in training])
    (out/"index.html").write_text(html+"</details></html>",encoding="utf8")


if __name__=="__main__":
    build(Path("evidence/full5k"))
