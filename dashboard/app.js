"use strict";
const h = React.createElement;
const { useState, useEffect } = React;
const decimals = new Intl.NumberFormat("vi-VN", {minimumFractionDigits:6, maximumFractionDigits:6});
const labels = {mf:"BPR-MF", lightgcn:"LightGCN", mbgcn:"MBGCN rút gọn", tgn:"TGN-style", popularity:"Popularity"};
const dates = ["25/11","26/11","27/11","28/11","29/11","30/11","01/12","02/12","03/12"];
const behavior = {pv:"xem", fav:"yêu thích", cart:"thêm giỏ", buy:"mua"};

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error("Không tải được dữ liệu. Kiểm tra máy chủ và checkpoint.");
  return response.json();
}
function table(headers,rows) {
  return h("table",null,
    h("thead",null,h("tr",null,...headers.map(text=>h("th",{key:text,scope:"col"},text)))),
    h("tbody",null,...rows.map((cells,r)=>h("tr",{key:r},...cells.map((value,c)=>h("td",{key:c},value))))));
}
function select(label,value,change,options) {
  return h("label",null,label,h("select",{value,onChange:event=>change(event.target.value)},
    ...options.map(([id,text])=>h("option",{key:id,value:id},text))));
}
function History({data}) {
  const limit = Number(data.cutoff.slice(8,10))+4;
  const [end,setEnd] = useState(limit);
  const prefix = data.history.filter(event=>event.day<=end);
  const recent = [...new Set(prefix.slice().reverse().map(event=>event.item))].slice(0,8);
  const rows = recent.map(item=>{
    const events = prefix.filter(event=>event.item===item);
    return h("div",{key:item,className:"edge"},
      h("span",{className:"node"},"Người "+data.user),h("span",{className:"line"}),
      h("span",{className:"node"+(data.items.includes(item)?" match":"")},item+" · "+behavior[events.at(-1).behavior]+" × "+events.length));
  });
  return h("section",{className:"panel"},h("h2",null,"Đồ thị lịch sử"),
    h("label",null,"Đến hết "+dates[end],h("input",{type:"range",min:0,max:limit,value:end,onChange:e=>setEnd(Number(e.target.value))})),
    !rows.length?h("p",null,"Chưa có tương tác ở mốc này."):h("div",{className:"graph"},...rows),
    h("p",{className:"note"},prefix.length+" sự kiện · Tối đa 8 sản phẩm gần nhất · Ô cam là sản phẩm được gợi ý"));
}
function Demo({runs}) {
  const [run,setRun] = useState(runs.includes("phase2/M4_13")?"phase2/M4_13":runs[0]);
  const [user,setUser] = useState(138);
  const [day,setDay] = useState(6);
  const [k,setK] = useState(10);
  const [data,setData] = useState(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState("");
  async function submit(event) {
    event?.preventDefault();
    setBusy(true); setError(""); setData(null);
    try { setData(await get("/api/recommend?"+new URLSearchParams({run,user,day,k}))); }
    catch (failure) { setError(failure.message); }
    finally { setBusy(false); }
  }
  if (!runs.length) return h("p",null,"Cần checkpoint cục bộ để tạo gợi ý.");
  return h(React.Fragment,null,
    h("form",{onSubmit:submit},
      h("label",null,"Mã người dùng",h("input",{type:"number",min:1,required:true,value:user,onChange:e=>setUser(e.target.value)})),
      select("Mô hình và seed",run,setRun,runs.map(id=>[id,id.replace("full5k/","Gốc · ").replace("phase2/","Vòng 2 · ")])),
      select("Dự đoán đầu ngày",day,setDay,[6,7,8].map(index=>[index,dates[index]+"/2017"])),
      select("Top-K",k,setK,[5,10,20,50].map(value=>[value,value])),
      h("button",{disabled:busy},busy?"Đang tính…":"Xem gợi ý")),
    error&&h("p",{role:"alert",className:"error"},error),
    data&&h("div",{className:"grid"},
      h("section",{className:"panel"},h("h2",null,"Top "+data.items.length+" · "+data.model),
        h("p",{className:"note"},data.cutoff.slice(0,10)+(data.fallback?" · Dùng độ phổ biến vì thiếu lịch sử":" · Xếp hạng từ lịch sử trước ngày dự đoán")),
        table(["Hạng","Mã sản phẩm","Lượt tương tác","Thêm giỏ"],data.items.map((item,index)=>{
          const past = data.history.filter(event=>event.item===item);
          return [index+1,item,past.length,past.filter(event=>event.behavior==="cart").length];
        }))),
      h(History,{data,key:JSON.stringify([data.user,data.cutoff])})));
}
function Scores({metrics}) {
  const [split,setSplit] = useState("validation");
  const [k,setK] = useState(20);
  const rows = Object.entries(metrics).flatMap(([phase,models])=>Object.entries(models)
    .filter(([,scores])=>scores[split])
    .map(([name,scores])=>{
      const current = scores[split];
      return {name:labels[name]||name,phase,ndcg:current["NDCG@"+k],recall:current["Recall@"+k].mean,hr:current["HR@"+k].mean};
    })).sort((a,b)=>b.ndcg.mean-a.ndcg.mean);
  return h("section",{className:"panel"},h("h2",null,"Kết quả trên 5.000 người dùng"),
    h("div",{className:"filters"},select("Tập đánh giá",split,setSplit,[["validation","Validation"],["test","Test"]]),
      select("K",k,setK,[10,20,50].map(value=>[value,value]))),
    rows.length?h("p",{className:"note"},"Test vòng 2 mang tính thăm dò do tập Test đã được xem ở vòng đầu."):
      h("p",{className:"note"},"Tập này chưa có kết quả. Chạy huấn luyện và đánh giá theo README."),
    rows.length?table(["Mô hình","Đợt","NDCG","Độ lệch chuẩn","Recall","HR"],
      rows.map(row=>[row.name,row.phase==="phase2"?"Vòng 2":"Gốc",decimals.format(row.ndcg.mean),
        row.ndcg.std===null?"—":decimals.format(row.ndcg.std),decimals.format(row.recall),decimals.format(row.hr)])):null);
}
function Verification({external,scale}) {
  const seconds = new Intl.NumberFormat("vi-VN",{maximumFractionDigits:2});
  return h(React.Fragment,null,
    h("section",{className:"panel"},h("h2",null,"RetailRocket · Kết quả Test"),
      external.length?table(["Lịch chia","Mô hình","Truy vấn","NDCG@20"],
        external.map(row=>[row.origin,row.model,row.queries,decimals.format(row.ndcg)])):
        h("p",{className:"note"},"Chạy kiểm chứng RetailRocket theo README để tạo bảng Test.")),
    h("section",{className:"panel"},h("h2",null,"Benchmark Taobao trên CPU"),
      scale.length?table(["Mô hình","Người dùng","Ứng viên","Train (giây)","Chấm (giây)","Đỉnh RAM (MiB)"],
        scale.map(row=>[row.model,seconds.format(Number(row.users)),seconds.format(Number(row.items)),
          seconds.format(Number(row.train_seconds)),seconds.format(Number(row.predict_seconds)),
          seconds.format(Number(row.peak_mib))])):
        h("p",{className:"note"},"Chưa có kết quả benchmark trên máy.")));
}
function App() {
  const [data,setData] = useState(null);
  const [tab,setTab] = useState(0);
  const [error,setError] = useState("");
  useEffect(()=>{get("/api/results").then(setData).catch(failure=>setError(failure.message));},[]);
  return h(React.Fragment,null,
    h("header",null,h("h1",null,"Gợi ý mua hàng trên Taobao"),
      h("nav",null,...["Gợi ý và đồ thị","Kết quả mô hình","Kiểm chứng","Ablation"].map((label,index)=>
        h("button",{key:index,"aria-pressed":tab===index,onClick:()=>setTab(index)},label)))),
    h("main",null,!data?error||"Đang tải…":tab===0?h(Demo,data):tab===1?h(Scores,data):tab===2?h(Verification,data):
      h("section",{className:"panel"},h("h2",null,"Đối chứng theo thành phần"),
        data.ablation.length?table(["Nhóm","Biến thể","Quy mô","NDCG@20"],
          data.ablation.map(r=>[r.group,r.variant,r.cohort||"500 · 1 seed",decimals.format(r.ndcg)])):
          h("p",{className:"note"},"Chạy đối chứng theo README để tạo bảng kết quả."))));
}
ReactDOM.createRoot(document.getElementById("root")).render(h(App));
