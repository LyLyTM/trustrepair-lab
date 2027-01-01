# trustrepair-lab

Kiểm chứng định lượng headline của paper *Enhancing Trustworthiness
of Fine-Tuned LLMs via Regularized Subset Selection* (Kumar Shubham,
Nishant Sharma, Karn Tiwari, Prathosh A.P, arXiv:2612.47773, nộp
30/12/2026), chỉ từ abstract chính thức — không chạy hệ gốc.

Abstract: sửa model hậu SFT hai giai đoạn — (1) tìm mẫu huấn luyện
gây lỗi trustworthiness (truthfulness, stereotypical bias, machine
ethics), chọn tập con nhỏ đa dạng bằng regular hóa DPP; (2) sửa bằng
gradient ascent trong khung PBRF. Đánh giá trên "multiple LLMs of
varying sizes": cải thiện **tối đa 21%** trên các metric
trustworthiness, tác động lên perplexity **≤1%**, thay cho "hours of
retraining". Abstract không in tên/số/kích thước LLM, metric nào đạt
21%, giá trị tuyệt đối trước/sau, n prompt đánh giá, kích thước tập
con, chi phí GPU-giờ hai phía, hay CI.

## Phát hiện chính

- **21% tương đối hay điểm phần trăm không in**: baseline 0,30 đọc
  tương đối → 0,363 (+6,3 điểm, cắt 9,0% lỗi còn lại), đọc điểm %
  → 0,51. Baseline 0,70: tương đối → 0,847 (+14,7 điểm, cắt 49,0%
  lỗi), điểm % → 0,91. Baseline tối đa chứa được +21% trong [0,1]
  là 0,8264 (tương đối) / 0,79 (điểm %); baseline 0,80 đọc điểm %
  đã vượt trần (1,01). Cùng headline, chất lượng tuyệt đối cuối
  chênh nhau tới ~0,55.
- **"Up to" là max trên lưới model × 3 họ metric chưa rõ kích
  thước**: lưới 6/9/12/15 ô (2–5 model × 3 họ), một ô 21% còn lại 0
  thì mean chỉ 3,50/2,33/1,75/1,40%. Nếu các ô còn lại âm −5%
  (sửa truthfulness hại bias chẳng hạn), mean lưới 9 ô là −2,11% —
  headline dương vẫn tương thích với sửa chữa ròng âm. Metric nào
  đạt trần, model nào đạt trần: không in, nên gain có thể dồn ở
  model nhỏ nhất.
- **Metric thấp-là-tốt trộn hướng với cao-là-tốt**: bias/ethics
  thường giảm mới tốt — giảm 21% tương đối từ 0,60 → 0,474 (12,6
  điểm) nhưng từ 0,05 → 0,0395 (chỉ 1,05 điểm). Max trên các họ
  metric ngược hướng chọn ô dễ nhất; abstract không tách.
- **Perplexity ≤1% thiếu baseline, hướng và cách gộp**: ppl 5 →
  ≤5,05, ppl 50 → ≤50,50, cùng ΔNLL 0,00995 nats/token (9,95 nats
  trên 1.000 token). "Impact" không nói tăng hay giảm. Nếu ≤1% là
  trung bình 4 model, một model +4% (còn lại 0) hay +7% (còn lại
  −1% trung bình) vẫn khớp; nếu là max thì chặt hơn nhiều. Tỉ lệ
  đánh đổi headline 21:1 cũng sụp theo mean thật: mean 2,33% ở
  lưới 9 ô thì tỉ lệ chỉ 2,33:1, và hai vế khác đơn vị.
- **"Small subset" và "compute-efficient" không có số**: tập con
  0,1% hay 10% dữ liệu chênh chi phí sửa 100 lần; sửa 0,9 giờ vs
  retrain 2 giờ là 2,2x, sửa 0,1 giờ vs 100 giờ là 1.000x — cả
  hai đều khớp "thay cho hours of retraining". Chi phí giai đoạn 1
  (chấm điểm ảnh hưởng trên toàn bộ mẫu) có tính vào không: trống.
- **Độ chắc thống kê trống theo n**: +21% tương đối từ baseline
  0,50 (→0,605) cho z minh họa không ghép cặp 1,50 ở n=100 prompt,
  3,36 ở n=500, 4,75 ở n=1.000. n thật, ghép cặp và CI không in.

## Chạy

```bash
python3 -m unittest -v   # 13 test
python3 benchmark.py     # 8 bảng census
```

Thư viện chuẩn thuần, số học `Fraction` chính xác ở chỗ được.

## English summary

Quantitative census of the TrustRepair abstract (arXiv:2612.47773):
"up to 21%" trustworthiness improvement with "≤1%" perplexity impact
across unnamed LLMs. The 21% is ambiguous between relative and
percentage points (baseline 0.30 → 0.363 vs 0.51; ceiling baseline
0.8264 vs 0.79). As a max over an undisclosed model × 3-metric-family
grid it is compatible with a mean gain of 1.40–3.50%, or a negative
mean if other cells regress 5%. Lower-is-better bias/ethics metrics
mix directions in the same max. The ≤1% perplexity bound lacks its
baseline, sign, and aggregation (mean vs max), and "small subset" /
"compute-efficient" carry no numbers, so the speedup over retraining
ranges from 2.2x to 1000x under the same wording.
