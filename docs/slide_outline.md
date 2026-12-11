# Dàn ý slide thuyết trình — Hard Example Fine-Tuning trên BDD100K

> Người phụ trách: **P5 — A Tuấn**. Slide 1–6 dựng ngay được (không cần số liệu thí nghiệm).
> Slide 7–10 là **chỗ trống** — chỉ điền khi có số trong `runs/results.csv` (không chép tay, không đoán trước).
> Mỗi slide: ý chính · nội dung · hình gợi ý · câu nói khi thuyết trình · nguồn.
> Thời lượng gợi ý: ~12 phút (slide 1–6: 6 phút, slide 7–10: 6 phút) + demo 3 phút.

---

## Slide 1 — Tên đề tài và bài toán
**Ý chính:** Chỉ fine-tune bằng những ảnh model đang làm sai.

- Đề tài: **Hard Example Fine-Tuning** — Object Detection trên **BDD100K ADAS (5-class)**, model **YOLO26m** (`imgsz=960`, Ultralytics).
- Nhóm K5_L23_G053_V1 · 5 người · 7 ngày · Colab Pro (5 tài khoản chạy song song).
- Bài toán: model phát hiện vật thể đã train xong nhưng sai nhiều ở đêm, mưa/tuyết, class hiếm.
  Thêm dữ liệu ngẫu nhiên thì tốn nhãn mà không nhắm đúng chỗ yếu.
- "Edge case" do nhóm **tự định nghĩa** bằng metadata (thời điểm, thời tiết, class hiếm) và lỗi của model.

**Hình:** 1 ảnh BDD ban đêm/mưa có box bỏ sót (lấy từ `runs/round_1/mining/review/`, màu vàng = bỏ sót).
**Nói:** "Câu hỏi của nhóm: với cùng ngân sách ảnh, chọn ảnh model đang sai có giúp model tiến bộ nhanh hơn chọn ngẫu nhiên không?"
**Nguồn:** `docs/01_de_tai_va_muc_tieu.md`

---

## Slide 2 — Vì sao bài toán này có thật: data engine của ADAS
**Ý chính:** Không ai gán nhãn được hết dữ liệu — phải chọn.

- Đội xe tự lái / ADAS thu hàng triệu giờ video; gán nhãn box rất đắt → chỉ gán nhãn đoạn model **sai hoặc không chắc**,
  train lại, lặp lại ("data engine").
- Đo trực tiếp trong dự án: **số ảnh mới cần nhãn** (`n_new`) so với **mức tăng mAP**.
- Cùng vòng lặp áp dụng cho MLOps / continual learning, camera giao thông, kiểm tra lỗi sản phẩm, y tế.

**Hình:** sơ đồ vòng tròn 4 bước: thu dữ liệu → model chạy → chọn ảnh khó → gán nhãn + train lại.
**Nói:** "Dự án này là phiên bản thu nhỏ của vòng lặp đó, chạy được bằng một lệnh."
**Nguồn:** `docs/08_ung_dung_thuc_te.md`
**Lưu ý:** câu chốt "chọn đúng ảnh model đang sai giúp tiến bộ nhanh hơn ngẫu nhiên" **chỉ dùng ở slide 10, sau khi có số liệu E1 vs E3**.

---

## Slide 3 — Câu hỏi nghiên cứu và tiêu chí thành công
**Ý chính:** 4 câu hỏi, mỗi câu trả lời bằng một cặp thí nghiệm có khoảng tin cậy.

| | Câu hỏi | Trả lời bằng |
|---|---|---|
| RQ1 | Cùng K ảnh mới, chọn ảnh khó có hơn chọn ngẫu nhiên? | E2/E3 so với E1 |
| RQ2 | 100% ảnh khó hay trộn ảnh khó + dễ? Tỷ lệ nào? | E2 vs E3 vs E4 |
| RQ3 | Lặp vòng 2 còn tăng không? | Vòng 2 vs vòng 1 |
| RQ4 | Ảnh chưa có nhãn: chọn theo độ bất định giữ được bao nhiêu? | E5 so với E3 và E1 |

**Tiêu chí thành công:**
- Cấu hình tốt nhất **> E1_random** trên D_test_hard và **không thua** trên mAP tổng.
- Có bảng **edge case impact** giải thích vì sao chọn các edge case.
- Một vòng chạy lại bằng **1 lệnh** (`run_round.py`); demo so sánh trực quan baseline vs model mới.
- Chỉ số chính: **mAP@0.50** (`mAP50`); phụ: COCO `mAP@0.5:0.95` (`mAP`), AP từng class, `mAP50` từng lát cắt.

**Nói:** "Mọi kết luận đều kèm khoảng tin cậy 95% — chênh lệch nhỏ có thể chỉ là may rủi."
**Nguồn:** `docs/01_de_tai_va_muc_tieu.md`

---

## Slide 4 — Dữ liệu: chia 4 bộ và D_test_hard theo metadata
**Ý chính:** Chia cố định, phân tầng, không trùng ảnh; tập khó định nghĩa **trước** khi train.

| Bộ | Số ảnh | Vai trò |
|---|---|---|
| D_base | 10.000 | Train baseline (`yolo26m.pt`, `imgsz=960`, 50 epochs, A100 `batch=16`) |
| D_pool | 20.000 | Mỏ đào ảnh khó (= 5× ngân sách K = 4.000) |
| D_dev | 2.000 | Early stopping |
| D_test | 10.000 (lọc theo ROI) | BDD val chính thức — **không bao giờ đào trên tập này** |

- Nhãn **Detection 2020 (`det_20`)**, **5 class ADAS** (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), ADAS ROI filter `min_box_size: 16` px đồng nhất cho train và val. Lấy mẫu **phân tầng** theo thời điểm × thời tiết (seed 42).
- Kiểm chứng: điền số liệu thực tế từ `docs/03b_chon_du_lieu_va_ly_do.md` sau M1 (**tổng ảnh trùng = 0**).
- **D_test_hard** = night ∪ rain_snow ∪ has_rare (điền số ảnh thực tế từ `data_selection_report.md` sau M1).
- Vì sao theo metadata, không theo lỗi baseline: lọc theo ảnh baseline làm sai → model nào sau đó cũng "tăng" nhờ
  **hồi quy về trung bình** → số bị thổi phồng.

**Hình:** bảng 4 bộ + biểu đồ cột tỷ lệ night/rain/snow giữa 4 bộ (số trong `docs/03b`); 1 ô từ `sample_boxes_check.jpg`.
**Nói:** "Tập khó cố định trước khi train, như nhau cho mọi model — đó là điều kiện để so sánh công bằng."
**Nguồn:** `docs/03_chia_du_lieu.md`, `docs/03b_chon_du_lieu_va_ly_do.md`

---

## Slide 5 — Đào ảnh khó và ma trận thí nghiệm E0–E5
**Ý chính:** Hai cách chấm "độ khó": có nhãn (`hard_score`) và không cần nhãn (`unc_score`).

- **`hard_score`** (cần nhãn): ghép dự đoán ↔ nhãn, cộng lỗi có trọng số class:
  bỏ sót + báo nhầm/báo trùng + nhầm class + 0,5 × box lệch, chia √(số vật trong ảnh) để ảnh đông xe không tự thắng.
- **`unc_score`** (không cần nhãn): cộng `4·conf·(1−conf)` của mọi dự đoán — cao nhất khi model phân vân (conf ≈ 0,5).
- Trọng số class: class hiếm nặng hơn; **giới hạn** để class cực hiếm `train` (25 box) không lấn át.

| ID | Ảnh mới từ pool | Ảnh dễ (D_base) | Cần nhãn để chọn? | Câu hỏi |
|---|---|---|---|---|
| E0_continue | 0 | 4.000 | — | Chỉ train lâu hơn có tự tăng? (đối chứng) |
| **E1_random** | 4.000 ngẫu nhiên | 0 | không | **Đối chứng bắt buộc** |
| E2_hard100 | 4.000 khó | 0 | có | 100% ảnh khó |
| E3_mix70 | 2.800 khó | 1.200 | có | Trộn 70:30 |
| E4_mix50 | 2.000 khó | 2.000 | có | Trộn 50:50 |
| E5_uncertainty | 2.800 bất định | 1.200 | **không** | Bản dùng được ngoài thực tế |

Cùng tổng 4.000 ảnh, cùng epoch, cùng seed — chỉ khác **dữ liệu**.
**Hình:** 1 ảnh review (xanh = đúng, vàng = bỏ sót, đỏ = báo nhầm, cam = nhầm class).
**Nói:** "E3 dùng ít ảnh mới hơn E1 — nếu E3 vẫn thắng thì vừa tốt hơn vừa rẻ nhãn hơn."
**Nguồn:** `docs/04_phuong_phap_finetune.md`

---

## Slide 6 — Pipeline khép kín và kiểm định thống kê
**Ý chính:** Một lệnh = một vòng; mỗi kết luận có khoảng tin cậy 95%.

- Vòng lặp: **mine → build → review → train → eval → winner → significance** (`run_round.py --round r`).
  Vòng 2 tự khởi tạo từ model thắng, bỏ ảnh đã dùng, đào trên 16.000 ảnh pool còn lại.
- Mọi tham số trong `configs/project.yaml`; seed cố định; mỗi vòng chỉ đổi config.
- **Paired bootstrap:** lấy mẫu lại 10.000 ảnh test có hoàn lại (cùng mẫu cho mọi model), tính lại mAP → khoảng tin cậy
  95% của Δ mAP so với E1_random, E0_continue, baseline.
- Quy tắc: chỉ nói "A tốt hơn B" khi khoảng tin cậy **không chứa 0**; còn lại ghi "chưa phân biệt được".

**Hình:** sơ đồ vòng lặp (vẽ lại từ `docs/05`).
**Nói:** "Pipeline này thay D_pool bằng dữ liệu mới của đội xe là chạy lại được."
**Nguồn:** `docs/05_vong_lap_pipeline.md`, `docs/04_phuong_phap_finetune.md` mục 4b

---

## Slide 7 — [CHỜ SỐ LIỆU · Ngày 2] Baseline sai ở đâu
- Hình: `01_edge_case_impact.png`.
- Điền: baseline mAP = ___ · mAP D_test_hard = ___ · mAP night = ___ · AP rider = ___ · AP motorcycle = ___ (`docs/07`, dòng baseline).
- Top-3 edge case = ___ (`docs/02`, P3 chốt; so trong cùng cột `type` của `edge_case_impact.csv`).
- Tỷ lệ nhãn nhiễu trong top-200 = ___ % (`review_sheet.csv`).

## Slide 8 — [CHỜ SỐ LIỆU · Ngày 4] Kết quả vòng 1: E0–E5
- Hình: `02_map_by_experiment.png`, `06_bootstrap_ci.png`; phụ: `03_class_ap_delta.png`, `04_selection_composition.png`.
- Điền: cấu hình thắng = ___ (`round_1/winner.json`); Δ so với E1_random = ___ [CI ___, ___] (`bootstrap_ci.md`).
- Trả lời RQ1, RQ2, RQ4 — mỗi câu một dòng, kèm ✔ hoặc "chưa phân biệt được".
- Spearman(`unc_score`, `hard_score`) = ___ (`mining_summary.json`).

## Slide 9 — [CHỜ SỐ LIỆU · Ngày 5] Vòng 2 + demo trực tiếp
- Hình: `05_rounds.png` (baseline → winner vòng 1 → vòng 2). Trả lời RQ3.
- **Demo Gradio** (`notebooks/04_figures_and_demo.ipynb`, `demo/app.py --share`): tab "So sánh model" — baseline vs model thắng
  trên 2–3 ảnh đêm/mưa chọn sẵn; tab "Hard examples". Có **video dự phòng** nếu mạng/Colab lỗi.

## Slide 10 — [CHỜ SỐ LIỆU · Ngày 6] Kết luận, giới hạn, hướng tiếp
- Kết luận: chỉ dùng câu chốt của `docs/08` **nếu** slide 8 có ✔ cho cấu hình thắng so với E1_random.
- Giới hạn (đã biết trước): mỗi thí nghiệm chạy 1 seed (CI chỉ đo độ bất định của tập test); mAP tính với `max_det = 300`
  (COCO chuẩn dùng 100); `hard_score` cần nhãn của pool — E5 là bản không cần nhãn.
- Hướng tiếp: thay D_pool bằng dữ liệu mới, active learning hoàn toàn không nhãn, nhiều seed.

---

## Hình và nguồn số liệu
| Hình | File (`K5_L23_G053_V1_shared/figures/`) | Có từ |
|---|---|---|
| Edge case baseline | `01_edge_case_impact.png` | Ngày 2 |
| mAP theo thí nghiệm | `02_map_by_experiment.png` | Ngày 4 |
| Δ AP từng class | `03_class_ap_delta.png` | Ngày 4 |
| Thành phần tập ảnh khó | `04_selection_composition.png` | Ngày 2 (sau `mine,build`) |
| mAP qua các vòng | `05_rounds.png` | Ngày 5 |
| Khoảng tin cậy bootstrap | `06_bootstrap_ci.png` | Ngày 4 |

Vẽ lại bằng `notebooks/04_figures_and_demo.ipynb` mỗi khi có kết quả mới. Ngày 6, 12:00 đóng băng số liệu — sau mốc này không đổi số trên slide.
