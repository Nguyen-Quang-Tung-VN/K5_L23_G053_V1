# 10 — Bảng phân công công việc (V1 — 5-class ADAS)

> Mỗi người tick `[x]` khi xong và ghi kết quả vào `docs/07_nhat_ky_thi_nghiem.md`.
> "Xong khi" = tiêu chí nghiệm thu; chưa đạt thì chưa tick.
> Repo: `https://github.com/Nguyen-Quang-Tung-VN/K5_L23_G053_V1.git` · Drive chung: [K5_L23_G053_V1_shared](https://drive.google.com/drive/folders/1-xaNP9FjkjPPGRXkCBAb42xu-cYbq3p8) (`/content/drive/MyDrive/K5_L23_G053_V1_shared`).

## Vai trò
| Mã | Tên | Vai | Sở hữu file | Thí nghiệm ngày 3 |
|---|---|---|---|---|
| P1 | Học | Dữ liệu (kiểm tra) | kiểm tra `split_summary.csv` + `data_selection_report.md`, review nhãn nhiễu | E0_continue (+ review top-200) |
| P2 | Hưng | Train | `pipeline/train_baseline.py`, `pipeline/finetune.py`, quản lý compute | E1_random |
| P3 | Thế Anh | Mining & phân tích | `pipeline/matching.py`, `pipeline/mine.py`, `pipeline/review.py` | E2_hard100, rồi E5_uncertainty |
| P4 | Tùng (nhóm trưởng) | Chia dữ liệu + Thí nghiệm & đánh giá | `pipeline/prepare_data.py`, `data_selection_report.md`, `pipeline/build_mix.py`, `pipeline/evaluate.py`, `pipeline/significance.py`, `run_round.py` | E3_mix70 |
| P5 | A Tuấn | Demo & báo cáo | `demo/app.py`, `scripts/make_figures.py`, slide | E4_mix50 |

## Mốc của cả nhóm
| Mốc | Hạn | Người chịu trách nhiệm | Xong khi |
|---|---|---|---|
| M1 Dữ liệu sẵn sàng | Ngày 1, 12:00 | P4 (Tùng) | `verify_data` in `VERIFY PASSED`, `work.zip` trên `K5_L23_G053_V1_shared`, `split_summary.csv` đúng số lượng (`10000/20000/2000/test`), `data_selection_report.md` (tổng trùng = 0), `sample_boxes_check.jpg` |
| M2 Baseline + edge case | Ngày 2, 21:00 | P2 + P3 | `runs/baseline/eval/edge_case_impact.csv` có, top-3 edge case ghi vào `docs/02` |
| M3 Vòng 1 xong | Ngày 4, 18:00 | P4 | 6 thí nghiệm (E0–E5) có trong `results.csv`, `round_1/winner.json` (`mAP50`), `round_1/significance/bootstrap_ci.md` |
| M4 Vòng 2 xong | Ngày 5, 21:00 | P4 | `round_2/winner.json`, biểu đồ `05_rounds.png` |
| M5 Đóng băng số liệu | Ngày 6, 12:00 | Cả nhóm | Không chạy thêm thí nghiệm; slide dùng số trong `results.csv` |
| M6 Demo + thuyết trình | Ngày 7 | P5 + cả nhóm | Tập dượt trọn vẹn 1 lần, demo chạy không lỗi |

## Việc từng ngày

### Ngày 1 — Dữ liệu + baseline bắt đầu
- [ ] **Cả nhóm:** họp khởi động 9:00; mở notebook của vai mình, chạy ô Setup rồi `!python tests/smoke_test.py` (phải in `SMOKE TEST PASSED`).
- [ ] **P4 (Tùng):** chạy `notebooks/01_prepare_and_verify_data.ipynb`: giải nén BDD, `prepare_data --link-mode copy --export-doc`, `verify_data` (PASSED), zip `work.zip` lên `K5_L23_G053_V1_shared/data/`, commit `docs/03b_chon_du_lieu_va_ly_do.md`, gửi checklist M1 cho Hưng. *Xong khi:* M1.
- [ ] **P1 (Học):** cùng P4 đọc `data_selection_report.md`: số ảnh 4 bộ (`10000/20000/2000/test`), ROI filter `min_box_size=16` áp dụng đồng nhất train & val, tổng trùng = 0, nhãn đọc được là `det_20`. *Xong khi:* xác nhận trong nhóm chat.
- [ ] **P2:** ngay khi có M1 → `notebooks/02_train_baseline.ipynb` theo `docs/handoff_p2_hung.md` (`yolo26m.pt`, `imgsz=960`, 50 epoch, A100 `batch=16`). Theo dõi, `--resume` nếu ngắt. *Xong khi:* training đang chạy ổn.
- [ ] **P3:** đọc kỹ `matching.py`, `mine.py`; thử `review.py` trên kết quả smoke test. *Xong khi:* giải thích được công thức `hard_score` cho nhóm.
- [ ] **P4 (Tùng):** sau M1 đọc kỹ `evaluate.py`, `run_round.py`; chuẩn bị bảng `docs/07`. *Xong khi:* chạy được `evaluate` trên dữ liệu giả.
- [ ] **P5:** dựng khung demo (`demo/app.py --share`), khung slide (mở đầu, ứng dụng thực tế `docs/08`). *Xong khi:* link demo mở được.

### Ngày 2 — Phân tích baseline, chuẩn bị vòng 1
- [ ] **P2:** baseline xong → `evaluate --round 0 --exp baseline`. *Xong khi:* có `metrics_rows.csv` của baseline.
- [ ] **P3:** đọc `edge_case_impact.csv` + `recall_breakdown.csv`, chốt top-3 edge case, điền `docs/02`. *Xong khi:* M2.
- [ ] **P4:** `notebooks/03a_lead_mine_and_winner.ipynb` mục 1 (`run_round.py --round 1 --steps mine,build,review`). *Xong khi:* có 6 thư mục E0–E5 với `train.txt` trên Drive; ghi `spearman_unc_vs_hard` vào `docs/07`.
- [ ] **P1:** kiểm tra `selection_summary.csv` — đối chiếu `has_rare`, `mean_n_small`, `night` giữa E0–E5 và `D_pool`.
- [ ] **P5:** `make_figures.py` → upload các PNG baseline lên `K5_L23_G053_V1_shared/figures/` và đưa vào slide.

> ⚠️ **Trước Ngày 3 (`imgsz=960`):** Vòng 1 cố định đồng nhất `batch=8` và `chunk=16` trên cả T4 (16 GB) và L4 (22 GB) để mọi thí nghiệm `E0`–`E5` công bằng.
> Notebook `03b_member_finetune.ipynb` đặt sẵn `BATCH = 8`, `CHUNK = 16`. Báo `CUDA out of memory` → `--batch 4`.

### Ngày 3 — Chạy 6 thí nghiệm song song (30 epochs, `imgsz=960`)
- [ ] **P1:** bật `run_round.py --round 1 --steps train,eval --exp E0_continue` (chạy nền), trong lúc chờ review top-200 ảnh khó (`round_1/mining/review/`), điền cột `label_issue` trong `review_sheet.csv`, tính tỷ lệ nhãn nhiễu.
- [ ] **P2:** `run_round.py --round 1 --steps train,eval --exp E1_random`
- [ ] **P3:** `run_round.py --round 1 --steps train,eval --exp E2_hard100`, xong thì `--exp E5_uncertainty` (ai rảnh GPU trước thì nhận E5)
- [ ] **P4:** `run_round.py --round 1 --steps train,eval --exp E3_mix70`
- [ ] **P5:** `run_round.py --round 1 --steps train,eval --exp E4_mix50`
- *Xong khi:* mỗi thí nghiệm có `eval/metrics_rows.csv` và một dòng trong `docs/07`.

### Ngày 4 — So sánh, chọn cấu hình thắng
- [ ] **P4:** `run_round.py --round 1 --steps winner,significance` (bootstrap `mAP@50` chạy CPU). *Xong khi:* M3.
- [ ] **Cả nhóm (họp 14:00):** đọc `02_map_by_experiment.png`, `03_class_ap_delta.png`. Trả lời RQ1, RQ2 (`docs/01`). Ghi quyết định vào `docs/07`.
- [ ] **P3:** phân tích vì sao cấu hình thắng tốt hơn (class nào, lát cắt nào tăng).
- [ ] **P5:** cập nhật demo với model thắng.

### Ngày 5 — Vòng 2
- [ ] **P4 (+ P2 hỗ trợ GPU):** `run_round.py --round 2`. *Xong khi:* M4.
- [ ] **P3:** phân tích lỗi vòng 2 (`round_2/mining/mining_summary.json`). Trả lời RQ3.
- [ ] **P5 + P1:** toàn bộ biểu đồ, viết phần số liệu trong slide.

### Ngày 6 — Đóng băng, demo, báo cáo
- [ ] **Cả nhóm:** M5 lúc 12:00. Chỉ sửa slide/demo, không chạy thí nghiệm mới.
- [ ] **P5:** demo hoàn chỉnh: tab so sánh (chọn ảnh đêm/class hiếm), tab số liệu, tab ảnh khó.
- [ ] **P1–P4:** mỗi người viết 1–2 slide phần mình phụ trách.

### Ngày 7 — Dự phòng + tập dượt
- [ ] Tập dượt trọn bài 2 lần, bấm giờ. Quay video demo dự phòng (lỡ mạng/Colab lỗi).
- [ ] Kiểm tra checklist cuối trong `docs/09_rui_ro_va_luu_y.md`.

## Trạng thái (cập nhật ở standup 9:00)
| Ngày | P1 | P2 | P3 | P4 | P5 | Vướng mắc |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |
| 5 | | | | | | |
| 6 | | | | | | |
| 7 | | | | | | |
