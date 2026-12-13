# 07 — Nhật ký thí nghiệm (V1 — 5-class ADAS, 960px)

> Ghi mỗi lần chạy. Chỉ số chính: `mAP@50` (phụ: `mAP@50:95`), lấy từ `runs/results.csv` (slice `all`, `test_hard`, `test_normal`).
> Cấu hình V1: 5 class ADAS (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), `min_box_size=16`, `yolo26m.pt`, `imgsz=960` (baseline A100 `batch=16`; fine-tune/eval T4 & L4 đồng nhất `batch=8`, `chunk=16`).
> Sơ đồ tổng hợp toàn bộ pipeline 3 nhánh: ![Sơ đồ toàn bộ pipeline 3 nhánh](../reports/figures/full_pipeline_3_branches.png)

## Bảng tổng (Toàn bộ 16 thí nghiệm: Vòng 0, Vòng 1 & 3 nhánh Vòng 2–3)

| Ngày | Nhánh / Kịch bản | Vòng | Exp | Init | Ảnh mới | Ảnh dễ / Replay | mAP50 | mAP | mAP50 test_hard | mAP50 test_normal | mAP50 night | mAP50 rain_snow | AP50 bus | AP50 truck | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2026-12-12 | Nền tảng | 0 | `baseline` | `yolo26m.pt` | 10000 | – | 71.85 | 48.21 | 71.98 | 82.32 | 66.52 | 70.64 | 58.31 | 61.57 | 4.09 | Hưng | A100, 49/50 epochs (early stop), `imgsz=960`, `batch=16` |
| 2026-12-12 | Vòng 1 | 1 | `E0_continue` | `baseline` | 0 | 2000 `D_base` | 71.47 | 47.92 | 71.58 | 82.17 | 65.90 | 70.51 | 58.21 | 60.32 | 1.31 | Học | Đối chứng (`control: true`), 25 epochs, chỉ train tiếp trên `D_base` (`-0.38` mAP50) |
| 2026-12-12 | Vòng 1 | 1 | `E1_random` | `baseline` | 2000 | 0 | 72.17 | 48.76 | 72.39 | 82.67 | 66.92 | 71.09 | 57.68 | 62.35 | 1.18 | A Tuấn | Kaggle T4, 25 epochs, chọn ngẫu nhiên 2.000 ảnh, GPU giờ chỉ tính huấn luyện (`71fd3b5`) |
| 2026-12-12 | Vòng 1 | 1 | **`E2_hard100`** | `baseline` | 2000 | 0 | **72.79** | **49.09** | **73.32** | **83.19** | 67.32 | 71.38 | **60.92** | 60.87 | 1.37 | Thế Anh | Winner Vòng 1 (100% hard, 25 epochs), `+0.94` vs M0, `+0.63` vs `E1_random`; `truck` giảm nhẹ `-0.70` |
| 2026-12-12 | Vòng 1 | 1 | `E3_mix70` | `baseline` | 1400 | 600 `D_base` | 72.64 | 48.97 | 73.06 | 83.02 | 67.16 | **71.46** | 60.10 | 61.46 | 1.33 | Hưng | Colab T4, 25 epochs, `batch=8`, `imgsz=960` (`71fd3b5`) |
| 2026-12-12 | Vòng 1 | 1 | `E4_mix50` | `baseline` | 1000 | 1000 `D_base` | 72.62 | 48.79 | 72.97 | 83.07 | **67.39** | 71.45 | 60.32 | 61.08 | 1.22 | Học | Colab T4, 25 epochs, `batch=8`, `imgsz=960`, 50:50 hard:easy (`93e269e`) |
| 2026-12-12 | Vòng 1 | 1 | `E5_uncertainty` | `baseline` | 1400 | 600 `D_base` | 72.47 | 48.87 | 72.67 | 83.10 | 66.51 | 71.40 | 58.63 | 61.90 | 0.69 | Tùng | Label-free uncertainty, 25 epochs (best ep 16, `dev_2k=74.25%`), vượt `E1_random` (`+0.30, p=0.008`) |
| 2026-12-12 | Nhánh 1 / Nhánh 2* | 2 | `scen1_E2_hard100` | `round_1/E2_hard100` | 2000 | 0 | 72.61 | 49.05 | 72.88 | – | 67.62 | 71.34 | 56.65 | 63.36 | – | – | Re-mine `from_E2`, 100% hard, 25 epochs, `lr0=0.0008`; dùng chung cho `scen2_E2_hard100` |
| 2026-12-12 | Nhánh 1 (`scen1`) | 2 | **`scen1_E3_mix70`** | `round_1/E2_hard100` | 1400 | 600 `D_base` | **72.86** | **49.18** | **73.10** | – | 67.86 | **71.65** | 58.16 | **63.69** | – | – | Top Nhánh 1; re-mine `from_E2`, 70:30 hard:easy, `+0.07` vs R1 `E2` (`p=0.312`) |
| 2026-12-13 | Nhánh 1 (`scen1`) | 2 | `scen1_E4_mix50` | `round_1/E2_hard100` | 1000 | 1000 `D_base` | 72.62 | 48.98 | 72.78 | – | 67.22 | 71.46 | 57.35 | 63.60 | – | – | Re-mine `from_E2`, bổ sung 50:50 hard:easy (`710c52a`) |
| 2026-12-12 | Nhánh 1 (`scen1`) | 2 | `scen1_E1_random` | `round_1/E2_hard100` | 2000 | 0 | 72.77 | 49.07 | 72.94 | – | **67.90** | 71.11 | **59.15** | 62.95 | – | – | Đối chứng ngẫu nhiên xuất phát từ R1 `E2_hard100` |
| 2026-12-12 | Nhánh 2 (`scen2`) | 2 | **`scen2_E3_mix70`** | `round_1/E3_mix70` | 1400 | 600 `D_base` | **73.05** | **49.31** | **73.33** | – | **67.62** | **72.18** | 59.34 | **63.47** | – | – | **Winner Nhánh 1 & Nhánh 2**; luồng 2k duy nhất tăng có ý nghĩa qua 2 vòng (`+0.41` vs R1 `E3`, `p=0.000`) |
| 2026-12-13 | Nhánh 2 (`scen2`) | 2 | `scen2_E4_mix50` | `round_1/E4_mix50` | 1000 | 1000 `D_base` | 72.43 | 48.78 | 72.68 | – | 67.10 | 71.06 | 57.57 | 62.95 | – | – | Re-mine `from_E4`, 50:50 hard:easy (`710c52a`) |
| 2026-12-12 | Nhánh 2 (`scen2`) | 2 | `scen2_E1_random` | `round_1/E1_random` | 2000 | 0 | 72.30 | 48.74 | 72.46 | – | 67.37 | 71.12 | **59.45** | 61.23 | 0.64 | A Tuấn | Kaggle T4, dừng sớm sau 11/25 epoch, tốt nhất ở epoch 1; GPU giờ chỉ tính huấn luyện (`9947223`) |
| 2026-12-12 | Nhánh 3 (Replay) | 2 | **`R2_mix70_4k`** | `round_1/E2_hard100` | 4000 | 1000 `D_base` + 1000 R1 | **73.43** | **49.69** | **73.70** | **83.68** | **68.12** | **72.08** | 59.78 | **63.76** | 0.60 | Học | Colab A100, 20 epochs, `lr0=0.0004`, tích lũy 6.000 ảnh chống quên; Release Gate **PASS** (`+1.58` vs M0, `+0.64` vs R1) |
| 2026-12-12 | Nhánh 3 (Replay) | 3 | **`R3_mix70_4k`** | `round_2/R2_mix70_4k` | 4000 | 1000 `D_base` + 3000 R1&R2 | **73.66** | **49.89** | **73.93** | **83.63** | **68.62** | **72.13** | **60.28** | **64.13** | 0.58 | Học | Colab A100, 15 epochs, `lr0=0.00025`, tích lũy 8.000 ảnh (10k ảnh mới); **Champion #1** trên `D_dev` (74.86%) & `D_test` (73.66%, `+1.81` vs M0) |

> *Ghi chú:* Các thí nghiệm `scen1_*` và `scen2_*` được chạy theo cấu hình nhánh `main` (9 lát cắt, chưa tách riêng cột `test_normal`), còn `baseline`, Vòng 1 và Nhánh 3 (`R2/R3_mix70_4k`) có đủ 10 lát cắt gồm `test_normal` (`2.864` ảnh).

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| 2026-12-12 | Chốt Winner Vòng 1 = `E2_hard100` | Cao nhất Vòng 1 trên `mAP@50 all` (`72.79%`, `+0.94` vs Baseline, `+0.63` vs `E1_random`, `p=0.000`) và `test_hard` (`73.32%`, `+1.33` vs Baseline). Tuy nhiên `AP50 truck` tụt nhẹ `-0.70` (`61.57 → 60.87`) do không có replay ảnh dễ. |
| 2026-12-12 | So sánh Nhánh 1 (`scen1`) & Nhánh 2 (`scen2`) ở ngân sách +2.000 ảnh | Nhánh 1 đi ngang quanh R1 `E2_hard100` (`scen1_E3_mix70` đạt `72.86%`, `+0.07`, `p=0.312`; `bus` tụt còn `56.65%–59.15%`). Ở Nhánh 2, **`scen2_E3_mix70`** đạt **`73.05%`** (`+0.41` vs R1 `E3`, `p=0.000`; `+0.75` vs `scen2_E1_random`, `p=0.000`), khẳng định tỷ lệ 70:30 là ổn định nhất khi không có cumulative replay. |
| 2026-12-12 | Nhánh 3 Vòng 2 chạy `R2_mix70_4k` từ `E2_hard100` (`+4.000` khó mới + `1.000` R1 + `1.000 D_base`) | Re-mine trên 18.000 ảnh còn lại của `D_pool`, kết hợp replay chống quên và hạ `lr0=0.0004` giúp bứt phá cả 5 class (`mAP50=73.43%`, `+0.64` vs R1, `p=0.000`), cứu hẳn `truck` (`60.87 → 63.76`, `+2.89`), đạt **PASS** cả 3 cửa Release Gate (`test_normal = 83.68%`, `+0.49` vs R1). |
| 2026-12-12 | Nhánh 3 Vòng 3 chạy tiếp `R3_mix70_4k` từ `R2_mix70_4k` (`+4.000` mới + `3.000` R1&R2 + `1.000 D_base`) | Đạt đỉnh hiệu năng (`mAP50=73.66%`, `mAP=49.89%`, `night=68.62%`, `test_hard=73.93%`), có ý nghĩa thống kê so với R2 (`+0.23 [+0.05, +0.37], p=0.006`). Biên tăng thu hẹp (`+0.94 → +0.64 → +0.23`) và `test_normal` đi ngang (`83.68 → 83.63`, `-0.05, p=0.730`) ⇒ dừng vòng lặp Active Learning sau Vòng 3 (chạm vùng bão hòa `YOLO26m @ 960px`). |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| 2026-12-12 | `rounds.2` (`main`) | – → `[scen1_E2_hard100, scen1_E3_mix70, scen1_E4_mix50, scen1_E1_random, scen2_E3_mix70, scen2_E4_mix50, scen2_E1_random]` | Thử nghiệm song song Kịch bản 1 (cố định mốc R1 `E2`) và Kịch bản 2 (luồng độc lập), bổ sung cả biến thể `mix50` (`710c52a`). |
| 2026-12-12 | `significance.slices` & `evaluate.py` (`p1/round2-test-normal-demo`) | `[all, test_hard]` → `[all, test_hard, test_normal]` | Bổ sung slice `test_normal` (`~test_hard`, 2.864 ảnh) để kiểm chứng chống quên (Stability Gate) bên cạnh hiệu năng ca khó (Plasticity). |
| 2026-12-12 | `rounds.2` & `experiments.R2_mix70_4k` (`p1/round2-test-normal-demo`) | 2.000 ảnh, `lr0=0.0008`, 25 ep → `n_new=4000, n_easy=1000, replay_prev_rounds=0.5`, `lr0=0.0004`, 20 ep | Mở rộng ngân sách đào mẫu khó Vòng 2 kết hợp cumulative replay 50% ảnh khó Vòng 1 + 1.000 ảnh `D_base` để kéo trần `mAP@50` và tránh catastrophic forgetting. |
| 2026-12-12 | `rounds.3` & `experiments.R3_mix70_4k` (`p1/round2-test-normal-demo`) | *(mới)* `n_new=4000, n_easy=1000, replay_prev_rounds=0.5`, `lr0=0.00025`, 15 ep, `close_mosaic=5` | Chạy vòng lặp thứ 3 với LR giảm tiếp để tinh chỉnh mịn gần điểm bão hòa `YOLO26m @ 960px`. |

## Ghi chú Mining, Validation Gate `D_dev` & ONNX Benchmark
- **Mining & TIDE Oracle (Baseline):** Phân tích TIDE trên 9.972 ảnh `D_test` cho thấy lỗi bỏ sót (`Miss / FN = 28.463` box) chiếm trần cải thiện lớn nhất (`+25.26` điểm `mAP@50`, `+31.12` điểm `mAP`), tiếp đến là nhầm class (`Cls = 2.064` box, `+8.80` điểm `mAP@50`) và báo nhầm nền (`Bkg = 13.059` box, `+3.86` điểm `mAP@50`).
- **Chống rò rỉ dữ liệu (`D_dev` Validation Gate, 2.000 ảnh):** Xếp hạng trên `D_dev` khớp tuyệt đối Top-1 & Top-2 với `D_test`: #1 `R3_mix70_4k` (`dev_mAP50=74.86%`, `test_mAP50=73.66%`, `top1_agree=True`), #2 `R2_mix70_4k` (`dev_mAP50=74.52%`, `test_mAP50=73.43%`), và 3 vị trí cuối (`E1_random`, `Baseline`, `E0_continue`) khớp hoàn toàn thứ tự.
- **Tốc độ suy luận triển khai (ONNX / A100, `R3_mix70_4k`, `imgsz=960`):** Trọng số `.pt = 44.05 MB`, `.onnx = 81.93 MB`; `Ultralytics E2E FP16 (1280x720) = 60.6 FPS (16.51 ms)` trên NVIDIA A100-SXM4-40GB; PyTorch FP32 `51.6 FPS (19.38 ms)`; PyTorch FP16 `43.0 FPS (23.27 ms)`; ONNX Runtime CPU `3.2 FPS (314.89 ms)`.

## Kết quả kiểm định Bootstrap 95% CI (`mAP@50`, `n_boot=500`)
- **Vòng 1 (so với `baseline` và `E1_random`):**
  - `E2_hard100` vs `baseline`: `all` **`+0.94 [+0.65, +1.27] (p=0.000) ✔`** | `test_hard` **`+1.33 [+1.08, +1.66] (p=0.000) ✔`** | `test_normal` **`+0.87 [+0.62, +1.08] (p=0.000) ✔`**
  - `E2_hard100` vs `E1_random`: `all` **`+0.63 [+0.35, +0.90] (p=0.000) ✔`** | `test_hard` **`+0.92 [+0.67, +1.22] (p=0.000) ✔`** | `test_normal` **`+0.52 [+0.31, +0.71] (p=0.000) ✔`**
  - `E3_mix70` vs `E1_random`: `all` `+0.48 [+0.22, +0.71] (p=0.000) ✔` | `E4_mix50` vs `E1_random`: `+0.46 [+0.19, +0.73] (p=0.002) ✔` | `E5_uncertainty` vs `E1_random`: `+0.30 [+0.07, +0.52] (p=0.008) ✔`
  - `E0_continue` vs `baseline`: `-0.38 [-0.63, -0.21] (p=1.000)` (chỉ train thêm trên `D_base` gây overfit nhẹ).
- **Vòng 2 — Nhánh 1 & Nhánh 2 (`scen1` / `scen2`):**
  - `scen1_E3_mix70` vs `baseline`: `all` **`+1.00 [+0.75, +1.29] (p=0.000) ✔`** | vs `R1_E2_hard100`: `+0.07 [-0.21, +0.36] (p=0.312)` | vs `scen1_E1_random`: `+0.09 [-0.13, +0.31] (p=0.214)`
  - `scen1_E2_hard100` vs `R1_E2_hard100`: `all` `-0.19 [-0.49, +0.08] (p=0.902)` | `test_hard` `-0.43 [-0.74, -0.15] (p=1.000)`
  - `scen1_E4_mix50` vs `R1_E2_hard100`: `all` `-0.18 [-0.48, +0.11] (p=0.880)` | `scen1_E1_random` vs `R1_E2_hard100`: `-0.02 [-0.28, +0.23] (p=0.574)`
  - `scen2_E3_mix70` vs `baseline`: `all` **`+1.20 [+0.97, +1.45] (p=0.000) ✔`** | vs `R1_E3_mix70`: **`+0.41 [+0.16, +0.65] (p=0.000) ✔`** | vs `scen2_E1_random`: **`+0.75 [+0.51, +1.01] (p=0.000) ✔`** | vs `scen1_E1_random`: **`+0.28 [+0.05, +0.49] (p=0.008) ✔`**
  - `scen2_E4_mix50` vs `scen2_E1_random`: `all` `+0.13 [-0.13, +0.41] (p=0.146)` | `scen2_E1_random` vs `R1_E1_random`: `+0.13 [-0.09, +0.30] (p=0.156)`
- **Vòng 2 & 3 — Nhánh 3 (`R2_mix70_4k`, `R3_mix70_4k`):**
  - `R2_mix70_4k` vs `baseline`: `all` **`+1.58 [+1.33, +1.82] (p=0.000) ✔`** | `test_hard` **`+1.72 [+1.49, +2.01] (p=0.000) ✔`** | `test_normal` **`+1.36 [+1.06, +1.56] (p=0.000) ✔`**
  - `R2_mix70_4k` vs `R1_E2_hard100`: `all` **`+0.64 [+0.39, +0.89] (p=0.000) ✔`** | `test_hard` **`+0.39 [+0.14, +0.62] (p=0.000) ✔`** | `test_normal` **`+0.49 [+0.33, +0.63] (p=0.000) ✔`**
  - `R3_mix70_4k` vs `baseline`: `all` **`+1.81 [+1.57, +2.05] (p=0.000) ✔`** | `test_hard` **`+1.94 [+1.70, +2.23] (p=0.000) ✔`** | `test_normal` **`+1.31 [+1.04, +1.53] (p=0.000) ✔`**
  - `R3_mix70_4k` vs `R2_mix70_4k`: `all` **`+0.23 [+0.05, +0.37] (p=0.006) ✔`** | `test_hard` **`+0.22 [+0.03, +0.38] (p=0.010) ✔`** | `test_normal` `-0.05 [-0.15, +0.09] (p=0.730)` (không hồi quy có ý nghĩa thống kê).
