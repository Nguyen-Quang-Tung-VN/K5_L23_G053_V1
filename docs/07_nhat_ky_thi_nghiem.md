# 07 — Nhật ký thí nghiệm (V1 — 5-class ADAS, 960px)

> Ghi mỗi lần chạy. Chỉ số chính: `mAP@50` (phụ: `mAP@50:95`), lấy từ `runs/results.csv` (slice `all`, `test_hard`, `test_normal`).
> Cấu hình V1: 5 class ADAS (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), `min_box_size=16`, `yolo26m.pt`, `imgsz=960` (baseline A100 `batch=16`; fine-tune/eval đồng nhất `batch=8`, `chunk=16`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ / Replay | mAP50 | mAP | mAP50 test_hard | mAP50 test_normal | mAP50 night | AP50 bus | AP50 truck | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-12 | 0 | baseline | yolo26m.pt | 10000 | – | 71.85 | 48.21 | 71.98 | 82.32 | 66.52 | 58.31 | 61.57 | 4.09 | Hưng | A100, 49/50 epochs (early stop), `imgsz=960`, `batch=16` |
| 2026-12-12 | 1 | E0_continue | baseline | 0 | 2000 | 71.47 | 47.92 | 71.58 | 82.17 | 65.90 | 58.21 | 60.32 | 1.31 | Học | Đối chứng (`control: true`), 25 epochs, chỉ train tiếp trên `D_base` (-0.38 mAP50) |
| 2026-12-12 | 1 | E1_random | baseline | 2000 | 0 | 72.17 | 48.76 | 72.39 | 82.67 | 66.92 | 57.68 | 62.35 | 1.18 | A Tuấn | Kaggle T4, 25 epochs, chọn ngẫu nhiên 2.000 ảnh, GPU giờ chỉ tính huấn luyện (`71fd3b5`) |
| 2026-12-12 | 1 | E2_hard100 | baseline | 2000 | 0 | 72.79 | 49.09 | 73.32 | 83.19 | 67.32 | 60.92 | 60.87 | 1.37 | Thế Anh | Winner Vòng 1 (100% hard, 25 epochs), +0.94 vs M0, +0.63 vs E1_random; `truck` giảm nhẹ -0.70 |
| 2026-12-12 | 1 | E3_mix70 | baseline | 1400 | 600 | 72.64 | 48.97 | 73.06 | 83.02 | 67.16 | 60.10 | 61.46 | 1.33 | Hưng | Colab T4, 25 epochs, batch=8, imgsz=960 (`71fd3b5`) |
| 2026-12-12 | 1 | E4_mix50 | baseline | 1000 | 1000 | 72.62 | 48.79 | 72.97 | 83.07 | 67.39 | 60.32 | 61.08 | 1.22 | Học | Colab T4, 25 epochs, batch=8, imgsz=960, 50:50 hard:easy, GPU giờ chỉ tính huấn luyện (`93e269e`) |
| 2026-12-12 | 1 | E5_uncertainty | baseline | 1400 | 600 | 72.47 | 48.87 | 72.67 | 83.10 | 66.51 | 58.63 | 61.90 | 0.69 | Tùng | Label-free uncertainty, 25 epochs, vượt E1_random (+0.30, p=0.008) dù không dùng nhãn pool |
| 2026-12-12 | 2 | R2_mix70_4k | R1 `E2_hard100` | 4000 | 1000 `D_base` + 1000 R1 | **73.43** | **49.69** | **73.70** | **83.68** | **68.12** | 59.78 | **63.76** | 0.60 | Học | Colab A100, 20 epochs, `lr0=0.0004`, tích lũy 6.000 ảnh chống quên; Release Gate **PASS** (`+1.58` vs M0, `+0.64` vs R1, `truck` bật +2.89 vs R1) |
| 2026-12-12 | 3 | R3_mix70_4k | R2 `R2_mix70_4k` | 4000 | 1000 `D_base` + 3000 R1&R2 | **73.66** | **49.89** | **73.93** | **83.63** | **68.62** | **60.28** | **64.13** | 0.58 | Học | Colab A100, 15 epochs, `lr0=0.00025`, tích lũy 8.000 ảnh (tổng 10.000 ảnh đào mới); Champion #1 trên cả `D_dev` (74.86%) & `D_test` (73.66%, `+1.81` vs M0) |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| 2026-12-12 | Chốt Winner Vòng 1 = `E2_hard100` | Cao nhất Vòng 1 trên `mAP@50 all` (`72.79%`, `+0.94` vs Baseline, `+0.63` vs `E1_random`, `p=0.000`) và `test_hard` (`73.32%`, `+1.33` vs Baseline). Tuy nhiên `AP50 truck` tụt nhẹ `-0.70` (`61.57 → 60.87`) do không có replay ảnh dễ. |
| 2026-12-12 | Vòng 2 chạy `R2_mix70_4k` từ `E2_hard100` (4.000 ảnh khó mới + 1.000 replay R1 + 1.000 `D_base`) | Re-mine trên 18.000 ảnh còn lại của `D_pool`, kết hợp replay chống quên giúp bứt phá cả 5 class (`mAP50=73.43%`, `+0.64` vs R1, `p=0.000`), cứu hẳn `truck` (`60.87 → 63.76`, `+2.89`), đồng thời đạt **PASS** cả 3 cổng Plasticity-Stability Release Gate (`test_normal = 83.68%`, `+0.49` vs R1). |
| 2026-12-12 | Vòng 3 chạy tiếp `R3_mix70_4k` từ `R2_mix70_4k` (4.000 mới + 3.000 replay R1&R2 + 1.000 `D_base`) | Đạt đỉnh hiệu năng (`mAP50=73.66%`, `mAP=49.89%`, `night=68.62%`, `test_hard=73.93%`), có ý nghĩa thống kê so với R2 (`+0.23 [+0.05, +0.37], p=0.006`). Nhận thấy hiệu suất tăng biên đã thu hẹp (`+0.94 → +0.64 → +0.23`) và `test_normal` đi ngang (`83.68 → 83.63`, `-0.0501`, `p=0.730`, không có ý nghĩa thống kê; `mAP@50:95 test_normal` vẫn tăng `55.10 → 55.24`) ⇒ dừng vòng lặp Active Learning sau Vòng 3 (chạm vùng bão hòa dữ liệu cho `YOLO26m @ 960px`). |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| 2026-12-12 | `significance.slices` & `evaluate.py` | `[all, test_hard]` → `[all, test_hard, test_normal]` | Bổ sung slice `test_normal` (`~test_hard`, 2.864 ảnh) để kiểm chứng chống quên (Stability Gate) bên cạnh hiệu năng ca khó (Plasticity). |
| 2026-12-12 | `rounds.2` & `experiments.R2_mix70_4k` | 2.000 ảnh, `lr0=0.0008`, 25 ep → `n_new=4000, n_easy=1000, replay_prev_rounds=0.5`, `lr0=0.0004`, 20 ep | Mở rộng ngân sách đào mẫu khó Vòng 2 kết hợp cumulative replay 50% ảnh khó Vòng 1 + 1.000 ảnh `D_base` để vừa kéo trần `mAP@50` vừa tránh catastrophic forgetting. |
| 2026-12-12 | `rounds.3` & `experiments.R3_mix70_4k` | *(mới)* `n_new=4000, n_easy=1000, replay_prev_rounds=0.5`, `lr0=0.00025`, 15 ep, `close_mosaic=5` | Chạy vòng lặp thứ 3 với LR giảm tiếp để tinh chỉnh mịn gần điểm bão hòa `YOLO26m @ 960px`. |

## Ghi chú Mining, Validation Gate `D_dev` & ONNX Benchmark
- **Mining & TIDE Oracle (Baseline):** Phân tích TIDE trên 9.972 ảnh `D_test` cho thấy lỗi bỏ sót (`Miss / FN = 28.463` box) chiếm trần cải thiện lớn nhất (`+25.26` điểm `mAP@50`, `+31.12` điểm `mAP`), tiếp đến là nhầm class (`Cls = 2.064` box, `+8.80` điểm `mAP@50`) và báo nhầm nền (`Bkg = 13.059` box, `+3.86` điểm `mAP@50`).
- **Chống rò rỉ dữ liệu (`D_dev` Validation Gate, 2.000 ảnh):** Xếp hạng trên `D_dev` khớp tuyệt đối Top-1 & Top-2 với `D_test`: #1 `R3_mix70_4k` (`dev_mAP50=74.86%`, `test_mAP50=73.66%`, `top1_agree=True`), #2 `R2_mix70_4k` (`dev_mAP50=74.52%`, `test_mAP50=73.43%`), và 3 vị trí cuối (`E1_random`, `Baseline`, `E0_continue`) khớp hoàn toàn thứ tự.
- **Tốc độ suy luận triển khai (ONNX / A100, `R3_mix70_4k`, `imgsz=960`):** Trọng số `.pt = 44.05 MB`, `.onnx = 81.93 MB`; `Ultralytics E2E FP16 (1280x720) = 60.6 FPS (16.51 ms)` trên NVIDIA A100 (gấp 2× chuẩn thời gian thực ADAS 30 FPS); PyTorch FP32 `51.6 FPS`; ONNX Runtime CPU `3.2 FPS`.

## Kết quả kiểm định Bootstrap 95% CI (`mAP@50`, `n_boot=500`)
- **Vòng 1 (so với `baseline` và `E1_random`):**
  - `E2_hard100` vs `baseline`: `all` **`+0.94 [+0.65, +1.27] (p=0.000) ✔`** | `test_hard` **`+1.33 [+1.08, +1.66] (p=0.000) ✔`**
  - `E2_hard100` vs `E1_random`: `all` **`+0.63 [+0.35, +0.90] (p=0.000) ✔`** | `test_hard` **`+0.92 [+0.67, +1.22] (p=0.000) ✔`**
  - `E3_mix70` vs `E1_random`: `all` `+0.48 [+0.22, +0.71] (p=0.000) ✔` | `E4_mix50` vs `E1_random`: `+0.46 [+0.19, +0.73] (p=0.002) ✔` | `E5_uncertainty` vs `E1_random`: `+0.30 [+0.07, +0.52] (p=0.008) ✔`
  - `E0_continue` vs `baseline`: `-0.38 [-0.63, -0.21] (p=1.000)` (chứng minh chỉ train thêm không thêm dữ liệu bị overfit nhẹ).
- **Vòng 2 (`R2_mix70_4k`):**
  - vs `baseline`: `all` **`+1.58 [+1.33, +1.82] (p=0.000) ✔`** | `test_hard` **`+1.72 [+1.49, +2.01] (p=0.000) ✔`** | `test_normal` **`+1.36 [+1.06, +1.56] (p=0.000) ✔`**
  - vs `R1_E2_hard100`: `all` **`+0.64 [+0.39, +0.89] (p=0.000) ✔`** | `test_hard` **`+0.39 [+0.14, +0.62] (p=0.000) ✔`** | `test_normal` **`+0.49 [+0.33, +0.63] (p=0.000) ✔`**
- **Vòng 3 (`R3_mix70_4k`):**
  - vs `baseline`: `all` **`+1.81 [+1.57, +2.05] (p=0.000) ✔`** | `test_hard` **`+1.94 [+1.70, +2.23] (p=0.000) ✔`** | `test_normal` **`+1.31 [+1.04, +1.53] (p=0.000) ✔`**
  - vs `R2_R2_mix70_4k`: `all` **`+0.23 [+0.05, +0.37] (p=0.006) ✔`** | `test_hard` **`+0.22 [+0.03, +0.38] (p=0.010) ✔`** | `test_normal` `-0.05 [-0.15, +0.09] (p=0.730)` (không hồi quy có ý nghĩa thống kê).
