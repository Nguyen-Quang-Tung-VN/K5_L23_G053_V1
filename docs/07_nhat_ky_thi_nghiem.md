# 07 — Nhật ký thí nghiệm (V1 — 5-class ADAS, 960px)

> Ghi mỗi lần chạy. Chỉ số chính: `mAP@50` (phụ: `mAP@50:95`), lấy từ `runs/results.csv` (slice `all` và `test_hard`).
> Cấu hình V1: 5 class ADAS (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), `min_box_size=16`, `yolo26m.pt`, `imgsz=960` (baseline A100 `batch=16`; fine-tune/eval T4 & L4 đồng nhất `batch=8`, `chunk=16`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP50 | mAP | mAP50 test_hard | mAP50 night | AP50 bus | AP50 truck | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | 0 | baseline | yolo26m.pt | 10000 | – | | | | | | | | Hưng | 50 epochs, `imgsz=960` |
| | 1 | E0_continue | baseline | 0 | 4000 | | | | | | | | Học | đối chứng, không thể thắng; 30 epochs |
| 2026-12-12 | 1 | E1_random | baseline | 2000 | 0 | 72.17 | 48.76 | 72.39 | 66.92 | 57.68 | 62.35 | 1.18 | A Tuấn | Kaggle T4, 25 epochs, chọn ngẫu nhiên 2.000 ảnh, GPU giờ chỉ tính huấn luyện (`71fd3b5`) |
| | 1 | E2_hard100 | baseline | 4000 | 0 | | | | | | | | Thế Anh | 100% hard, 30 epochs |
| 2026-12-12 | 1 | E3_mix70 | baseline | 1400 | 600 | 72.64 | 48.97 | 73.06 | 67.16 | 60.10 | 61.46 | 1.33 | Hưng | Colab T4, 25 epochs, batch=8, imgsz=960 (`71fd3b5`) |
| 2026-12-12 | 1 | E4_mix50 | baseline | 1000 | 1000 | 72.62 | 48.79 | 72.97 | 67.39 | 60.32 | 61.08 | 1.22 | Học | Colab T4, 25 epochs, batch=8, imgsz=960, 50:50 hard:easy, GPU giờ chỉ tính huấn luyện (`93e269e`) |
| | 1 | E5_uncertainty | baseline | 2800 | 1200 | | | | | | | | Tùng | label-free uncertainty, 30 epochs |
| 2026-12-12 | 2 | scen2_E1_random | round_1/E1_random | 2000 | 0 | 72.30 | 48.74 | 72.46 | 67.37 | 59.45 | 61.23 | 0.64 | A Tuấn | Kaggle T4, dừng sớm sau 11/25 epoch, tốt nhất ở epoch 1; GPU giờ chỉ tính huấn luyện (`9947223`) |
| | 2 | (winner) | round_1 winner | | | | | | | | | | | |

## Quyết định
| Ngày | Quyết định | Lý do / số liệu |
|---|---|---|
| | | |

## Thay đổi config
| Ngày | Khoá | Cũ → Mới | Lý do |
|---|---|---|---|
| | | | |

## Ghi chú Vòng 1 (Mining & Selection)
- (Cập nhật sau khi chạy `mine,build,review` vòng 1 và chấm mắt `review_sheet.csv`.)

## Kết quả kiểm định Bootstrap 95% CI (`mAP@50`, Vòng 1)
- (Cập nhật từ `runs/round_1/significance/bootstrap_ci.md`.)
