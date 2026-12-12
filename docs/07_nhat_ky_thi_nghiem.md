# 07 — Nhật ký thí nghiệm (V1 — 5-class ADAS, 960px)

> Ghi mỗi lần chạy. Chỉ số chính: `mAP@50` (phụ: `mAP@50:95`), lấy từ `runs/results.csv` (slice `all` và `test_hard`).
> Cấu hình V1: 5 class ADAS (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), `min_box_size=16`, `yolo26m.pt`, `imgsz=960` (baseline A100 `batch=16`; fine-tune/eval T4 & L4 đồng nhất `batch=8`, `chunk=16`).

## Bảng tổng
| Ngày | Vòng | Exp | Init | Ảnh mới | Ảnh dễ | mAP50 | mAP | mAP50 test_hard | mAP50 night | AP50 bus | AP50 truck | GPU giờ | Người chạy | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11/12/2026 | 0 | baseline | yolo26m.pt | 10000 | – | 71.85 | 48.21 | 71.98 | 66.52 | 58.31 | 61.57 | | Hưng | 50 epochs, `imgsz=960` |
| | 1 | E0_continue | baseline | 0 | 2000 | | | | | | | | Học | đối chứng, không thể thắng; 25 epochs |
| | 1 | E1_random | baseline | 2000 | 0 | | | | | | | | Hưng | 25 epochs, chọn ngẫu nhiên 2.000 ảnh |
| | 1 | E2_hard100 | baseline | 2000 | 0 | | | | | | | | Tùng | 100% hard, 25 epochs |
| | 1 | E3_mix70 | baseline | 1400 | 600 | | | | | | | | Tùng | 70:30 hard:easy, 25 epochs |
| | 1 | E4_mix50 | baseline | 1000 | 1000 | | | | | | | | A Tuấn | 50:50 hard:easy, 25 epochs |
| 12/12/2026 | 1 | E5_uncertainty | baseline | 1400 | 600 | 72.47 | 48.87 | 72.67 | 66.51 | 58.63 | 61.90 | 0.70 h | Thế Anh | Kaggle `yolo26m` 960px, 25ep (best ep 16, `dev_2k mAP50=74.25%`), label-free |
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
