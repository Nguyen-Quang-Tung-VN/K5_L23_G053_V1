# 02 — Phân tích Edge Case (V1 — 5-class ADAS, 960px)

## 1. Thế nào là một edge case tốt cho bài toán ADAS 5-class?
`mAP@50` là **trung bình cộng AP@50 của 5 class ADAS** (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`), mỗi class nặng 1/5. Vì vậy edge case "đáng tiền" là điều kiện làm model **tụt điểm mạnh và chiếm tỷ lệ lớn** trên tập test.

| Nhóm giả thuyết | Vì sao nghi là edge case | Trong `configs/project.yaml` |
|---|---|---|
| Ban đêm (`night`) | Thiếu sáng, chói đèn pha, mất chi tiết người đi bộ / biển báo | `slices.night` |
| Mưa / tuyết (`rainy`, `snowy`) | Nước trên kính, phản xạ mặt đường, sương mờ | `slices.rain_snow` |
| Class hiếm: `bus`, `truck` | Ít mẫu hơn `car`, nhưng mỗi class chiếm 1/5 `mAP@50` | `rare_classes` → `slices.has_rare` |
| Nhiều vật nhỏ (`< 32×32 px`) | Người đi bộ, biển báo ở xa (`>= 16 px` sau ROI filter) | `slices.many_small` |
| Đông đúc (`>= 30` box) | Che khuất nặng, NMS dễ bỏ sót hoặc trùng box | `slices.crowded` |

**Lát cắt chính `D_test_hard`:** hợp `night ∪ rain_snow ∪ has_rare` — cố định bằng **metadata** trước khi train (không lọc theo lỗi model để tránh thiên vị hồi quy về trung bình).

## 2. Kết quả Baseline V1 (điền sau M2)
> Nguồn: `runs/baseline/eval/` (`yolo26m.pt`, `imgsz=960`, 50 epochs trên `D_base = 15.000`, `min_box_size = 16`, đánh giá trên `D_test`).

### Tổng quan
| mAP@50 (chính) | mAP@50:95 (phụ) | mAP@75 | APs | APm | APl | AR |
|---|---|---|---|---|---|---|
| | | | | | | |

### Theo lát cắt
| Lát cắt | Số ảnh | mAP@50 | mAP@50:95 |
|---|---|---|---|
| `all` | | | |
| `test_hard` | | | |
| `night` | | | |
| `rain_snow` | | | |
| `has_rare` | | | |
| `many_small` | | | |
| `crowded` | | | |

### Top-3 edge case (chốt sau M2 từ `edge_case_impact.csv`)
- [ ] Top-1:
- [ ] Top-2:
- [ ] Top-3:
