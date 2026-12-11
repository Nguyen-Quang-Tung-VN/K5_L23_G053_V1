# 01 — Đề tài và mục tiêu

## Đề bài gốc
- **Hard Example Fine-Tuning** — only fine-tune using edge cases that the current model gets wrong.
- Original Topic: Model Training · Dataset: BDD100K · Task: Object Detection.
- Lĩnh vực: Computer Vision. "Edge case" do nhóm **tự định nghĩa**.

## Bối cảnh
| Mục | Giá trị |
|---|---|
| Chương trình | Build phase — chương trình thực tập |
| Thời gian | 7 ngày |
| Nhân lực | 5 người |
| Tài nguyên | Colab Pro (5 tài khoản → chạy song song) |
| Model | YOLO26 (Ultralytics), bản `s` — `m` nếu có A100 |
| Yêu cầu nộp | **Số liệu rõ ràng + demo chỉn chu** |

## Phân tích ngược: đề tài thực chất hỏi gì
Phải chứng minh 3 điều:
1. Có **baseline** và đo được nó sai ở đâu (theo class, điều kiện, kích thước).
2. Có cách **định nghĩa + lọc hard example tự động** (`hard_score`).
3. Fine-tune trên tập hard **tốt hơn / rẻ hơn** so với random cùng ngân sách và so với train toàn bộ.
   → Thí nghiệm đối chứng **E1_random** là bắt buộc.

## Câu hỏi nghiên cứu
- **RQ1:** Cùng K ảnh mới, hard-K có hơn random-K không (mAP tổng và mAP trên D_test_hard)?
- **RQ2:** 100% edge case hay trộn edge + easy? Tỷ lệ trộn nào tốt nhất?
- **RQ3:** Lặp vòng thứ 2 còn tăng không (diminishing returns)?
- **RQ4 (thực tế):** Nếu ảnh mới chưa có nhãn, chọn bằng độ bất định của model (E5) giữ được bao nhiêu phần cải thiện?
- Mọi câu trả lời kèm khoảng tin cậy 95% (paired bootstrap, `pipeline/significance.py`); so với cả E1_random và E0_continue.

## Tiêu chí thành công
- Hard-K (cấu hình tốt nhất) **> Random-K** trên D_test_hard, và **không thua** trên mAP tổng.
- Có bảng **edge case impact** giải thích tại sao chọn những edge case đó.
- Pipeline chạy lại 1 vòng bằng **1 lệnh** (`run_round.py`).
- Demo so sánh trực quan baseline vs model mới trên ảnh khó.

## Chỉ số
- Chính: **mAP@0.50** (`mAP50`, trung bình 5 class ADAS: `pedestrian`, `car`, `truck`, `bus`, `traffic sign`).
- Phụ: COCO `mAP@0.5:0.95` (`mAP`), `AP_small/medium/large`, AP từng class, `mAP50` & `mAP` trên từng lát cắt
  (night, rain_snow, has_rare, many_small, crowded, test_hard), số ảnh mới cần gán nhãn.
