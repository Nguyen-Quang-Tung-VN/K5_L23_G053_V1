# 09 — Rủi ro và lưu ý

| Rủi ro | Hậu quả | Cách tránh |
|---|---|---|
| Đào hard example trên D_test | Rò rỉ dữ liệu, số liệu vô giá trị | Code chỉ đào trên `pool`. Không bao giờ đổi. |
| D_test_hard lọc theo lỗi baseline | Mọi model đều "tăng" (hồi quy về trung bình) | Lọc theo metadata (`test_hard_union`) |
| Không có E1_random | Không chứng minh được hard mining có tác dụng | E1 là bắt buộc |
| Không có E0_continue | Phần tăng có thể chỉ do train thêm epoch, không do dữ liệu | E0 chạy cùng siêu tham số |
| Chạy 1 seed, kết luận từ chênh 0,3–0,5 mAP | Kết luận sai do may rủi | `pipeline.significance`: chỉ kết luận khi CI 95% không chứa 0 |
| Tuyên bố "tiết kiệm nhãn" cho E2–E4 | Bị vặn: muốn biết ảnh khó phải có nhãn rồi | Nói rõ là chọn lọc dữ liệu đã có nhãn; E5 là bản không cần nhãn |
| Nhãn nhiễu trong tập hard | Fine-tune học nhãn sai | `review.py` + ghi tỷ lệ nhiễu; có thể loại ảnh nhãn sai |
| Catastrophic forgetting | mAP ban ngày tụt | Trộn ảnh dễ (E3/E4), lr thấp |
| `optimizer: auto` | Ultralytics bỏ qua lr0 → fine-tune lr quá cao | Đặt `SGD` rõ ràng |
| Khác imgsz/epoch giữa thí nghiệm | So sánh không công bằng | Mọi thứ trong config, chỉ đổi dữ liệu |
| Colab ngắt | Mất giờ train | `--resume`, `runs/` trên Drive |
| Ghi đè `results.csv` khi chạy song song | Mất số liệu | Mỗi eval ghi file riêng, `results.csv` tự gom |
| Box quá bé (< 16 px) | Nhiễu nhãn ở xa làm lệch đánh giá | Áp dụng ROI `min_box_size=16` đồng nhất train & val |
| Sương mù quá ít ảnh | Kết luận không đáng tin | Không dùng làm lát cắt chính |
| Hết thời gian | Thiếu demo | Ngày 6–7 chỉ làm demo/báo cáo, không thêm thí nghiệm |

## Kiểm tra trước khi báo cáo
- [ ] 4 bộ tách rời (prepare_data in ra kiểm tra giao nhau = 0)
- [ ] Mọi thí nghiệm cùng `budget_k`, imgsz, epoch, seed
- [ ] Có baseline, E0, E1 trong mọi biểu đồ
- [ ] Mọi câu "A tốt hơn B" có khoảng tin cậy từ `bootstrap_ci.md`
- [ ] Ghi tỷ lệ nhãn nhiễu
- [ ] Số liệu lấy từ `runs/results.csv`, không chép tay
