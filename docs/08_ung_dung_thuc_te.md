# 08 — Ứng dụng thực tế (dùng cho phần mở đầu/kết luận thuyết trình)

1. **Xe tự lái / ADAS — "data engine":** đội xe thu hàng triệu giờ video, không thể gán nhãn hết.
   Chỉ lấy đoạn model sai/không chắc → gán nhãn → train lại. Đây là đúng vòng lặp của dự án.
2. **Tiết kiệm chi phí gán nhãn:** box annotation đắt; chỉ gán nhãn ảnh khó giảm chi phí nhiều lần.
   Dự án đo trực tiếp: số ảnh mới cần nhãn (`n_new`) vs mức tăng mAP.
3. **MLOps / continual learning:** lỗi trên production → pipeline đào hard example → fine-tune,
   không train lại từ đầu. `run_round.py` chính là khung cho việc này.
4. **Camera giao thông / smart city:** model kém ban đêm, mưa → sửa có mục tiêu đúng điều kiện đó.
5. **Ngành khác:** phát hiện lỗi sản phẩm (lỗi hiếm), y tế, an ninh — mọi nơi có ca hiếm nhưng quan trọng.

## Thông điệp chốt cho slide
> "Với cùng ngân sách gán nhãn, chọn đúng ảnh model đang sai giúp model tiến bộ nhanh hơn chọn ngẫu nhiên —
> và quy trình này lặp lại được như một pipeline."
(Chỉ khẳng định sau khi có số liệu E1 vs E3.)
