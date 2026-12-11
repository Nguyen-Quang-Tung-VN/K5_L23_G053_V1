# Bàn giao M1 → P2 (Hưng): train baseline

> Dành cho **Hưng (P2 — Training & GPU)**. Bắt đầu ngay khi Tùng (P4) báo **M1 xong** trong nhóm chat.
> Notebook: `notebooks/02_train_baseline.ipynb`. Kết quả cần có: mốc **M2** (baseline đã eval + `edge_case_impact.csv`).

## 0. Chuẩn bị (5 phút, làm một lần)
- [ ] Mở thư mục Drive **[K5_L23_G053_V1_shared](https://drive.google.com/drive/folders/1-xaNP9FjkjPPGRXkCBAb42xu-cYbq3p8)** (Tùng chia sẻ) → *Sắp xếp → Thêm lối tắt* vào **Drive của tôi** (để ở gốc: `/content/drive/MyDrive/K5_L23_G053_V1_shared`).
- [ ] Kiểm tra trong `K5_L23_G053_V1_shared/data/` có **`work.zip`** (~4–5 GB), `data_selection_report.md`, `sample_boxes_check.jpg`.
      Chưa có → chưa phải M1, nhắn Tùng.
- [ ] Mở Colab → *File → Open notebook → GitHub* → dán link repo → chọn `notebooks/02_train_baseline.ipynb`.
- [ ] *Runtime → Change runtime type → GPU* (ưu tiên **A100**, rồi **L4**; T4 cũng chạy được nhưng chậm).

## 1. Quy tắc GPU và batch
| GPU | `batch` | Ghi chú |
|---|---|---|
| A100 (40/80 GB) | 32 | mặc định trong `configs/project.yaml` |
| L4 (24 GB) | 32 | |
| T4 (16 GB) | **8** | dự phòng nếu không có A100 (`imgsz=960`) |

- Báo lỗi `CUDA out of memory` → giảm một nấc (32 → 16 → 8), chạy lại mục 4. Lệnh tương đương:
  `python -m pipeline.train_baseline --batch 8`
- `--resume` **tự dùng lại batch của lần train dở** — không cần (và không được) truyền `--batch` khi resume.
- Đổi batch thì ghi vào `docs/07` mục "Thay đổi config" (batch ảnh hưởng nhẹ đến kết quả).

## 2. Chạy từng bước
| Bước | Ô trong notebook | Làm gì | Kiểm tra |
|---|---|---|---|
| 1 | **Setup** | Mount Drive, pull code, cài thư viện, kiểm tra GPU + ổ đĩa | In `Setup OK`, dòng `GPU :` đúng loại |
| 2 | **Mục 1** | Giải nén `work.zip` → `/content/work` | Thấy `base dev pool test` |
| 3 | **Mục 2** | Chọn batch theo GPU | `→ batch = 16` (A100, hoặc `8` nếu dùng T4 ở `imgsz=960`) |
| 4 | **Mục 3** (tuỳ chọn, ~5 phút) | Chạy thử 1 epoch trên 10% dữ liệu, ghi vào `runs/baseline/sanity_1ep/` | Không lỗi, loss giảm, có mAP |
| 5 | **Mục 4** | Train thật 50 epoch (`yolo26m.pt`, `imgsz=960`) | Log epoch chạy đều |
| 6 | **Theo dõi** (sau 2–3 epoch) | Đọc `results.csv`, ước lượng thời gian còn lại | Nhắn giờ dự kiến xong vào nhóm chat |

Gợi ý: dự kiến ~4–8 giờ tuỳ GPU (early stopping `patience: 15` có thể dừng sớm). Trong lúc chờ, **giữ tab Colab mở**;
Colab Pro vẫn có thể ngắt sau nhiều giờ.

## 3. Colab ngắt kết nối giữa chừng
1. Chạy lại **Setup** → **Mục 1** (máy Colab mới, phải giải nén lại).
2. **Không** chạy Mục 4 (ô này tự dừng khi thấy `last.pt` để tránh train lại từ đầu).
3. Chạy ô **Resume** (mục 5): `python -m pipeline.train_baseline --resume`.

Model nằm trên Drive nhóm (`runs/baseline/train/weights/last.pt`) nên ngắt kết nối không mất tiến độ đã lưu.

## 4. Sau khi train xong
- [ ] **Mục 6** — đánh giá trên D_test:
      `python -m pipeline.evaluate --weights <RUNS>/baseline/train/weights/best.pt --round 0 --exp baseline`
      (notebook điền sẵn đường dẫn). Xem 15 dòng đầu `edge_case_impact.csv`: edge case nào làm mất nhiều mAP nhất.
- [ ] **Mục 7** — notebook in sẵn dòng baseline → dán vào bảng tổng trong `docs/07_nhat_ky_thi_nghiem.md`
      (điền ngày, số GPU giờ) → commit qua Pull Request.
- [ ] Nhắn nhóm chat, tag **Thế Anh (P3)** và **Tùng (P4)**:
      > M2 xong: baseline mAP = …, mAP test_hard = …. `edge_case_impact.csv` ở `K5_L23_G053_V1_shared/runs/baseline/eval/`.
- [ ] Tick M2 trong `docs/10_phan_cong_cong_viec.md` (hoặc nhờ Tùng tick).

Sau M2: Thế Anh chốt edge case; Tùng chạy đào hard example (notebook 03, mục A1); Hưng chuẩn bị train **E1_random** (notebook 03, mục B).

## 5. Lỗi thường gặp
| Triệu chứng | Cách xử lý |
|---|---|
| `Chưa có .../work.zip` | M1 chưa xong hoặc chưa thêm lối tắt `K5_L23_G053_V1_shared` |
| `work.zip chưa qua verify_data` | Báo Tùng — dữ liệu chưa được kiểm tra, không train |
| `Notebook này cần GPU` | Runtime → Change runtime type → GPU |
| `CUDA out of memory` | Giảm batch (mục 1) |
| `Không đủ chỗ trống` | Runtime → Disconnect and delete runtime, chạy lại từ Setup |
| Mục 4 báo `Đã có last.pt` | Dùng ô Resume; muốn train lại từ đầu thật sự → hỏi Tùng trước, rồi xoá `runs/baseline/train` |
