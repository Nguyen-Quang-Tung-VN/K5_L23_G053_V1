# 11 — Quy trình làm việc nhóm

> Quy trình **kỹ thuật** (mine → build → review → train → eval → winner) nằm ở `docs/05_vong_lap_pipeline.md`.
> File này là quy trình **làm việc chung**: cái gì để ở đâu, sửa code thế nào, chạy Colab thế nào, nhịp mỗi ngày.

## 1. Cái gì nằm ở đâu
| Thứ | Ở đâu | Ai ghi |
|---|---|---|
| Code, config, docs | GitHub `Nguyen-Quang-Tung-VN/K5_L23_G053_V1` | Mọi người, qua Pull Request |
| Dữ liệu gốc BDD100K (zip) | Drive: thư mục `BDD100K` (chỉ đọc) | Không ai sửa |
| Dữ liệu đã chia `work.zip` | Drive [K5_L23_G053_V1_shared](https://drive.google.com/drive/folders/1-xaNP9FjkjPPGRXkCBAb42xu-cYbq3p8): `K5_L23_G053_V1_shared/data/` | P4, một lần (notebook 01, sau `verify_data`) |
| Model + kết quả (`runs/`) | Drive: `K5_L23_G053_V1_shared/runs/` | Pipeline tự ghi |
| Bảng tổng số liệu | `K5_L23_G053_V1_shared/runs/results.csv` | Tự gom sau mỗi lần eval |
| Nhật ký + quyết định | `docs/07_nhat_ky_thi_nghiem.md` | Người chạy thí nghiệm |
| Phân công + trạng thái | `docs/10_phan_cong_cong_viec.md` | Nhóm trưởng |
| Biểu đồ, slide | `K5_L23_G053_V1_shared/figures/`, `slides/` | P5 |

**Không bao giờ commit** dữ liệu, ảnh, `*.pt`, `runs/` lên GitHub (`.gitignore` đã chặn).

## 2. Git
```bash
git pull                                  # luôn pull trước khi làm
git checkout -b p3/tune-hard-score        # nhánh: <mã người>/<việc>
# ... sửa ...
git add -A && git commit -m "mine: normalize score by sqrt(n_gt)"
git push -u origin p3/tune-hard-score     # rồi mở Pull Request trên GitHub
```
- Chỉ sửa file mình sở hữu (`docs/10`). Sửa file người khác → nhắn họ trước.
- Đổi `configs/project.yaml` → PR riêng + ghi vào mục "Thay đổi config" trong `docs/07`.
- Trước khi mở PR: `python tests/smoke_test.py` phải pass.
- Nhóm trưởng duyệt + merge; PR đang chặn người khác được duyệt trước.
- Colab chỉ để **chạy**; sửa code trên máy mình hoặc trên GitHub, rồi `git pull` trong Colab (ô setup tự pull).

## 3. Một phiên Colab
1. Mở notebook **của vai mình** (Colab → File → Open notebook → GitHub → link repo):

   | Notebook | Ai | Runtime |
   |---|---|---|
   | `notebooks/00_download_bdd100k.ipynb` | P4 (chỉ khi thiếu nhãn `det_20`) | CPU |
   | `notebooks/01_prepare_and_verify_data.ipynb` | P4, một lần | CPU |
   | `notebooks/02_train_baseline.ipynb` | P2 | GPU |
   | `notebooks/03a_lead_mine_and_winner.ipynb` | Chỉ P4 — Tùng (`CONFIRM_LEAD`): mine, build, winner, vòng 2 | GPU |
   | `notebooks/03b_member_finetune.ipynb` | Mọi người — mỗi người một `EXP` (E0–E5) | GPU |
   | `notebooks/04_figures_and_demo.ipynb` | P5 | CPU |

   Ô đầu mỗi notebook ghi rõ người phụ trách, runtime, điều kiện, đầu ra, thời gian.
2. Chạy ô **Setup** (mount Drive, clone/pull code, cài thư viện, biến môi trường, kiểm tra GPU + ổ đĩa).
3. Chạy ô **giải nén `work.zip`** về `/content/work` — máy Colab mới mỗi phiên nên phiên nào cũng phải làm.
4. Chạy các ô theo việc của mình trong `docs/10`. Ô ghi dữ liệu chung có cờ chặn (`CONFIRM_LEAD`, `RETRAIN`,
   `OVERWRITE_WORK_ZIP`) — không đổi cờ của người khác.
5. Ngắt kết nối giữa chừng → chạy lại Setup + giải nén, rồi ô **Resume** (`--resume`).
6. Kết quả tự nằm trên Drive nhóm; ghi số chính vào `docs/07`.

## 4. Quy tắc thí nghiệm (không được phá)
- **Không bao giờ** đào hard example hoặc chỉnh tham số dựa trên D_test.
- Mọi thí nghiệm cùng `budget_k`, `imgsz`, `epochs`, `seed` — chỉ khác dữ liệu fine-tune.
- **E1_random là bắt buộc**; mọi biểu đồ có baseline và E1.
- Mỗi thí nghiệm chỉ đổi **một** thứ so với thí nghiệm nó so sánh.
- Số liệu trong slide lấy từ `results.csv`, không chép tay.

## 5. Nhịp mỗi ngày
| Giờ | Việc | Ai |
|---|---|---|
| 9:00 | Standup 15 phút: hôm qua / hôm nay / vướng gì → cập nhật bảng trạng thái `docs/10` | Cả nhóm |
| Trong ngày | Kẹt quá 30 phút → báo nhóm. Job GPU dài → báo giờ dự kiến xong | Mọi người |
| 21:00 | Sync: điền số liệu vào `docs/07`, đẩy PR trong ngày | Cả nhóm |
| Ngày 2 tối | Chốt edge case | P3 trình bày |
| Ngày 4, 14:00 | Chốt cấu hình thắng | P4 trình bày |
| Ngày 6, 12:00 | Đóng băng số liệu | Nhóm trưởng |
