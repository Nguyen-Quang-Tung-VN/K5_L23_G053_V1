# 06 — Kế hoạch 7 ngày và phân vai

> Bản tóm tắt. Bảng phân công chi tiết (tên, việc từng ngày, tiêu chí "xong khi", mốc) ở
> `docs/10_phan_cong_cong_viec.md`; quy trình Git/Drive/Colab ở `docs/11_quy_trinh_lam_viec_nhom.md`.

## Vai trò
| Người | Vai | Sở hữu file |
|---|---|---|
| P1 — Học | Dữ liệu (kiểm tra) | kiểm tra `split_summary.csv`, `data_selection_report.md`, nhãn nhiễu |
| P2 — Hưng | Train | `train_baseline.py`, `finetune.py`, quản lý Colab/compute |
| P3 — Thế Anh | Mining & phân tích | `matching.py`, `mine.py`, `review.py`, `edge_case_impact.csv` |
| P4 — Tùng (nhóm trưởng) | Chia dữ liệu + Thí nghiệm & đánh giá | `prepare_data.py`, `build_mix.py`, `evaluate.py`, `run_round.py`, `results.csv` |
| P5 — A Tuấn | Demo & báo cáo | `demo/app.py`, `scripts/make_figures.py`, slide |

## Lịch
| Ngày | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| 1 | Cùng P4 kiểm tra `data_selection_report.md` | Bắt đầu train baseline | Chạy `smoke_test`, đọc kỹ `mine.py` | `prepare_data` + báo cáo chọn dữ liệu, zip `work.zip` lên Drive; đọc `evaluate.py` | Dựng khung demo |
| 2 | Kiểm tra `split_summary` | Baseline xong → `evaluate --round 0` | Đọc `edge_case_impact`, chốt edge case (doc 02) | Mine + build vòng 1 | Biểu đồ phân tích baseline |
| 3 | Train **E0** + review top-200 nhãn nhiễu | Train **E1** | Train **E2** → **E5** | Train **E3** | Train **E4** |
| 4 | Cả nhóm: eval, `winner`, `significance` (CI 95%), chốt cấu hình | | | | |
| 5 | Vòng 2 (`run_round.py --round 2`) | | Phân tích lỗi vòng 2 | | Biểu đồ |
| 6 | Hoàn thiện demo + slide + báo cáo số liệu | | | | |
| 7 | Dự phòng, tập dượt thuyết trình | | | | |

## Mẹo Colab Pro
- Code + `runs/` để trên **Drive chung** (bền, cả nhóm thấy). Dữ liệu để **local** `/content/work`
  (Drive I/O chậm gấp nhiều lần). Đặt `WORK_DIR=/content/work`, `RUNS_DIR=/content/drive/MyDrive/K5_L23_G053_V1_shared/runs` (Drive nhóm: [K5_L23_G053_V1_shared](https://drive.google.com/drive/folders/1-xaNP9FjkjPPGRXkCBAb42xu-cYbq3p8)).
- P4 chạy `prepare_data` với `link_mode: copy` một lần → zip `data/work` → để trên Drive.
  Người khác chỉ cần copy + giải nén vào `/content/work` (cùng đường dẫn → file `data.yaml` dùng chung được).
- Colab ngắt kết nối: `python -m pipeline.train_baseline --resume` / `run_round.py ... --resume`.
- Baseline chạy A100 (`batch=16`, `imgsz=960`). Fine-tune Vòng 1 cố định đồng nhất `batch=8`, `chunk=16` trên cả T4 và L4.
- Notebook theo vai: `notebooks/01_prepare_and_verify_data.ipynb` (P4) → `02_train_baseline.ipynb` (P2)
  → `03a_lead_mine_and_winner.ipynb` (P4) → `03b_member_finetune.ipynb` (mọi người) → `04_figures_and_demo.ipynb` (P5). Bàn giao M1: `docs/handoff_p2_hung.md`.
