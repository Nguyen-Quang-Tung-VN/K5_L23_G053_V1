# Hard Example Fine-Tuning — BDD100K ADAS (5-class) — Object Detection

> **Đề tài:** Chỉ fine-tune trên các edge case mà model hiện tại làm sai (5 class ADAS cốt lõi: `pedestrian`, `car`, `truck`, `bus`, `traffic sign`).
> **Chủ đề gốc:** Model Training · **Dataset:** BDD100K (5-class ADAS + ROI `min_box_size=16`) · **Task:** Object Detection · **Chỉ số chính:** `mAP@50` (phụ: `mAP@50:95`)
> **Bối cảnh:** Build phase chương trình thực tập — 7 ngày — nhóm 5 người — Colab Pro — YOLO26 (`yolo26m.pt`, `imgsz=960`).

**Câu hỏi nghiên cứu:** Với cùng ngân sách K ảnh mới, fine-tune trên *ảnh model làm sai* có tốt hơn
fine-tune trên *ảnh chọn ngẫu nhiên* không? Nên dùng 100% edge case hay trộn với ảnh dễ?

## Bắt đầu ở đây
| Bạn là | Đọc |
|---|---|
| Nhóm trưởng | [docs/00_nhom_truong_chuan_bi.md](docs/00_nhom_truong_chuan_bi.md) — việc cần làm trước ngày 1 |
| Mọi thành viên | [docs/10_phan_cong_cong_viec.md](docs/10_phan_cong_cong_viec.md) — **bảng phân công**, việc từng ngày |
| Mọi thành viên | [docs/11_quy_trinh_lam_viec_nhom.md](docs/11_quy_trinh_lam_viec_nhom.md) — **quy trình làm việc**: Git, Drive, Colab, nhịp ngày |
| Hiểu phương pháp | [docs/05_vong_lap_pipeline.md](docs/05_vong_lap_pipeline.md) — quy trình kỹ thuật (vòng lặp) |
| P2 — sau mốc M1 | [docs/handoff_p2_hung.md](docs/handoff_p2_hung.md) — từng bước train baseline |

### Notebook Colab (mỗi vai một notebook, không ghi đè kết quả của nhau)
| Notebook | Người chạy | Runtime | Việc |
|---|---|---|---|
| [00_download_bdd100k.ipynb](notebooks/00_download_bdd100k.ipynb) | P4 Tùng (chỉ khi thiếu nhãn `det_20`) | CPU | Tải nhãn Detection 2020 về Drive |
| [01_prepare_and_verify_data.ipynb](notebooks/01_prepare_and_verify_data.ipynb) | P4 Tùng, một lần | CPU | Chia dữ liệu → `verify_data` → `work.zip` (M1) |
| [02_train_baseline.ipynb](notebooks/02_train_baseline.ipynb) | P2 Hưng | GPU | Train + eval baseline (M2) |
| [03a_lead_mine_and_winner.ipynb](notebooks/03a_lead_mine_and_winner.ipynb) | Chỉ P4 (Tùng) | GPU | Đào (mine/build/review), chọn winner, vòng 2 |
| [03b_member_finetune.ipynb](notebooks/03b_member_finetune.ipynb) | Mọi người (P1–P5) | GPU | Fine-tune & đánh giá thí nghiệm E0–E5 |
| [04_figures_and_demo.ipynb](notebooks/04_figures_and_demo.ipynb) | P5 A Tuấn | CPU | Biểu đồ + demo |

Dữ liệu gốc BDD100K: thư mục Drive `BDD100K` (link gửi qua nhóm chat, không để trong repo). Kết quả chung: thư mục Drive [K5_L23_G053_V1_shared](https://drive.google.com/drive/folders/1-xaNP9FjkjPPGRXkCBAb42xu-cYbq3p8) (`/content/drive/MyDrive/K5_L23_G053_V1_shared`).

> **Quy tắc GPU (`imgsz=960`):** Baseline trên A100 → `batch=16`; Fine-tune & Eval đồng nhất cho cả T4 và L4 → `batch=8`, `chunk=16`.

## Cấu trúc thư mục

```
K5_L23_G053_V1/
├── README.md                  ← bạn đang đọc
├── requirements.txt
├── configs/
│   └── project.yaml           ← cấu hình DUY NHẤT (split, mining, fine-tune, thí nghiệm, vòng)
├── docs/                      ← toàn bộ thông tin dự án
│   ├── 00_nhom_truong_chuan_bi.md
│   ├── 01_de_tai_va_muc_tieu.md
│   ├── 02_edge_cases.md
│   ├── 03_chia_du_lieu.md
│   ├── 04_phuong_phap_finetune.md
│   ├── 05_vong_lap_pipeline.md
│   ├── 06_ke_hoach_7_ngay.md
│   ├── 07_nhat_ky_thi_nghiem.md   ← ghi kết quả mỗi ngày
│   ├── 08_ung_dung_thuc_te.md
│   ├── 09_rui_ro_va_luu_y.md
│   ├── 10_phan_cong_cong_viec.md
│   └── 11_quy_trinh_lam_viec_nhom.md
├── pipeline/                  ← code lõi, mỗi file = 1 bước
│   ├── common.py              (config, đường dẫn, predict, lát cắt, gom kết quả)
│   ├── prepare_data.py        (BDD JSON → YOLO, chia 4 bộ phân tầng, metadata)
│   ├── verify_data.py         (kiểm tra đầu ra bước 1: số lượng, ảnh hỏng, nhãn YOLO, trùng ảnh, lưới ảnh mẫu)
│   ├── train_baseline.py      (train YOLO26 trên D_base)
│   ├── matching.py            (ghép pred↔GT: TP / FN / FP / nhầm class / box lệch)
│   ├── mine.py                (đào hard example → hard_scores.csv)
│   ├── build_mix.py           (tạo tập fine-tune cho từng thí nghiệm E0..E5)
│   ├── review.py              (render ảnh top-hard để kiểm tra nhãn nhiễu)
│   ├── finetune.py            (fine-tune từ model trước)
│   ├── evaluate.py            (COCO mAP tổng + theo lát cắt + theo class + edge-case impact)
│   └── significance.py        (paired bootstrap: khoảng tin cậy 95% cho chênh lệch mAP)
├── run_round.py               ← 1 lệnh = 1 vòng: mine → build → review → train → eval → winner → significance
├── scripts/
│   └── make_figures.py        (biểu đồ cho báo cáo/slide)
├── demo/
│   └── app.py                 (Gradio: so sánh baseline vs fine-tuned, bảng kết quả, ảnh hard)
├── notebooks/
│   ├── 00_download_bdd100k.ipynb        (P4, CPU: tải nhãn det_20 khi thiếu)
│   ├── 01_prepare_and_verify_data.ipynb (P4, CPU: chia dữ liệu + verify → work.zip)
│   ├── 02_train_baseline.ipynb          (P2, GPU: baseline + edge case)
│   ├── 03a_lead_mine_and_winner.ipynb   (chỉ P4, GPU: mine, build, winner, vòng 2)
│   ├── 03b_member_finetune.ipynb        (mọi người, GPU: fine-tune E0–E5)
│   └── 04_figures_and_demo.ipynb        (P5: biểu đồ + demo)
├── tests/
│   ├── make_synthetic_bdd.py  (tạo BDD giả nhỏ để thử pipeline không cần GPU)
│   └── smoke_test.py          (kiểm tra toàn pipeline trên dữ liệu giả)
├── data/                      (không commit) raw/ = BDD100K gốc, work/ = dataset YOLO đã chia
├── runs/                      (không commit) baseline/, round_1/, round_2/, results.csv
└── reports/figures/           (biểu đồ xuất ra)
```

## Chạy nhanh

```bash
pip install -r requirements.txt

# 0. Kiểm tra pipeline trên dữ liệu giả (không cần GPU, ~1 phút)
python tests/smoke_test.py

# 1. Chuẩn bị dữ liệu (đặt BDD100K vào data/raw/bdd100k hoặc đặt biến BDD_ROOT)
python -m pipeline.prepare_data
python -m pipeline.verify_data      # phải in VERIFY PASSED trước khi bàn giao work.zip

# 2. Baseline + phân tích edge case
python -m pipeline.train_baseline
python -m pipeline.evaluate --weights runs/baseline/train/weights/best.pt --round 0 --exp baseline

# 3. Vòng 1 (có thể chia --exp cho 5 tài khoản Colab chạy song song)
python run_round.py --round 1 --steps mine,build,review
python run_round.py --round 1 --steps train,eval --exp E3_mix70
python run_round.py --round 1 --steps winner,significance   # chọn winner + khoảng tin cậy

# 4. Vòng 2: khởi tạo từ model thắng vòng 1, đào tiếp trên phần pool còn lại
python run_round.py --round 2

# 5. Biểu đồ + demo
python scripts/make_figures.py
python demo/app.py
```

## Kết quả đầu ra chính

| File | Nội dung |
|---|---|
| `data/work/meta/split_summary.csv` | Phân phối 4 bộ dữ liệu (chứng minh chia phân tầng) |
| `data/work/meta/data_selection_report.md` | Báo cáo chọn/chia dữ liệu + lý do, số liệu thật (`--export-doc` → `docs/03b_chon_du_lieu_va_ly_do.md`) |
| `runs/baseline/eval/edge_case_impact.csv` | **Edge case nào ăn điểm nhiều nhất** |
| `runs/round_r/mining/hard_scores.csv` | Điểm khó từng ảnh trong pool |
| `runs/round_r/<exp>/selection_summary.csv` | Thành phần tập được chọn so với pool |
| `runs/results.csv` | Bảng tổng mọi thí nghiệm × mọi lát cắt × mọi class |
| `runs/round_r/significance/bootstrap_ci.md` | Chênh lệch `mAP@50` có ý nghĩa không (CI 95%, so với E1/E0/baseline) |
| `reports/figures/*.png` | Biểu đồ cho slide |

Đọc `docs/` theo thứ tự 01 → 09 để nắm toàn bộ dự án.
