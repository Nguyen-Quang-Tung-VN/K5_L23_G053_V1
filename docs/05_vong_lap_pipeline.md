# 05 — Vòng lặp và chuẩn hoá pipeline

## Vòng lặp
```
          ┌───────────────────────────────────────────────────┐
          ▼                                                   │
 [M_r] ─► mine   : inference trên D_pool (bỏ ảnh đã dùng)     │
          ▼        ghép pred↔GT → hard_score + tag lát cắt    │
        build  : chọn top-K → trộn hard + easy theo config    │
          ▼                                                   │
        review : render top-200, kiểm tra nhãn nhiễu          │
          ▼                                                   │
        train  : fine-tune M_r → M_{r+1}                      │
          ▼                                                   │
        eval   : D_test + D_test_hard + từng class + impact   │
          ▼                                                   │
        winner : chọn cấu hình thắng theo winner_metric       │
          ▼                                                   │
        significance : khoảng tin cậy bootstrap cho Δ mAP     │
          ▼                                                   │
   mAP tăng ≥ 0.5 điểm và còn ngân sách/thời gian? ── có ─────┘
          │ không
          ▼
       Dừng, báo cáo
```
7 ngày → thực tế **2 vòng**: vòng 1 tìm cấu hình thắng, vòng 2 lặp lại cấu hình đó trên phần
pool còn lại (16k) từ model thắng → chứng minh vòng lặp còn cải thiện được.

## Chuẩn hoá thành pipeline: CÓ
Mọi bước có input/output rõ ràng → mỗi bước là một module, mọi tham số ở `configs/project.yaml`.

```bash
python run_round.py --round 1                          # chạy cả vòng
python run_round.py --round 1 --steps mine,build,review
python run_round.py --round 1 --steps train,eval --exp E2_hard100   # chia cho từng người
python run_round.py --round 1 --steps winner,significance
python run_round.py --round 2                          # tự khởi tạo từ model thắng vòng 1
```

## Cấu trúc đầu ra mỗi vòng
```
runs/
├── baseline/train/weights/best.pt
├── baseline/eval/{metrics.json, metrics_rows.csv, edge_case_impact.csv, error_breakdown.json, ...}
├── round_1/
│   ├── mining/{preds_pool.csv.gz, hard_scores.csv (hard_score + unc_score), gt_errors.csv.gz, mining_summary.json}
│   ├── mining/review/{0001_xxx.jpg..., review_sheet.csv}
│   ├── E1_random/{new_images.txt, train.txt, data.yaml, selection_summary.csv, train/, eval/}
│   ├── E0_continue/ E2_hard100/ E3_mix70/ E4_mix50/ E5_uncertainty/ ...
│   ├── significance/{bootstrap_ci.csv, bootstrap_ci.md}
│   └── winner.json
├── round_2/ ...
└── results.csv     ← tự gom từ mọi */eval/metrics_rows.csv (không ghi đè lẫn nhau khi chạy song song)
```

## Quy tắc tái lập
- Seed cố định (`seed: 42`) cho chia dữ liệu, chọn random, train.
- Mỗi vòng **chỉ đổi config**, không sửa code. Ghi thay đổi vào `docs/07_nhat_ky_thi_nghiem.md`.
- Ảnh đã dùng ở vòng trước (của cấu hình thắng) tự động bị loại khỏi pool ở vòng sau.
- Dữ liệu mới của đội xe (thực tế) chỉ cần thay D_pool → chạy lại `run_round.py`.
