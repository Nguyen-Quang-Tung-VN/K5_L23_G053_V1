# 04 — Đào hard example và phương pháp fine-tune

## 1. Ghép prediction ↔ ground truth (`pipeline/matching.py`)
Với mỗi ảnh, prediction có `conf ≥ conf_thr (0.30)` được ghép tham lam theo conf giảm dần với GT
**cùng class** có IoU lớn nhất ≥ 0.5.

| Trạng thái | Ý nghĩa |
|---|---|
| `tp` | Đúng, IoU ≥ 0.75 |
| `tp_loose` | Đúng class nhưng box lệch (0.5 ≤ IoU < 0.75) |
| `fn` | GT bị bỏ sót |
| `fp_cls` | Pred trùng vị trí GT khác class → **nhầm class** |
| `fp_dup` | Pred trùng GT cùng class đã được ghép → trùng lặp |
| `fp_bg` | Pred ở nền, không có GT nào |

## 2. Điểm khó từng ảnh (`pipeline/mine.py`)
```
raw = fn_weight · Σ_fn w_c + fp_weight · Σ_(fp_bg, fp_dup) w_c
    + cls_conf_weight · Σ_fp_cls w_c + loc_weight · Σ_tp_loose w_c
hard_score = raw / sqrt(max(n_gt, 1))          # normalize: sqrt_gt
w_c = (1 / tần_suất_class_trong_D_base)^0.5,  chuẩn hoá mean = 1   # class hiếm nặng hơn
w_c = min(w_c, max_{c ∈ rare_classes} w_c), rồi chuẩn hoá lại       # class_weight_cap: rare
```
**Bẫy 1 — ảnh đông vật thể:** không chuẩn hoá thì tập hard toàn phố đông → `sqrt_gt`.
**Bẫy 2 — nhãn thiếu:** BDD có box thiếu nhãn → model đúng nhưng bị tính FP.
**Bẫy 3 — class mất cân bằng:** `car` chiếm đa số trong BDD100K, còn `bus` và `truck` hiếm hơn nhiều → `class_weight_cap: rare` giới hạn trọng số mỗi class không vượt quá class nặng nhất trong `rare_classes` (`bus`, `truck`).
→ `pipeline/review.py` render top-200, nhóm chia nhau xem, điền `review_sheet.csv`
(cột `label_issue`) để **ước lượng tỷ lệ nhãn nhiễu** — đưa con số vào báo cáo.

## 3. Hai phương pháp của nhóm
| | Phương pháp 1: 100% edge case | Phương pháp 2: trộn edge + easy |
|---|---|---|
| Dự đoán | Tăng mạnh trên D_test_hard, **tụt** trên ảnh ban ngày/dễ | Giữ mAP tổng, vẫn tăng trên edge case |
| Rủi ro | Catastrophic forgetting, lệch phân phối, khuếch đại nhãn nhiễu | Tăng ở edge case có thể ít hơn PP1 |
| Kết luận | Phải chứng minh bằng số — khả năng cao PP2 thắng | |

## 4. Ma trận thí nghiệm (cùng tổng 4.000 ảnh, cùng epoch, cùng seed)
| ID | Ảnh mới từ pool | Ảnh dễ (replay D_base) | Cần nhãn pool để chọn? | Mục đích |
|---|---|---|---|---|
| baseline | — | — | — | Mốc |
| **E0_continue** | 0 | 4.000 | — | **Đối chứng "chỉ train thêm"**: fine-tune thêm 30 epoch lr nhỏ có tự tăng điểm không? |
| **E1_random** | 4.000 random | 0 | không | **Đối chứng bắt buộc**: thêm dữ liệu nhưng không chọn lọc |
| E2_hard100 | 4.000 hard | 0 | **có** | Phương pháp 1 |
| E3_mix70 | 2.800 hard | 1.200 | **có** | Phương pháp 2 (70:30) |
| E4_mix50 | 2.000 hard | 2.000 | **có** | Ablation tỷ lệ trộn |
| **E5_uncertainty** | 2.800 bất định | 1.200 | **không** | Như E3 nhưng chọn ảnh **không cần nhãn** — bản dùng được ngoài thực tế |

Ghi chú công bằng: E3/E4 dùng **ít ảnh mới hơn** E1/E2 (2.8k, 2k) → nếu E3 vẫn thắng E1
thì đó là lợi thế kép: tốt hơn **và** rẻ nhãn hơn.

Đọc kết quả theo cặp (mỗi cặp trả lời một câu hỏi):
- **E1 − E0**: thêm dữ liệu mới (không chọn lọc) đáng bao nhiêu so với chỉ train lâu hơn?
- **E2/E3 − E1**: *chọn* ảnh khó có hơn chọn ngẫu nhiên không? (câu hỏi chính của đề tài)
- **E3 − E2**: có nên trộn ảnh dễ không?
- **E5 − E1** và **E5 / E3**: bỏ yêu cầu nhãn thì giữ lại được bao nhiêu % phần cải thiện?
- `E0_continue` có `control: true` → không bao giờ được chọn làm winner (nó không thêm dữ liệu).

### Vì sao cần E5 — giới hạn của "hard = model làm sai"
Muốn biết model *sai* thì phải có nhãn của ảnh đó. Vậy E2–E4 là **chọn lọc dữ liệu đã có nhãn**
(fine-tune rẻ hơn, nhanh hơn trên dữ liệu đã gán), **không** phải tiết kiệm chi phí gán nhãn.
Ngoài thực tế ảnh mới chưa có nhãn → phải chọn bằng tín hiệu không cần nhãn. E5 dùng:
```
unc_score = Σ_pred(conf ≥ 0.10) w_c · 4·conf·(1−conf)  /  sqrt(max(#pred conf ≥ 0.30, 1))
```
`4·c·(1−c)` lớn nhất khi conf = 0.5 (model phân vân). Tính từ `preds_pool.csv.gz` đã lưu sẵn,
không cần chạy thêm model. `mining_summary.json → spearman_unc_vs_hard` cho biết điểm không-nhãn
xếp hạng giống điểm có-nhãn đến đâu — một con số đáng đưa vào báo cáo.

## 4b. Chênh lệch có thật không? (`pipeline/significance.py`)
Chạy mỗi thí nghiệm 1 lần → chênh 0,5 mAP có thể chỉ là may rủi. Sau khi mọi thí nghiệm eval xong:
```bash
python run_round.py --round 1 --steps significance     # hoặc: python -m pipeline.significance --round 1
```
- **Paired bootstrap theo ảnh test:** lấy mẫu lại 10k ảnh D_test có hoàn lại (cùng một mẫu cho mọi model),
  tính lại `mAP@50` (`winner_metric: mAP50`, kèm `mAP@50:95`) → khoảng tin cậy 95% của Δ = metric(exp) − metric(ref), ref = E1_random, E0_continue, baseline.
- Dùng **đúng kết quả ghép của pycocotools** (evaluate 1 lần/model), chỉ tính lại phần tích luỹ → điểm ước lượng
  trùng khớp `results.csv` (smoke test kiểm tra sai số < 1e-6).
- Đầu ra: `runs/round_1/significance/bootstrap_ci.{csv,md}` + biểu đồ `06_bootstrap_ci.png`.
- **Quy tắc báo cáo:** chỉ nói "A tốt hơn B" khi khoảng tin cậy **không chứa 0** (cột ✔). Còn lại viết "chưa phân biệt được".
- Chạy CPU, không cần GPU. Thời gian tăng theo số model × số slice × `n_boot` (mặc định 500, 2 slice);
  chưa đo trên dữ liệu thật — nếu chậm dùng `--n-boot 200`.
- Giới hạn: bootstrap đo độ bất định do **tập test**, không đo do **seed khi train**. Nếu dư GPU, train lại
  cấu hình thắng và E1 với seed khác (thêm thí nghiệm mới trong config, ví dụ `E3_mix70_s2`, và sửa `seed`)
  để xem chênh lệch giữa 2 seed có nhỏ hơn chênh lệch giữa các cấu hình không.

## 5. Cấu hình fine-tune (`configs/project.yaml → finetune`)
- Khởi tạo từ `best.pt` của model trước. `optimizer: SGD` (đặt rõ, vì `auto` bỏ qua lr0).
- `lr0 = 0.001` (~1/10), `lrf = 0.1`, 30 epoch, warmup 1, mosaic bật, `close_mosaic: 3`.
- Ablation phụ (nếu dư thời gian): `freeze: 10` (freeze backbone).
- `imgsz: 960`, `batch: 8` (`eval.batch: 8`, `eval.chunk: 16`) cố định đồng nhất cho cả T4 và L4 để so sánh Vòng 1 công bằng.

## 6. Báo cáo cho mỗi thí nghiệm (`runs/results.csv`)
mAP50 (chính), mAP (phụ), AP_s/m/l, AP từng class × lát cắt (all, test_hard, night, rain_snow, has_rare,
many_small, crowded...), số ảnh mới phải gán nhãn.
