# 03 — Chia dữ liệu

## 4 bộ (+1 tập con)

| Bộ | Nguồn | Số ảnh | Vai trò |
|---|---|---|---|
| **D_base** | BDD train | 15.000 | Train baseline |
| **D_pool** | BDD train (tách rời) | 20.000 | Mỏ đào hard example |
| **D_dev** | BDD train (tách rời) | 2.000 | Early stopping, chọn siêu tham số |
| **D_test** | BDD val chính thức | 10.000 (toàn bộ) | Chấm điểm cuối — **không bao giờ đào trên tập này** |
| D_test_hard | Tập con D_test | ~50–60% | night ∪ rain_snow ∪ has_rare — lọc theo **metadata** |

Tổng ~42k ảnh (~2.5 GB). Số liệu thật sau khi chạy: `data/work/meta/data_selection_report.md`
(bản lưu trong repo: `docs/03b_chon_du_lieu_va_ly_do.md`, tạo bằng `prepare_data --export-doc`). Ba bộ đầu lấy **phân tầng theo timeofday × weather** để cùng phân phối
với BDD gốc. Code: `pipeline/prepare_data.py`. Kiểm tra: `data/work/meta/split_summary.csv` và
`python -m pipeline.verify_data` (số lượng, ảnh hỏng, nhãn YOLO, trùng ảnh, lưới `meta/sample_boxes_check.jpg`).

## Vì sao những con số này
- **D_base = 15k:** đủ để `yolo26m.pt` (`imgsz=960`) ra baseline tử tế nhưng **chưa bão hoà** → còn nhiều lỗi để đào.
  Train 50 epoch trên L4/A100 (`batch=16`; T4 `batch=8`) → xong trong ngày 1–2.
- **D_pool = 20k:** đào chỉ là inference → rẻ (vài phút). Pool ≈ **5× ngân sách K** thì "top khó nhất"
  mới thật sự sắc. Đủ lớn để có class hiếm (`bus`, `truck`). Còn 16k cho vòng 2.
- **K = 4.000** (20% pool), **cố định** giữa mọi thí nghiệm để so công bằng.
- **D_dev = 2k:** đủ ổn định cho early stopping, nhỏ để val mỗi epoch nhanh.
- **D_test = 10k:** chấm điểm chỉ là inference → dùng hết cho số liệu ổn định và so được với công bố.

## Các bộ ảnh hưởng nhau thế nào
- **D_base ↑** → baseline mạnh → ít lỗi trong pool → tập hard nhỏ, tỷ lệ nhãn nhiễu cao.
  **D_base quá nhỏ** → model sai khắp nơi → "hard" ≈ random → phương pháp không thắng được E1.
- **D_pool / K ↑** → tập chọn càng "khó thật".
- **Tách rời + cùng phân phối:** nếu không, phần cải thiện có thể chỉ do lệch phân phối.
- **D_test_hard lọc theo metadata, không theo lỗi baseline:** nếu lọc theo lỗi baseline thì model nào
  cũng "tăng" trên tập đó (hồi quy về trung bình) → số liệu bị thổi phồng.
- **Chi phí gán nhãn** chỉ tính ảnh mới từ pool (`n_new`). Ảnh dễ trộn thêm lấy lại từ D_base
  (đã có nhãn) → không tốn thêm. Đưa điểm này vào báo cáo.

## Lấy BDD100K
- Nhóm đã có sẵn trên Drive (thư mục `BDD100K`, link gửi qua nhóm chat). Đã đối chiếu từng byte với máy chủ BDD100K (Berkeley):

| File | Byte | Phiên bản | Dùng? |
|---|---|---|---|
| `bdd100k_images_100k.zip` | 5 669 071 832 | hiện hành | ✔ |
| `bdd100k_det_20_labels_trainval.zip` | ~53 MB | **Detection 2020 — mới nhất, BDD khuyên dùng** (bản ETH, chứa `det_train.json` + `det_val.json`) | ✔ — đang có trên Drive |
| `bdd100k_det_20_labels.zip` | 231 196 019 (~221 MB) | mirror Berkeley `dl.yf.io` — **đóng gói sai**: chứa ảnh `test/*.jpg`, không có nhãn | ✘ **không dùng** |
| `bdd100k_labels.zip` | 189 638 612 | nhãn 2018 (cũ) | chỉ dự phòng |
| `bdd100k_drivable_maps.zip` | 473 344 244 | — | không dùng |
> ⚠️ Chỉ `bdd100k_det_20_labels_trainval.zip` (~53 MB) là nhãn `det_20` hợp lệ. `bdd100k_det_20_labels.zip` (~221 MB) tải từ
> `dl.yf.io` trùng tên nhưng bên trong là ảnh `test/*.jpg`, **không có file `.json` nào** → không được dùng.
- Notebook 01 mở từng file `bdd100k_det_20_labels*.zip` và chỉ giải nén file **thật sự chứa** `det_train.json` + `det_val.json`;
  không có file nào hợp lệ → dừng với thông báo rõ. Giải nén ảnh + nhãn vào một thư mục rồi đặt `BDD_ROOT` = thư mục đó (notebook dùng `/content/raw`).
- `prepare_data` **tự tìm** ảnh (`images/100k/{train,val}` hoặc `100k/{train,val}` — cách `bdd100k_images_100k.zip` giải nén ra) và nhãn ở 1 trong 3 định dạng BDD:
  `det_20/det_{split}.json` · `bdd100k_labels_images_{split}.json` · `labels/100k/{split}/*.json` (mỗi ảnh 1 file).
  Lọc 5 class ADAS (`pedestrian`, `car`, `truck`, `bus`, `traffic sign`); tên cũ `person` tự đổi sang `pedestrian`. Áp dụng ADAS ROI filter `min_box_size: 16` px đồng nhất cho cả train và val.
- Nhãn tập test (20k) không công khai → dùng val làm test.
