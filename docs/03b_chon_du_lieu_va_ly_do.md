# Báo cáo chọn và chia dữ liệu — BDD100K ADAS 5-class (V1)

> **Chưa chạy cho V1.** File này sẽ được sinh tự động và ghi đè khi chạy bước chuẩn bị dữ liệu (M1):
> ```bash
> python -m pipeline.prepare_data --export-doc
> ```
> Cấu hình V1 áp dụng:
> - **5 class ADAS:** `pedestrian`, `car`, `truck`, `bus`, `traffic sign` (`category_aliases: {person: pedestrian}`, `rare_classes: [bus, truck]`).
> - **ADAS ROI box filter:** `min_box_size: 16` px (áp dụng đồng nhất cho cả train và val).
> - **Chia 4 bộ phân tầng (`timeofday × weather`, `seed=42`):** `n_base: 15000`, `n_pool: 20000`, `n_dev: 2000`, `n_test: null` (toàn bộ BDD val).
