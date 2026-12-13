# Web Demo Độc Lập — Live Image & Video Inference (`web_demo/`)

Thư mục này chứa bản Web Demo chạy trực tiếp model trên GPU cho ảnh & video `.mp4`, được **tách biệt 100%** để:
1. **Không xung đột Git / Code** với `demo/app.py` (Gradio trên `main`) hay `demo/streamlit_app.py` (trên nhánh `p1/round2-test-normal-demo` của Học) và không sửa bất kỳ file nào trong `pipeline/`, `scripts/`, `configs/`.
2. **Không xung đột Cổng (Port):** Mặc định chạy ở cổng `8502` (thay vì `8501`).
3. **Không ghi đè Google Drive:** Khi khởi chạy qua `notebooks/04b_live_web_demo.ipynb`, toàn bộ trọng số `best.pt` và file số liệu từ `K5_L23_G053_V1_shared/runs` được sao chép **chỉ đọc (Read-Only)** sang ổ SSD tạm `/content/work/web_demo_runs`.

## Cách chạy nhanh
- **Trên Google Colab GPU (Khuyên dùng khi thuyết trình):** Mở `notebooks/04b_live_web_demo.ipynb` → chạy **Ô 1 → Ô 2 → Ô 3** → mở link `https://....trycloudflare.com`.
- **Trên máy cá nhân:**
  ```powershell
  pip install -r requirements.txt -r web_demo/requirements.txt
  streamlit run web_demo/app.py --server.port 8502
  ```
