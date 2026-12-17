# HƯỚNG DẪN CHI TIẾT DỰ ÁN — MÔN TOÁN CHO KHOA HỌC MÁY TÍNH (CS115)

- **Đề tài:** Thuật toán Lan truyền ngược (Backpropagation) trong Mạng Nơ-ron Tích chập (CNN) — Chứng minh Toán học, Cài đặt Modern LeNet-5 thuần NumPy và Thực nghiệm trên MNIST.
- **Báo cáo / Slide trình bày chính:** [`slide/CS115 Backpropagation trong CNN ver11.pdf`](slide/CS115%20Backpropagation%20trong%20CNN%20ver11.pdf) (bản `.pptx` gốc đặt cùng thư mục `slide/`).
- **Tổng quan kỹ thuật (Tiếng Anh):** [`README.md`](README.md) | **Chứng minh Toán học (LaTeX/Markdown):** [`MATH_DERIVATION.md`](MATH_DERIVATION.md).

---

## 1. Cấu trúc thư mục nộp bài

| Đường dẫn | Vai trò trong đồ án |
|---|---|
| `slide/` | **Báo cáo chính của đồ án** (`CS115 Backpropagation trong CNN ver11.pdf` / `.pptx`, gồm 12 phần từ đặt vấn đề, chứng minh toán học từng tầng, thực thể hóa số liệu đến thực nghiệm MNIST). |
| `lenet5/` | **Mã nguồn lõi cài đặt thuần NumPy (không dùng PyTorch/TensorFlow/Autograd):** `im2col.py`, `layers.py`, `losses.py`, `optim.py`, `model.py`, `data.py`, `metrics.py`. |
| `tests/` | **Bộ kiểm thử tự động (56 test `pytest`) & Kiểm tra Gradient số học:** đối chiếu đạo hàm giải tích với sai phân trung tâm trên toàn bộ 11 nhóm tham số và đầu vào (`test_gradcheck.py`). |
| `report/evidence/` | **Bằng chứng kiểm chứng độc lập** của checkpoint `best_modern_lenet5.npz`: `results.json` (kèm mã băm SHA-256 của mã nguồn, dữ liệu, checkpoint), `gradient_check.txt`, `model_summary.txt`. |
| `report/scripts/verify_results.py` | Script tự động đánh giá lại checkpoint hiện có trên tập Validation/Test và chạy lại toàn bộ Gradient Checking. |
| `report_figures/` | 11 biểu đồ độ phân giải cao dùng trực tiếp trong báo cáo (EDA, đường cong huấn luyện, ma trận nhầm lẫn, 6 bộ lọc `Conv1`, bản đồ đặc trưng, top 10 mẫu dự đoán sai). |
| `best_modern_lenet5.npz` | Trọng số đã huấn luyện của mô hình Modern LeNet-5 (`61,706` tham số, đạt **98,67%** Test Accuracy trên 10.000 ảnh MNIST). |
| `train_mnist.py` | Script huấn luyện mô hình có kiểm soát `seed`, chống rò rỉ dữ liệu (Data Leakage) và lưu lịch sử vào thư mục riêng `runs/` (không ghi đè checkpoint gốc). |
| `analyze_data.py`, `view_matrix.py`, `visualize_extra.py` | Các script phân tích dữ liệu (EDA), in ma trận điểm ảnh 28×28 và trực quan hóa bộ lọc / feature maps / lỗi dự đoán. |
| `data/` | Bộ dữ liệu MNIST định dạng nhị phân nén (`.gz`), cho phép chạy kiểm chứng offline không cần tải lại từ Internet. |
| `documents/` | Thư mục lưu các tài liệu tham khảo và ghi chép nháp trong quá trình nghiên cứu (không phải báo cáo chính). |

---

## 2. Hướng dẫn chạy kiểm chứng nhanh (Khuyến nghị)

Môi trường kiểm chứng: **Python 3.11+**, chỉ cần `numpy`, `matplotlib`, và `pytest`.

### Bước 1: Cài đặt thư viện (nếu máy chưa có)
```bash
pip install -r requirements-dev.txt
```

### Bước 2: Chạy kiểm chứng đạo hàm giải tích (Numerical Gradient Checking)
Lệnh dưới đây in ra toàn bộ bước Forward/Backward của ví dụ số học (59 tham số, 32 đầu vào — khớp **Phần 9** trong báo cáo PDF) và kiểm tra sai số tương đối của **11/11 nhóm gradient** (`Conv1..FC3` và `Input.dX`):
```bash
python tests/test_gradcheck.py
```
- **Kết quả kỳ vọng:** Toàn bộ 11/11 nhóm đạt `PASS` với sai số tương đối từ `4.23e-10` đến `2.92e-08` (nhỏ hơn rất nhiều so với ngưỡng `1e-7`).

### Bước 3: Chạy toàn bộ bộ kiểm thử đơn vị (56 Unit Tests)
```bash
python -m pytest -v
```
- **Kết quả kỳ vọng:** `56 passed` (kiểm tra ổn định số học Log-Sum-Exp, tích chập có padding, cộng dồn gradient vùng chồng lấp MaxPool, quy ước subgradient ReLU tại 0, tính toàn vẹn checkpoint và tính tái lập khi huấn luyện).

### Bước 4: Tái kiểm chứng toàn bộ số liệu báo cáo từ checkpoint gốc
Lệnh này nạp `best_modern_lenet5.npz`, đánh giá lại trên đúng tập Validation (6.000 ảnh) và Test (10.000 ảnh), đồng thời chạy lại Gradient Checking và xuất kết quả ra một thư mục mới:
```bash
python report/scripts/verify_results.py --output-dir report/kiem-chung-lai
```
- **Kết quả kỳ vọng (khớp Bảng 12.1 trong báo cáo PDF):**
  - **Validation (6.000 mẫu):** Loss `0.0451`, Accuracy `98.70%` (`5.922` đúng / `78` sai), Top-3 `99.95%`, Macro-F1 `0.9870`.
  - **Test (10.000 mẫu):** Loss `0.0409`, Accuracy `98.67%` (`9.867` đúng / `133` sai), Top-3 `99.99%`, Macro-F1 `0.9866`.

### Bước 5 (Tùy chọn): Huấn luyện lại một mô hình mới hoàn toàn
```bash
# Chạy thử nhanh (smoke test 1 epoch trên tập con)
python train_mnist.py --epochs 1 --max-train 512 --max-val 128 --max-test 128 --no-plots

# Huấn luyện đầy đủ 5 epochs trên toàn bộ 54.000 ảnh Train (mất khoảng 2–3 phút trên CPU)
python train_mnist.py --epochs 5 --batch-size 64 --lr 0.001 --seed 42
```
Mọi kết quả huấn luyện mới đều được lưu vào thư mục mới trong `runs/`, bảo toàn nguyên vẹn `best_modern_lenet5.npz` và `report_figures/`.

---

## 3. Ánh xạ nhanh giữa Báo cáo PDF và Mã nguồn

| Phần trong báo cáo PDF | Tệp mã nguồn tương ứng |
|---|---|
| Phần 1–3: Bài toán nhận dạng ảnh, EDA, kiến trúc CNN | `view_matrix.py`, `analyze_data.py`, `lenet5/data.py` |
| Phần 4–8: Chứng minh toán học Forward/Backward & Gradient Checking | `lenet5/im2col.py`, `lenet5/layers.py`, `lenet5/losses.py` |
| Phần 9: Thực thể hóa số liệu tường minh (59 tham số, 32 đầu vào) | `tests/test_gradcheck.py` |
| Phần 10: Từ công thức đến mã NumPy (`im2col`, `col2im`, `Adam`) | `lenet5/im2col.py`, `lenet5/layers.py`, `lenet5/optim.py` |
| Phần 11: Modern LeNet-5 (`61,706` tham số) & Quy trình huấn luyện | `lenet5/model.py`, `train_mnist.py` |
| Phần 12: Kết quả thực nghiệm, Confusion Matrix, Filters, Feature Maps | `lenet5/metrics.py`, `visualize_extra.py`, `report/evidence/results.json` |

---

## 4. Ghi chú minh bạch học thuật
1. **Đoạn mã minh họa trên slide:** Một số đoạn mã trong Phần 10 của slide được lược giản phần kiểm tra ngoại lệ (input validation) và khởi tạo lười (Lazy Init) để dễ đọc khi thuyết trình; mã nguồn đầy đủ và chặt chẽ hơn nằm trong thư mục `lenet5/`.
2. **Đường cong huấn luyện (`report_figures/training_curves.png`):** Biểu đồ này được xuất trực tiếp từ phiên huấn luyện tạo ra checkpoint gốc `best_modern_lenet5.npz`; toàn bộ các chỉ số đánh giá Validation/Test trong báo cáo đều được tái kiểm chứng độc lập trên chính checkpoint này (xem `report/evidence/results.json`).
