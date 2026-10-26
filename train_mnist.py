import time
import urllib.request
import gzip
import os
import numpy as np

from lenet5.model import ModernLeNet5
from lenet5.optim import Adam
from lenet5.data import ImagePreprocessor, DataLoader
from lenet5.metrics import evaluate_model, format_classification_report


def download_and_parse_mnist(data_dir: str = "./data"):
    """Tải bộ dữ liệu MNIST gốc từ Google Storage (Mirror ổn định nhất)."""
    os.makedirs(data_dir, exist_ok=True)
    # Đổi sang link của Google Storage
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_lbl": "t10k-labels-idx1-ubyte.gz"
    }

    paths = {}
    for key, filename in files.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"[*] Đang tải {filename}...")
            # Thêm header User-Agent để tránh bị server chặn (lỗi 403 Forbidden)
            req = urllib.request.Request(
                base_url + filename,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
                out_file.write(response.read())
        paths[key] = filepath

    with gzip.open(paths["train_img"], 'rb') as f:
        X_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28).astype(np.float64) / 255.0
    with gzip.open(paths["train_lbl"], 'rb') as f:
        y_train = np.frombuffer(f.read(), np.uint8, offset=8)
    with gzip.open(paths["test_img"], 'rb') as f:
        X_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28).astype(np.float64) / 255.0
    with gzip.open(paths["test_lbl"], 'rb') as f:
        y_test = np.frombuffer(f.read(), np.uint8, offset=8)

    return X_train, y_train, X_test, y_test


def main():
    # =========================================================================
    # BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU (DATA PREPROCESSING)
    # =========================================================================
    print("1. Đang nạp và tiền xử lý dữ liệu...")
    X_full, y_full, X_test_raw, y_test = download_and_parse_mnist()

    # Chia 60,000 mẫu ban đầu thành: 54,000 Train và 6,000 Validation
    X_train_raw, y_train, X_val_raw, y_val = ImagePreprocessor.train_val_split(
        X_full, y_full, val_ratio=0.1, seed=42
    )

    # Chuẩn hóa Z-Score (Chỉ fit trên tập Train để tránh Data Leakage)
    preprocessor = ImagePreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

    print(f"   - Thống kê tập Train: Mean = {preprocessor.mean.item():.4f}, Std = {preprocessor.std.item():.4f}")
    print(f"   - Kích thước Tensor : Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

    # Khởi tạo DataLoader
    train_loader = DataLoader(X_train, y_train, batch_size=64, shuffle=True, augment_shift=1)
    val_loader = DataLoader(X_val, y_val, batch_size=256, shuffle=False)
    test_loader = DataLoader(X_test, y_test, batch_size=256, shuffle=False)

    # =========================================================================
    # BƯỚC 2: KHỞI TẠO MÔ HÌNH & HUẤN LUYỆN (TRAINING & VALIDATION)
    # =========================================================================
    model = ModernLeNet5(in_channels=1, num_classes=10)
    optimizer = Adam(model.layers, lr=0.001)

    epochs = 5
    best_val_f1 = 0.0
    best_weights_path = "best_modern_lenet5.npz"

    print("\n2. Bắt đầu quá trình huấn luyện...")
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        train_loss = 0.0
        train_correct = 0
        total_train = 0

        for batch_idx, (x_batch, y_batch) in enumerate(train_loader, start=1):
            loss, probs = model.compute_loss_and_backward(x_batch, y_batch)
            optimizer.step()

            batch_size = x_batch.shape[0]
            train_loss += loss * batch_size
            train_correct += np.sum(np.argmax(probs, axis=1) == y_batch)
            total_train += batch_size

            if batch_idx % 200 == 0:
                print(f"   [Epoch {epoch}/{epochs} - Batch {batch_idx}/{len(train_loader)}] "
                      f"Mini-batch Loss: {loss:.4f}")

        avg_train_loss = train_loss / total_train
        train_acc = (train_correct / total_train) * 100

        # Đánh giá trên tập Validation cuối mỗi Epoch
        val_loss, val_metrics, _ = evaluate_model(model, val_loader, num_classes=10)
        elapsed = time.time() - start_time

        print(f"==> Epoch {epoch} ({elapsed:.1f}s) | "
              f"Train Loss: {avg_train_loss:.4f} (Acc: {train_acc:.2f}%) | "
              f"Val Loss: {val_loss:.4f} (Acc: {val_metrics['accuracy']*100:.2f}%, "
              f"Macro-F1: {val_metrics['macro_f1']:.4f})")

        # Lưu Checkpoint nếu đạt Macro-F1 tốt nhất trên tập Validation
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            model.save_weights(best_weights_path)
            print(f"    [+] Đã lưu Best Checkpoint mới (Val Macro-F1 = {best_val_f1:.4f})")

    # =========================================================================
    # BƯỚC 3: ĐÁNH GIÁ TOÀN DIỆN TRÊN TẬP TEST (FINAL EVALUATION)
    # =========================================================================
    print("\n3. Nạp lại trọng số tốt nhất và đánh giá trên toàn bộ 10,000 mẫu Test...")
    model.load_weights(best_weights_path)
    test_loss, test_metrics, test_cm = evaluate_model(model, test_loader, num_classes=10)

    print(f"\n[+] Test Cross-Entropy Loss : {test_loss:.4f}")
    print(f"[+] Test Top-1 Accuracy     : {test_metrics['accuracy']*100:.2f}%")
    print(f"[+] Test Top-3 Accuracy     : {test_metrics['top3_accuracy']*100:.2f}%")
    print("\n[+] BẢNG PHÂN TÍCH CHI TIẾT TỪNG LỚP (CLASSIFICATION REPORT):")
    print(format_classification_report(test_metrics, class_names=[f"Digit {i}" for i in range(10)]))

    print("\n[+] MA TRẬN NHẦM LẪN (CONFUSION MATRIX 10x10):")
    print(test_cm)


if __name__ == "__main__":
    main()