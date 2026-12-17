import os
import numpy as np
import matplotlib.pyplot as plt

from lenet5.model import ModernLeNet5
from lenet5.data import ImagePreprocessor, DataLoader
from train_mnist import download_and_parse_mnist


def plot_conv1_filters(model: ModernLeNet5, output_dir: str = "./report_figures"):
    """1. Trực quan hóa 6 bộ lọc 5x5 của tầng Conv1 đã học được."""
    os.makedirs(output_dir, exist_ok=True)
    # W của Conv1 có kích thước (6, 1, 5, 5)
    W_conv1 = model.layers[0].params['W']

    fig, axes = plt.subplots(1, 6, figsize=(12, 2.5))
    fig.suptitle("6 Bộ lọc Tích chập (5x5 Filters) học được tại Tầng Conv1", fontsize=14, fontweight='bold')

    for i in range(6):
        ax = axes[i]
        kernel = W_conv1[i, 0]
        im = ax.imshow(kernel, cmap='coolwarm')
        ax.set_title(f"Filter #{i+1}")
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "conv1_filters.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu biểu đồ Bộ lọc Conv1 tại: '{save_path}'")


def plot_feature_maps(model: ModernLeNet5, sample_img: np.ndarray, label: int, output_dir: str = "./report_figures"):
    """2. Trực quan hóa Bản đồ đặc trưng (Feature Maps) qua Conv1+ReLU và Conv2+ReLU."""
    os.makedirs(output_dir, exist_ok=True)
    # sample_img có shape (1, 1, 28, 28)
    out_conv1 = model.layers[1].forward(model.layers[0].forward(sample_img))  # Sau Conv1 + ReLU: (1, 6, 28, 28)
    out_pool1 = model.layers[2].forward(out_conv1)                            # Sau Pool1: (1, 6, 14, 14)
    out_conv2 = model.layers[4].forward(model.layers[3].forward(out_pool1))   # Sau Conv2 + ReLU: (1, 16, 10, 10)

    fig = plt.figure(figsize=(13, 6))
    fig.suptitle(f"Bản đồ Đặc trưng (Feature Maps) của Chữ số '{label}' qua các Tầng Tích chập", fontsize=14, fontweight='bold')

    # Vẽ ảnh gốc và 6 kênh Conv1 ở hàng 1
    ax_orig = plt.subplot(3, 8, 1)
    ax_orig.imshow(sample_img[0, 0], cmap='gray')
    ax_orig.set_title("Đầu vào đã chuẩn hóa\n(28x28)", fontweight='bold')
    ax_orig.axis('off')

    for i in range(6):
        ax = plt.subplot(3, 8, i + 2)
        ax.imshow(out_conv1[0, i], cmap='viridis')
        ax.set_title(f"Conv1 - C{i+1}\n(28x28)", fontsize=9)
        ax.axis('off')

    # Vẽ 16 kênh Conv2 ở hàng 2 và hàng 3
    for i in range(16):
        ax = plt.subplot(3, 8, 9 + i)
        ax.imshow(out_conv2[0, i], cmap='magma')
        ax.set_title(f"Conv2 - C{i+1}\n(10x10)", fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, "feature_maps.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu biểu đồ Feature Maps tại: '{save_path}'")


def plot_misclassified_samples(
    model: ModernLeNet5,
    X_test_norm: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = "./report_figures"
):
    """3. Tìm và hiển thị 10 mẫu bị mô hình dự đoán sai với độ tự tin cao nhất."""
    os.makedirs(output_dir, exist_ok=True)
    test_loader = DataLoader(X_test_norm, y_test, batch_size=256, shuffle=False)

    all_probs = []
    for x_batch, _ in test_loader:
        logits = model.forward(x_batch)
        _, probs = model.criterion.forward(logits, np.zeros(x_batch.shape[0], dtype=int))
        all_probs.append(probs)

    probs_full = np.concatenate(all_probs, axis=0)
    preds = np.argmax(probs_full, axis=1)
    confidences = np.max(probs_full, axis=1)

    wrong_idx = np.where(preds != y_test)[0]
    # Sắp xếp các ca đoán sai theo độ tự tin giảm dần (những ca mô hình "tự tin đoán nhầm" nhất)
    sorted_wrong = wrong_idx[np.argsort(-confidences[wrong_idx])][:10]

    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    fig.suptitle(
        f"Các mẫu dự đoán sai có xác suất cao (Tổng số lỗi: {len(wrong_idx)}/{len(y_test):,} mẫu)",
        fontsize=14, fontweight='bold'
    )

    for ax in axes.ravel():
        ax.axis('off')

    for idx_plot, sample_idx in enumerate(sorted_wrong):
        ax = axes[idx_plot // 5, idx_plot % 5]
        ax.imshow(X_test_raw[sample_idx, 0], cmap='gray')
        true_lbl = y_test[sample_idx]
        pred_lbl = preds[sample_idx]
        conf = confidences[sample_idx] * 100
        ax.set_title(f"Thật: {true_lbl} | Đoán: {pred_lbl}\n(Tự tin: {conf:.1f}%)", color='#d62728', fontsize=10, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, "misclassified_samples.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu biểu đồ Phân tích lỗi tại: '{save_path}'")


def main():
    print("[*] Đang nạp dữ liệu và trọng số 'best_modern_lenet5.npz'...")
    X_full, y_full, X_test_raw, y_test = download_and_parse_mnist()
    X_train_raw, _, _, _ = ImagePreprocessor.train_val_split(X_full, y_full, val_ratio=0.1, seed=42)

    preprocessor = ImagePreprocessor().fit(X_train_raw)
    X_test_norm = preprocessor.transform(X_test_raw)

    model = ModernLeNet5(in_channels=1, num_classes=10)
    model.load_weights("best_modern_lenet5.npz")

    # 1. Vẽ 6 bộ lọc tầng Conv1
    plot_conv1_filters(model)

    # 2. Vẽ Feature Maps của mẫu đầu tiên trong tập Test
    plot_feature_maps(model, X_test_norm[0:1], int(y_test[0]))

    # 3. Vẽ Top 10 mẫu dự đoán sai trên tập Test
    plot_misclassified_samples(model, X_test_norm, X_test_raw, y_test)
    print("[+] Hoàn tất xuất 3 biểu đồ chuyên sâu!")


if __name__ == "__main__":
    main()