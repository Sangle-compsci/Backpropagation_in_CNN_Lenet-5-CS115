import os
import numpy as np
import matplotlib.pyplot as plt
from train_mnist import download_and_parse_mnist


def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray, output_dir: str = "./report_figures"):
    """Phân tích số lượng mẫu của từng chữ số (0-9) xem dữ liệu có bị lệch (imbalance) không."""
    os.makedirs(output_dir, exist_ok=True)
    classes = np.arange(10)
    train_counts = np.bincount(y_train, minlength=10)
    test_counts = np.bincount(y_test, minlength=10)

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35

    ax.bar(classes - width / 2, train_counts, width, label='Train (60,000)', color='#4C72B0')
    ax.bar(classes + width / 2, test_counts, width, label='Test (10,000)', color='#DD8452')

    ax.set_title('Phân phối Mẫu Dữ liệu theo Từng Chữ số (Class Distribution)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Chữ số (Nhãn)', fontsize=12)
    ax.set_ylabel('Số lượng ảnh', fontsize=12)
    ax.set_xticks(classes)
    ax.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_class_distribution.png"), dpi=300)
    plt.show()


def plot_mean_images(X_train: np.ndarray, y_train: np.ndarray, output_dir: str = "./report_figures"):
    """Tính toán và hiển thị bức ảnh 'trung bình' của mỗi chữ số."""
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.suptitle("Ảnh Trung Bình (Mean Image) của từng Chữ số từ Tập Train", fontsize=16, fontweight='bold')

    for i in range(10):
        images_of_i = X_train[y_train == i]
        mean_img = np.mean(images_of_i, axis=0).squeeze()

        plt.subplot(2, 5, i + 1)
        plt.imshow(mean_img, cmap='viridis')
        plt.title(f"Chữ số {i}\n({images_of_i.shape[0]} ảnh)")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_mean_images.png"), dpi=300)
    plt.show()


def plot_pixel_intensity_histogram(X_train: np.ndarray, output_dir: str = "./report_figures"):
    """Phân tích phân phối giá trị pixel để hiểu tại sao cần chuẩn hóa Z-score."""
    os.makedirs(output_dir, exist_ok=True)
    sample_pixels = X_train[:1000].flatten()

    plt.figure(figsize=(8, 5))
    plt.hist(sample_pixels, bins=50, color='purple', alpha=0.7)
    plt.title('Phân phối Giá trị Pixel (Pixel Intensity Histogram)', fontsize=14, fontweight='bold')
    plt.xlabel('Giá trị Pixel (Đã chia 255)', fontsize=12)
    plt.ylabel('Số pixel trong khoảng (thang log)', fontsize=12)
    plt.yscale('log')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_pixel_histogram.png"), dpi=300)
    plt.show()


def main():
    print("[*] Đang nạp dữ liệu MNIST để phân tích...")
    X_train, y_train, X_test, y_test = download_and_parse_mnist()
    print(f"[*] Nạp thành công! Kích thước Train: {X_train.shape}, Test: {X_test.shape}\n")

    print("1. Đang vẽ và lưu Biểu đồ Phân phối Nhãn (Class Distribution)...")
    plot_class_distribution(y_train, y_test)

    print("2. Đang tính toán và lưu Hình ảnh Trung bình (Mean Images)...")
    plot_mean_images(X_train, y_train)

    print("3. Đang vẽ và lưu Biểu đồ Phân phối Pixel (Pixel Intensity)...")
    plot_pixel_intensity_histogram(X_train)


if __name__ == "__main__":
    main()