import os
import numpy as np
import matplotlib.pyplot as plt
from train_mnist import download_and_parse_mnist


def print_image_matrices(X_train: np.ndarray, y_train: np.ndarray, indices: list = [0, 1, 2]):
    """1. In ma trận điểm ảnh 28x28 (0 -> 255) của nhiều mẫu ra màn hình Console."""
    for idx in indices:
        img_matrix_int = (X_train[idx, 0] * 255).astype(int)
        label = y_train[idx]

        print(f"\n[+] Mẫu ảnh tại index = {idx} | Nhãn (Label) = {label} | Kích thước: {img_matrix_int.shape}")
        print("=" * 115)
        for row in img_matrix_int:
            row_str = " ".join([f"{val:3d}" if val > 0 else "  ." for val in row])
            print(row_str)
        print("=" * 115)


def plot_mnist_sample_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    samples_per_class: int = 5,
    output_dir: str = "./report_figures"
):
    """2. Hiển thị lưới các mẫu ảnh thực tế từ chữ số 0 đến 9 (50 mẫu)."""
    os.makedirs(output_dir, exist_ok=True)
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    fig, axes = plt.subplots(samples_per_class, 10, figsize=(12, 6.5), squeeze=False)
    fig.suptitle(
        "Một số Mẫu Ảnh Chữ số Viết tay Thực tế từ Tập Dữ liệu MNIST (28x28 pixels)",
        fontsize=14, fontweight='bold'
    )

    for digit in range(10):
        digit_indices = np.where(y_train == digit)[0][:samples_per_class]
        for row in range(samples_per_class):
            ax = axes[row, digit]
            ax.axis('off')
            if row == 0:
                ax.set_title(f"Số {digit}", fontsize=11, fontweight='bold')
            if row < len(digit_indices):
                img = X_train[digit_indices[row], 0]
                ax.imshow(img, cmap='gray')

    plt.tight_layout()
    save_path = os.path.join(output_dir, "mnist_data_samples.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu ảnh lưới mẫu dữ liệu tại: '{save_path}'")


def plot_image_and_matrix_side_by_side(
    X_train: np.ndarray,
    y_train: np.ndarray,
    index: int = 0,
    output_dir: str = "./report_figures"
):
    """3. Hiển thị bức ảnh gốc nằm cạnh ma trận điểm ảnh 28x28 [0..255] của chính nó."""
    os.makedirs(output_dir, exist_ok=True)
    img_matrix_int = (X_train[index, 0] * 255).astype(int)
    label = y_train[index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios': [1, 1.35]})
    fig.suptitle(
        f"Biểu diễn Dữ liệu Ảnh MNIST dưới dạng Ma trận Số 28x28 (Mẫu index = {index}, Nhãn = {label})",
        fontsize=14, fontweight='bold'
    )

    # Bên trái: Bức ảnh hiển thị bình thường
    ax1.imshow(img_matrix_int, cmap='gray')
    ax1.set_title(f"Ảnh gốc (Chữ số {label})", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Chiều rộng (28 pixels)")
    ax1.set_ylabel("Chiều cao (28 pixels)")

    # Bên phải: Ma trận số 28x28 (0 -> 255) đè lên từng ô pixel
    ax2.imshow(img_matrix_int, cmap='gray')
    ax2.set_title("Ma trận giá trị cường độ sáng [0 .. 255]", fontsize=12, fontweight='bold')
    for i in range(28):
        for j in range(28):
            val = img_matrix_int[i, j]
            if val > 0:
                text_color = "black" if val > 128 else "white"
                ax2.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=6, fontweight='bold')
            else:
                ax2.text(j, i, "0", ha="center", va="center", color="#666666", fontsize=5)

    ax2.set_xlabel("Chỉ số Cột (0 -> 27)")
    ax2.set_ylabel("Chỉ số Hàng (0 -> 27)")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "mnist_matrix_view.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Đã lưu ảnh đối chiếu Ma trận điểm ảnh tại: '{save_path}'")


if __name__ == "__main__":
    print("[*] Đang nạp dữ liệu MNIST...")
    X_train, y_train, _, _ = download_and_parse_mnist()

    # 1. In ma trận của 3 mẫu đầu tiên (index 0, 1, 2) ra màn hình Console
    print_image_matrices(X_train, y_train, indices=[0, 1, 2])

    # 2. Xuất ảnh lưới 50 mẫu dữ liệu thực tế (từ số 0 đến số 9)
    plot_mnist_sample_grid(X_train, y_train, samples_per_class=5)

    # 3. Xuất ảnh đối chiếu: Ảnh gốc vs Ma trận số 28x28 (của mẫu index=0)
    plot_image_and_matrix_side_by_side(X_train, y_train, index=0)