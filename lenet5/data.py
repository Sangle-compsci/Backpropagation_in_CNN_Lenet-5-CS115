import numpy as np
from typing import Tuple, Iterator, Optional


class ImagePreprocessor:
    """
    Bộ tiền xử lý dữ liệu ảnh chuẩn mực (Chống Data Leakage):
    - Chỉ tính trung bình (mean) và độ lệch chuẩn (std) trên tập Train.
    - Áp dụng công thức Z-score: X_norm = (X - mean) / (std + eps) cho cả Train, Val, Test.
    """
    def __init__(self, eps: float = 1e-7) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.eps = eps

    def fit(self, X_train: np.ndarray) -> "ImagePreprocessor":
        """Tính toán thống kê mean và std theo từng kênh màu trên tập huấn luyện."""
        # X_train có dạng 4D: (N, C, H, W) -> Tính gộp trên các trục (N, H, W)
        self.mean = np.mean(X_train, axis=(0, 2, 3), keepdims=True)
        self.std = np.std(X_train, axis=(0, 2, 3), keepdims=True)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Dùng mean/std của train; không giả định đầu ra có phân phối Gaussian."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Phải gọi hàm fit(X_train) trước khi gọi transform()!")
        return (X - self.mean) / (self.std + self.eps)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    @staticmethod
    def to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
        """Biến đổi mảng nhãn 1D (N,) thành ma trận One-hot Y kích thước (N, num_classes)."""
        N = y.shape[0]
        one_hot = np.zeros((N, num_classes), dtype=np.float64)
        one_hot[np.arange(N), y] = 1.0
        return one_hot

    @staticmethod
    def train_val_split(
        X: np.ndarray,
        y: np.ndarray,
        val_ratio: float = 0.1,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Chia tập dữ liệu thành Train và Validation theo tỷ lệ."""
        rng = np.random.default_rng(seed)
        N = X.shape[0]
        indices = rng.permutation(N)
        val_size = int(N * val_ratio)

        val_idx, train_idx = indices[:val_size], indices[val_size:]
        return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

    @staticmethod
    def random_shift_batch(X_batch: np.ndarray, max_shift: int = 2) -> np.ndarray:
        """
        Tăng cường dữ liệu (Data Augmentation) bằng thuần NumPy:
        Dịch chuyển ngẫu nhiên bức ảnh theo chiều ngang/dọc tối đa `max_shift` pixel.
        Sử dụng mode='edge' để giữ nguyên giá trị nền đen sau khi đã chuẩn hóa Z-score.
        """
        if max_shift <= 0:
            return X_batch
        N, C, H, W = X_batch.shape
        padded = np.pad(
            X_batch,
            ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)),
            mode='edge'
        )
        augmented = np.empty_like(X_batch)
        shifts_y = np.random.randint(0, 2 * max_shift + 1, size=N)
        shifts_x = np.random.randint(0, 2 * max_shift + 1, size=N)

        for n in range(N):
            sy, sx = shifts_y[n], shifts_x[n]
            augmented[n] = padded[n, :, sy:sy + H, sx:sx + W]
        return augmented


class DataLoader:
    """
    Bộ nạp dữ liệu tự động chia Mini-batch (giống torch.utils.data.DataLoader).
    Hỗ trợ xáo trộn dữ liệu (shuffle) và Data Augmentation trong lúc train.
    """
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = True,
        augment_shift: int = 0
    ) -> None:
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment_shift = augment_shift
        self.num_samples = X.shape[0]

    def __len__(self) -> int:
        """Trả về tổng số batch trong 1 epoch."""
        return int(np.ceil(self.num_samples / self.batch_size))

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(indices)

        for start_idx in range(0, self.num_samples, self.batch_size):
            batch_idx = indices[start_idx:start_idx + self.batch_size]
            x_batch = self.X[batch_idx]
            y_batch = self.y[batch_idx]

            if self.augment_shift > 0:
                x_batch = ImagePreprocessor.random_shift_batch(x_batch, self.augment_shift)

            yield x_batch, y_batch