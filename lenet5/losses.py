import numpy as np
from typing import Tuple


class SoftmaxCrossEntropy:
    """
    Kết hợp hàm Softmax và Cross-Entropy Loss:
    - Forward:  L = - (1/N) * sum(Y * ln(Y_hat))
    - Backward: delta = (1/N) * (Y_hat - Y)
    """
    def __init__(self) -> None:
        self.y_pred: np.ndarray = np.array([])
        self.y_true: np.ndarray = np.array([])

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        logits: Đầu ra Z_fc3 kích thước (N, num_classes)
        y_true: Nhãn One-hot kích thước (N, num_classes) hoặc mảng chỉ số (N,)
        """
        logits = np.asarray(logits)
        y_true = np.asarray(y_true)
        if (logits.ndim != 2 or 0 in logits.shape
                or logits.dtype.kind not in "fiu" or not np.all(np.isfinite(logits))):
            raise ValueError("logits must be a nonempty finite real array of shape (N, C)")
        # Tính trên số thực, kể cả khi người gọi truyền logits kiểu số nguyên.
        logits = logits.astype(np.float64, copy=False)
        N, num_classes = logits.shape
        if y_true.ndim == 1:
            if (y_true.shape != (N,) or y_true.dtype.kind not in "iu"
                    or np.any(y_true < 0) or np.any(y_true >= num_classes)):
                raise ValueError("class labels must be N integer indices in [0, C)")
            targets = np.zeros_like(logits)
            targets[np.arange(N), y_true] = 1.0
        else:
            if (y_true.shape != logits.shape or y_true.dtype.kind not in "fiu"
                    or not np.all(np.isfinite(y_true)) or np.any(y_true < 0)
                    or not np.allclose(y_true.sum(axis=1), 1.0, rtol=1e-7, atol=1e-8)):
                raise ValueError("targets must be finite nonnegative distributions of shape (N, C)")
            targets = y_true.astype(np.float64, copy=True)

        # Log-probability trực tiếp giữ loss đúng ngay cả khi exp bị underflow.
        # Không clip xác suất: clip làm forward không còn khớp đạo hàm p - y.
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted_logits)
        normalizer = np.sum(exp_scores, axis=1, keepdims=True)
        log_probs = shifted_logits - np.log(normalizer)
        self.y_true = targets
        self.y_pred = exp_scores / normalizer
        loss = -np.sum(targets * log_probs) / N
        return float(loss), self.y_pred

    def backward(self) -> np.ndarray:
        """Trả về tín hiệu lỗi khởi nguồn: delta_fc3 = (Y_hat - Y) / N."""
        N = self.y_true.shape[0]
        return (self.y_pred - self.y_true) / N