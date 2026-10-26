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
        N = logits.shape[0]
        # Chuyển nhãn sang dạng One-hot nếu đầu vào là mảng 1D
        if y_true.ndim == 1:
            one_hot = np.zeros_like(logits)
            one_hot[np.arange(N), y_true] = 1.0
            self.y_true = one_hot
        else:
            self.y_true = y_true

        # Kỹ thuật Log-Sum-Exp giúp chống tràn số (Numerical Stability)
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted_logits)
        self.y_pred = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        # Tính Cross-Entropy Loss
        eps = 1e-15
        loss = -np.sum(self.y_true * np.log(np.clip(self.y_pred, eps, 1.0))) / N
        return float(loss), self.y_pred

    def backward(self) -> np.ndarray:
        """Trả về tín hiệu lỗi khởi nguồn: delta_fc3 = (Y_hat - Y) / N."""
        N = self.y_true.shape[0]
        return (self.y_pred - self.y_true) / N