import numpy as np
from typing import Dict, Tuple
from .data import DataLoader


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Tính Ma trận nhầm lẫn (Confusion Matrix) kích thước (num_classes, num_classes)
    bằng kỹ thuật ánh xạ chỉ số 1D với np.bincount (không dùng vòng lặp).
    - Hàng i: Nhãn thực tế (True class)
    - Cột j: Nhãn dự đoán (Predicted class)
    """
    indices = y_true * num_classes + y_pred
    cm = np.bincount(indices, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return cm


def top_k_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Tính độ chính xác Top-K với 1 <= k <= số lớp, trên tập không rỗng."""
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    if (probs.ndim != 2 or 0 in probs.shape or probs.dtype.kind not in "fiu"
            or not np.all(np.isfinite(probs))):
        raise ValueError("probs must be a nonempty finite real array of shape (N, C)")
    if (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not 1 <= k <= probs.shape[1]):
        raise ValueError("k must be an integer in [1, number of classes]")
    if (y_true.shape != (probs.shape[0],) or y_true.dtype.kind not in "iu"
            or np.any(y_true < 0) or np.any(y_true >= probs.shape[1])):
        raise ValueError("y_true must contain one valid integer class index per sample")
    top_k_preds = np.argsort(probs, axis=1)[:, -k:]
    matches = np.any(top_k_preds == y_true.reshape(-1, 1), axis=1)
    return float(np.mean(matches))


def compute_classification_metrics(cm: np.ndarray) -> Dict[str, np.ndarray | float]:
    """
    Từ Confusion Matrix, trích xuất Precision, Recall, F1-Score cho từng lớp
    cùng với trung bình Macro và Weighted.
    """
    eps = 1e-12
    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    support = np.sum(cm, axis=1)

    precision_per_class = tp / (tp + fp + eps)
    recall_per_class = tp / (tp + fn + eps)
    f1_per_class = 2 * (precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + eps)

    accuracy = np.sum(tp) / (np.sum(cm) + eps)

    # Trung bình không trọng số (Macro Average)
    macro_precision = float(np.mean(precision_per_class))
    macro_recall = float(np.mean(recall_per_class))
    macro_f1 = float(np.mean(f1_per_class))

    # Trung bình có trọng số theo số lượng mẫu (Weighted Average)
    weights = support / (np.sum(support) + eps)
    weighted_precision = float(np.sum(precision_per_class * weights))
    weighted_recall = float(np.sum(recall_per_class * weights))
    weighted_f1 = float(np.sum(f1_per_class * weights))

    return {
        "accuracy": float(accuracy),
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
        "support": support,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
    }


def format_classification_report(metrics: Dict, class_names: list = None) -> str:
    """Xuất bảng báo cáo chi tiết chuẩn scikit-learn."""
    num_classes = len(metrics["support"])
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    lines = []
    header = f"{'Class':>12} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'Support':>8}"
    lines.append("=" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    for i in range(num_classes):
        p = metrics["precision_per_class"][i]
        r = metrics["recall_per_class"][i]
        f1 = metrics["f1_per_class"][i]
        sup = int(metrics["support"][i])
        lines.append(f"{class_names[i]:>12} | {p:10.4f} | {r:10.4f} | {f1:10.4f} | {sup:8d}")

    lines.append("-" * len(header))
    total_sup = int(np.sum(metrics["support"]))
    lines.append(f"{'Accuracy':>12} | {'':>10} | {'':>10} | {metrics['accuracy']:10.4f} | {total_sup:8d}")
    lines.append(
        f"{'Macro Avg':>12} | {metrics['macro_precision']:10.4f} | "
        f"{metrics['macro_recall']:10.4f} | {metrics['macro_f1']:10.4f} | {total_sup:8d}"
    )
    lines.append(
        f"{'Weighted Avg':>12} | {metrics['weighted_precision']:10.4f} | "
        f"{metrics['weighted_recall']:10.4f} | {metrics['weighted_f1']:10.4f} | {total_sup:8d}"
    )
    lines.append("=" * len(header))
    return "\n".join(lines)


def evaluate_model(
    model,
    dataloader: DataLoader,
    num_classes: int = 10
) -> Tuple[float, Dict, np.ndarray]:
    """
    Chạy đánh giá mô hình theo từng Mini-batch trên toàn bộ tập Val/Test.
    Đảm bảo không bị tràn RAM (Out-of-Memory) khi đánh giá tập dữ liệu lớn.
    """
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []
    all_probs = []

    for x_batch, y_batch in dataloader:
        batch_size = x_batch.shape[0]
        logits = model.forward(x_batch)
        loss, probs = model.criterion.forward(logits, y_batch)

        total_loss += loss * batch_size
        total_samples += batch_size

        preds = np.argmax(probs, axis=1)
        targets = y_batch if y_batch.ndim == 1 else np.argmax(y_batch, axis=1)

        all_preds.append(preds)
        all_targets.append(targets)
        all_probs.append(probs)

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataloader")
    avg_loss = total_loss / total_samples
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    probs_full = np.concatenate(all_probs, axis=0)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    metrics = compute_classification_metrics(cm)
    # Nếu mô hình có dưới ba lớp, Top-3 bao gồm tất cả lớp hiện có.
    metrics["top3_accuracy"] = top_k_accuracy(probs_full, y_true, k=min(3, probs_full.shape[1]))

    return avg_loss, metrics, cm