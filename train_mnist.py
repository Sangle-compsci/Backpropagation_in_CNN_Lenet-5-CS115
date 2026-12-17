import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request
from uuid import uuid4
import numpy as np
import matplotlib.pyplot as plt

from lenet5.model import ModernLeNet5
from lenet5.optim import Adam
from lenet5.data import ImagePreprocessor, DataLoader
from lenet5.metrics import evaluate_model, format_classification_report


def download_and_parse_mnist(data_dir: str = "./data"):
    """Tải bộ dữ liệu MNIST gốc từ Google Storage (Mirror ổn định nhất)."""
    os.makedirs(data_dir, exist_ok=True)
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


def save_training_plots(history: dict, cm: np.ndarray, output_dir: str = "./report_figures"):
    """Vẽ và lưu biểu đồ Loss/Accuracy và Ma trận nhầm lẫn phục vụ Báo cáo."""
    os.makedirs(output_dir, exist_ok=True)
    epochs_range = range(1, len(history["train_loss"]) + 1)

    # 1. Biểu đồ đường cong Huấn luyện (Loss & Accuracy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(epochs_range, history["train_loss"], 'o-', label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(epochs_range, history["val_loss"], 's--', label='Validation Loss', color='#ff7f0e', linewidth=2)
    ax1.set_title('Đường cong Hàm Mất mát (Cross-Entropy Loss)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_xticks(list(epochs_range))
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    ax2.plot(epochs_range, history["train_acc"], 'o-', label='Train Accuracy (%)', color='#2ca02c', linewidth=2)
    ax2.plot(epochs_range, history["val_acc"], 's--', label='Validation Accuracy (%)', color='#d62728', linewidth=2)
    ax2.set_title('Độ chính xác Huấn luyện & Kiểm định (Accuracy)', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_xticks(list(epochs_range))
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    curves_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=300)
    plt.close()

    # 2. Biểu đồ Ma trận Nhầm lẫn (Confusion Matrix Heatmap)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = [str(i) for i in range(10)]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=f'Ma trận Nhầm lẫn trên Tập Test ({int(cm.sum()):,} mẫu)',
        ylabel='Nhãn Thực tế (True Label)',
        xlabel='Nhãn Dự đoán (Predicted Label)'
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9
            )

    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[+] Đã xuất biểu đồ báo cáo tại: '{curves_path}' và '{cm_path}'")


def _write_json(path: Path, payload: dict) -> None:
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False, default=convert) + "\n", encoding="utf-8")


def run_training(*, seed=42, epochs=5, batch_size=64, eval_batch_size=256,
                 lr=0.001, output_dir=None, data_dir="./data", max_train=None,
                 max_val=None, max_test=None, dataset=None, save_plots=False):
    """Train into a new run directory; preserve the historical root checkpoint.

    dataset is an optional (X_full, y_full, X_test, y_test) tuple for small,
    network-free experiments. Limits are applied after the fixed split.
    """
    if epochs < 1 or batch_size < 1 or eval_batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("epochs/batch sizes and finite learning rate must be positive")
    for limit in (max_train, max_val, max_test):
        if limit is not None and limit < 1:
            raise ValueError("Sample limits must be positive")
    output = Path(output_dir) if output_dir is not None else Path("runs") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {output}")
    np.random.seed(seed)
    X_full, y_full, X_test_raw, y_test = (
        download_and_parse_mnist(data_dir) if dataset is None else dataset
    )
    X_train_raw, y_train, X_val_raw, y_val = ImagePreprocessor.train_val_split(
        X_full, y_full, val_ratio=0.1, seed=42
    )
    X_train_raw, y_train = X_train_raw[:max_train], y_train[:max_train]
    X_val_raw, y_val = X_val_raw[:max_val], y_val[:max_val]
    X_test_raw, y_test = X_test_raw[:max_test], y_test[:max_test]
    if any(len(y) == 0 for y in (y_train, y_val, y_test)):
        raise ValueError("Train, validation and test splits must be nonempty")
    preprocessor = ImagePreprocessor().fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)
    train_loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True, augment_shift=1)
    val_loader = DataLoader(X_val, y_val, batch_size=eval_batch_size, shuffle=False)
    test_loader = DataLoader(X_test, y_test, batch_size=eval_batch_size, shuffle=False)
    config = dict(seed=seed, split_seed=42, epochs=epochs, batch_size=batch_size,
                  eval_batch_size=eval_batch_size, learning_rate=lr, optimizer="Adam",
                  augment_shift=1, validation_ratio=0.1,
                  sizes=dict(train=len(y_train), validation=len(y_val), test=len(y_test)),
                  max_train=max_train, max_val=max_val, max_test=max_test)
    _write_json(output / "config.json", config)
    _write_json(output / "preprocessing.json", dict(mean=preprocessor.mean,
                std=preprocessor.std, eps=preprocessor.eps,
                pixel_scale=255.0 if dataset is None else 1.0,
                input_source="mnist_uint8" if dataset is None else "provided_arrays"))
    model = ModernLeNet5(in_channels=1, num_classes=10)
    summary = model.summary(input_shape=(1, 1, 28, 28))
    (output / "model_summary.txt").write_text(summary, encoding="utf-8")
    optimizer = Adam(model.layers, lr=lr)
    best_val_f1, best_epoch = -np.inf, None
    checkpoint = output / "best_modern_lenet5.npz"
    history = {key: [] for key in ("train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1")}
    epoch_seconds = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss_sum = correct = seen = 0
        for x_batch, y_batch in train_loader:
            loss, probs = model.compute_loss_and_backward(x_batch, y_batch)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.step()
            count = len(y_batch)
            loss_sum += loss * count
            correct += int(np.sum(np.argmax(probs, axis=1) == y_batch))
            seen += count
        val_loss, val_metrics, _ = evaluate_model(model, val_loader, num_classes=10)
        f1 = float(val_metrics["macro_f1"])
        if not np.isfinite(val_loss) or not np.isfinite(f1):
            raise FloatingPointError("Nonfinite validation result")
        for key, value in (("train_loss", loss_sum / seen), ("train_acc", correct / seen * 100),
                           ("val_loss", val_loss), ("val_acc", val_metrics["accuracy"] * 100),
                           ("val_macro_f1", f1)):
            history[key].append(float(value))
        epoch_seconds.append(time.perf_counter() - started)
        if f1 > best_val_f1:
            best_val_f1, best_epoch = f1, epoch
            model.save_weights(str(checkpoint))
        _write_json(output / "history.json", history)
        _write_json(output / "timing.json", {"epoch_seconds": epoch_seconds,
                    "scope": "training batches plus validation; not an inference benchmark"})
        print(f"Epoch {epoch}/{epochs}: loss={history['train_loss'][-1]:.6f}, "
              f"val_loss={val_loss:.6f}, val_macro_f1={f1:.6f}")
    if best_epoch is None or not checkpoint.is_file():
        raise RuntimeError("No valid checkpoint was created in the current run")
    model.load_weights(str(checkpoint))
    test_loss, metrics, cm = evaluate_model(model, test_loader, num_classes=10)
    _write_json(output / "evaluation.json", {"split": "test", "loss": test_loss,
                "metrics": metrics, "confusion_matrix": cm, "best_epoch": best_epoch})
    source_files = [Path(__file__).resolve(), *sorted((Path(__file__).parent / "lenet5").glob("*.py"))]
    _write_json(output / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        "best_epoch": best_epoch, "best_validation_macro_f1": best_val_f1,
        "dataset_source": "provided_arrays" if dataset is not None else str(Path(data_dir).resolve()),
        "notes": ["Seed fixes initialization, shuffle and shifts in this environment; cross-platform bitwise identity is not guaranteed.",
                  "Train metrics are collected during augmented updates; validation uses end-of-epoch weights."]})
    if save_plots:
        save_training_plots(history, cm, output_dir=str(output / "figures"))
    print(format_classification_report(metrics, class_names=[f"Digit {i}" for i in range(10)]))
    return {"checkpoint": str(checkpoint), "history": history, "test_loss": test_loss,
            "metrics": metrics, "best_epoch": best_epoch, "output_dir": str(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train NumPy LeNet into a separate reproducible run directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", default="./data")
    for split in ("train", "val", "test"):
        parser.add_argument(f"--max-{split}", type=int)
    parser.add_argument("--no-plots", action="store_true")
    args = vars(parser.parse_args(argv))
    args["save_plots"] = not args.pop("no_plots")
    run_training(**args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()