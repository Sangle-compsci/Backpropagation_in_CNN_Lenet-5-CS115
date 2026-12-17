import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import train_mnist
import view_matrix
import visualize_extra


def _tiny_dataset(seed=123):
    rng = np.random.default_rng(seed)
    x_train = rng.random((20, 1, 28, 28), dtype=np.float64)
    y_train = np.arange(20, dtype=np.int64) % 10
    x_test = rng.random((8, 1, 28, 28), dtype=np.float64)
    y_test = np.arange(8, dtype=np.int64) % 10
    return x_train, y_train, x_test, y_test


def test_tiny_training_uses_current_run_checkpoint_and_is_reproducible(tmp_path):
    dataset = _tiny_dataset()
    first_dir = tmp_path / "run-a"
    second_dir = tmp_path / "run-b"

    first = train_mnist.run_training(
        seed=7,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        lr=0.001,
        output_dir=first_dir,
        max_train=8,
        max_val=2,
        max_test=4,
        dataset=dataset,
    )
    second = train_mnist.run_training(
        seed=7,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        lr=0.001,
        output_dir=second_dir,
        max_train=8,
        max_val=2,
        max_test=4,
        dataset=dataset,
    )

    for run_dir in (first_dir, second_dir):
        assert (run_dir / "best_modern_lenet5.npz").is_file()
        assert (run_dir / "history.json").is_file()
        assert (run_dir / "config.json").is_file()
        assert (run_dir / "preprocessing.json").is_file()
        assert (run_dir / "provenance.json").is_file()

    preprocessing = json.loads((first_dir / "preprocessing.json").read_text(encoding="utf-8"))
    assert preprocessing["pixel_scale"] == 1.0
    assert preprocessing["input_source"] == "provided_arrays"
    first_history = json.loads((first_dir / "history.json").read_text(encoding="utf-8"))
    second_history = json.loads((second_dir / "history.json").read_text(encoding="utf-8"))
    assert first_history == second_history
    first_hash = hashlib.sha256((first_dir / "best_modern_lenet5.npz").read_bytes()).hexdigest()
    second_hash = hashlib.sha256((second_dir / "best_modern_lenet5.npz").read_bytes()).hexdigest()
    assert first_hash == second_hash
    assert first["checkpoint"] == str(first_dir / "best_modern_lenet5.npz")
    assert second["checkpoint"] == str(second_dir / "best_modern_lenet5.npz")


def test_training_rejects_existing_run_without_overwriting(tmp_path):
    checkpoint = tmp_path / "best_modern_lenet5.npz"
    checkpoint.write_bytes(b"existing checkpoint")
    with pytest.raises(FileExistsError):
        train_mnist.run_training(output_dir=tmp_path, dataset=_tiny_dataset(), epochs=1)
    assert checkpoint.read_bytes() == b"existing checkpoint"


def test_sample_grid_handles_missing_classes(tmp_path):
    x = np.ones((1, 1, 28, 28))
    view_matrix.plot_mnist_sample_grid(x, np.array([0]), samples_per_class=2, output_dir=tmp_path)
    assert (tmp_path / "mnist_data_samples.png").is_file()


def test_sample_grid_handles_one_sample_per_class(tmp_path):
    rng = np.random.default_rng(5)
    X = rng.random((10, 1, 28, 28))
    y = np.arange(10)

    view_matrix.plot_mnist_sample_grid(X, y, samples_per_class=1, output_dir=tmp_path)

    assert (tmp_path / "mnist_data_samples.png").is_file()


class _FakeCriterion:
    def forward(self, logits, _targets):
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)
        return 0.0, probs


class _AlwaysZeroModel:
    criterion = _FakeCriterion()

    def forward(self, x):
        logits = np.zeros((x.shape[0], 10), dtype=np.float64)
        logits[:, 0] = 10.0
        return logits


def test_misclassified_plot_hides_unused_axes(tmp_path, monkeypatch):
    rng = np.random.default_rng(8)
    X_norm = rng.normal(size=(3, 1, 28, 28))
    X_raw = rng.random((3, 1, 28, 28))
    y = np.ones(3, dtype=np.int64)
    captured = {}
    original_subplots = visualize_extra.plt.subplots

    def tracked_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured["axes"] = np.asarray(axes, dtype=object).reshape(-1)
        return figure, axes

    monkeypatch.setattr(visualize_extra.plt, "subplots", tracked_subplots)
    visualize_extra.plot_misclassified_samples(
        _AlwaysZeroModel(), X_norm, X_raw, y, output_dir=tmp_path
    )

    assert (tmp_path / "misclassified_samples.png").is_file()
    assert all(not axis.axison for axis in captured["axes"][3:])
