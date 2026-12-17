import numpy as np
import pytest

from lenet5.layers import Conv2D, Dense, MaxPool2D, ReLU
from lenet5.losses import SoftmaxCrossEntropy
from lenet5.metrics import evaluate_model, top_k_accuracy
from lenet5.model import ModernLeNet5
from tests.test_gradcheck import run_gradient_check


class EmptyLoader:
    def __iter__(self):
        return iter(())


def test_cross_entropy_extreme_logits_keeps_unclipped_loss_and_gradient():
    criterion = SoftmaxCrossEntropy()
    logits = np.array([[100.0, 0.0, -100.0]], dtype=np.float64)

    loss, probs = criterion.forward(logits, np.array([2]))

    assert np.isfinite(loss)
    assert loss == pytest.approx(200.0, abs=1e-12)
    assert np.allclose(probs, [[1.0, 0.0, 0.0]])
    analytic = criterion.backward().copy()
    assert np.allclose(analytic, [[1.0, 0.0, -1.0]])
    for index in np.ndindex(logits.shape):
        plus = logits.copy()
        minus = logits.copy()
        plus[index] += 1e-4
        minus[index] -= 1e-4
        numeric = (criterion.forward(plus, np.array([2]))[0]
                   - criterion.forward(minus, np.array([2]))[0]) / 2e-4
        assert numeric == pytest.approx(analytic[index], abs=1e-8)


def test_cross_entropy_underflow_large_shift_and_batch_mean():
    criterion = SoftmaxCrossEntropy()
    logits = np.array([[1000.0, -1000.0], [0.0, 0.0]])
    labels = np.array([1, 0])
    loss, probs = criterion.forward(logits, labels)
    gradient = criterion.backward().copy()
    assert loss == pytest.approx((2000.0 + np.log(2.0)) / 2)
    assert np.allclose(gradient, [[0.5, -0.5], [-0.25, 0.25]])
    shifted_loss, shifted_probs = criterion.forward(logits + 1e6, np.eye(2)[labels])
    assert shifted_loss == pytest.approx(loss)
    assert np.array_equal(shifted_probs, probs)


@pytest.mark.parametrize("logits, labels", [
    (np.zeros((2, 3)), np.array([-1, 0])),
    (np.zeros((2, 3)), np.array([0, 3])),
    (np.zeros((2, 3)), np.array([0.0, 1.0])),
    (np.zeros((2, 3)), np.array([0])),
    (np.zeros((2, 3)), np.ones((2, 3))),
    (np.zeros((2, 3)), np.array([[1.1, -0.1, 0.0], [1.0, 0.0, 0.0]])),
    (np.zeros((2, 3)), np.array([[np.nan, 0.0, 1.0], [1.0, 0.0, 0.0]])),
    (np.array([[np.inf, 0.0]]), np.array([0])),
    (np.zeros((0, 3)), np.array([], dtype=int)),
    (np.zeros(3), np.array([0, 1, 2])),
])
def test_cross_entropy_rejects_invalid_inputs(logits, labels):
    with pytest.raises(ValueError):
        SoftmaxCrossEntropy().forward(logits, labels)


@pytest.mark.parametrize("k", [0, -1, 4, 1.5, True])
def test_top_k_accuracy_rejects_invalid_k(k):
    probs = np.array([[0.1, 0.2, 0.7]], dtype=np.float64)
    labels = np.array([2])
    with pytest.raises(ValueError):
        top_k_accuracy(probs, labels, k=k)


@pytest.mark.parametrize("probs, labels", [
    (np.empty((0, 3)), np.array([], dtype=int)),
    (np.array([[0.1, np.nan, 0.9]]), np.array([2])),
    (np.zeros((2, 3)), np.array([0])),
    (np.zeros((1, 3)), np.array([-1])),
    (np.zeros((1, 3)), np.array([3])),
    (np.zeros((1, 3)), np.array([1.5])),
])
def test_top_k_accuracy_rejects_invalid_arrays(probs, labels):
    with pytest.raises(ValueError):
        top_k_accuracy(probs, labels)


def test_top_k_accuracy_counts_membership_per_sample():
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.1, 0.7]])
    labels = np.array([1, 2])
    assert top_k_accuracy(probs, labels, k=1) == 0.5
    assert top_k_accuracy(probs, labels, k=2) == 1.0


def test_evaluate_model_rejects_empty_dataloader():
    with pytest.raises(ValueError, match="empty"):
        evaluate_model(object(), EmptyLoader())


def test_evaluate_model_supports_fewer_than_three_classes():
    model = ModernLeNet5(num_classes=2)
    for layer in model.layers:
        if "b" in layer.params:
            layer.params["b"][:] = 0.0
    x = np.zeros((2, 1, 28, 28))
    loss, metrics, cm = evaluate_model(model, [(x, np.array([0, 1]))], num_classes=2)
    assert loss == pytest.approx(np.log(2.0))
    assert np.array_equal(cm, [[1, 0], [1, 0]])
    assert metrics["top3_accuracy"] == 1.0


@pytest.mark.parametrize("defect", ["shape", "missing", "unknown", "nonfinite", "dense_input", "object"])
@pytest.mark.parametrize("initialized", [False, True])
def test_load_weights_rejects_malformed_checkpoint_without_mutation(tmp_path, defect, initialized):
    source = ModernLeNet5()
    x = np.arange(28 * 28, dtype=np.float64).reshape(1, 1, 28, 28) / 100.0
    source.forward(x)
    checkpoint = {
        f"layer_{index}_{name}": value.copy()
        for index, layer in enumerate(source.layers)
        for name, value in layer.params.items()
    }
    if defect == "shape":
        checkpoint["layer_11_b"] = np.zeros((1,), dtype=np.float64)
    elif defect == "missing":
        del checkpoint["layer_11_b"]
    elif defect == "unknown":
        checkpoint["layer_1_W"] = np.zeros(1)
    elif defect == "nonfinite":
        checkpoint["layer_11_W"][0, 0] = np.nan
    elif defect == "dense_input":
        checkpoint["layer_9_W"] = np.zeros((119, 84))
    else:
        checkpoint["layer_11_W"] = checkpoint["layer_11_W"].astype(object)
    malformed = tmp_path / "malformed.npz"
    np.savez(malformed, **checkpoint)

    target = ModernLeNet5()
    if initialized:
        target.forward(x)
    dense_dimensions = [layer.in_features for layer in target.layers if isinstance(layer, Dense)]
    before = {
        (index, name): value.copy()
        for index, layer in enumerate(target.layers)
        for name, value in layer.params.items()
    }

    with pytest.raises(ValueError):
        target.load_weights(str(malformed))

    after = {
        (index, name): value
        for index, layer in enumerate(target.layers)
        for name, value in layer.params.items()
    }
    assert before.keys() == after.keys()
    for key in before:
        assert np.array_equal(before[key], after[key])
    assert dense_dimensions == [layer.in_features for layer in target.layers if isinstance(layer, Dense)]


def test_load_weights_accepts_legacy_lazy_dense_checkpoint_and_roundtrips_logits(tmp_path):
    np.random.seed(7)
    source = ModernLeNet5()
    x = np.random.default_rng(3).normal(size=(2, 1, 28, 28))
    expected_logits = source.forward(x)
    legacy = tmp_path / "legacy.npz"
    np.savez(
        legacy,
        **{
            f"layer_{index}_{name}": value
            for index, layer in enumerate(source.layers)
            for name, value in layer.params.items()
        },
    )

    restored = ModernLeNet5()
    restored.load_weights(str(legacy))

    assert np.array_equal(restored.forward(x), expected_logits)
    roundtrip = tmp_path / "roundtrip.npz"
    restored.save_weights(str(roundtrip))
    second = ModernLeNet5()
    second.load_weights(str(roundtrip))
    assert np.array_equal(second.forward(x), expected_logits)


def test_save_weights_rejects_uninitialized_model_without_overwriting(tmp_path):
    checkpoint = tmp_path / "existing.npz"
    checkpoint.write_bytes(b"existing checkpoint")
    with pytest.raises(ValueError):
        ModernLeNet5().save_weights(str(checkpoint))
    assert checkpoint.read_bytes() == b"existing checkpoint"


def test_padded_conv_backward_matches_batch_numerical_gradient():
    layer = Conv2D(1, 1, kernel_size=3, padding=1)
    layer.params["W"] = np.array(
        [[[[0.2, -0.1, 0.3], [0.4, 0.05, -0.2], [0.1, 0.25, -0.15]]]],
        dtype=np.float64,
    )
    layer.params["b"] = np.array([0.07], dtype=np.float64)
    x = np.array(
        [
            [[[0.2, -0.4, 0.6], [0.1, 0.3, -0.5], [0.7, -0.2, 0.4]]],
            [[[-0.3, 0.8, -0.1], [0.5, -0.6, 0.2], [0.9, 0.1, -0.7]]],
        ],
        dtype=np.float64,
    )
    dout = np.array(
        [
            [[[0.5, -0.2, 0.1], [0.3, 0.7, -0.4], [-0.1, 0.2, 0.6]]],
            [[[-0.6, 0.4, 0.2], [-0.3, 0.8, 0.5], [0.1, -0.7, 0.3]]],
        ],
        dtype=np.float64,
    )

    layer.forward(x)
    dx = layer.backward(dout)
    analytic_dw = layer.grads["W"].copy()
    analytic_dx = dx.copy()
    epsilon = 1e-6

    numerical_dw = np.zeros_like(layer.params["W"])
    for index in np.ndindex(layer.params["W"].shape):
        original = layer.params["W"][index]
        layer.params["W"][index] = original + epsilon
        plus = np.sum(layer.forward(x) * dout)
        layer.params["W"][index] = original - epsilon
        minus = np.sum(layer.forward(x) * dout)
        layer.params["W"][index] = original
        numerical_dw[index] = (plus - minus) / (2 * epsilon)

    numerical_dx = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        original = x[index]
        x[index] = original + epsilon
        plus = np.sum(layer.forward(x) * dout)
        x[index] = original - epsilon
        minus = np.sum(layer.forward(x) * dout)
        x[index] = original
        numerical_dx[index] = (plus - minus) / (2 * epsilon)

    assert np.allclose(analytic_dw, numerical_dw, atol=2e-8, rtol=2e-8)
    assert np.allclose(analytic_dx, numerical_dx, atol=2e-8, rtol=2e-8)
    # Tổng upstream gradient trên cả hai ảnh bằng 2.4.
    assert np.allclose(layer.grads["b"], [2.4], atol=1e-12)


def test_overlapping_maxpool_accumulates_shared_maximum_gradient():
    layer = MaxPool2D(pool_size=2, stride=1)
    x = np.array([[[[1.0, 2.0, 1.0], [3.0, 4.0, 3.0], [1.0, 2.0, 1.0]]]])

    output = layer.forward(x)
    dout = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    dx = layer.backward(dout)

    assert np.array_equal(output, [[[[4.0, 4.0], [4.0, 4.0]]]])
    assert np.array_equal(dx, [[[[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]]]])
    # Chênh lệch cực đại ít nhất 1: nhiễu nhỏ không đổi tuyến truyền gradient.
    numerical = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numerical[index] = (np.sum(layer.forward(plus) * dout)
                            - np.sum(layer.forward(minus) * dout)) / 2e-6
    assert np.allclose(dx, numerical, atol=1e-8)


def test_maxpool_tie_uses_first_maximum_subgradient():
    # Tại tie không dùng sai phân trung tâm; kiểm tra quy ước argmax đầu tiên.
    layer = MaxPool2D(pool_size=2, stride=2)
    layer.forward(np.array([[[[4.0, 4.0], [1.0, 0.0]]]]))
    assert np.array_equal(layer.backward(np.array([[[[3.0]]]])),
                          [[[[3.0, 0.0], [0.0, 0.0]]]])


def test_relu_zero_uses_zero_subgradient():
    layer = ReLU()
    assert np.array_equal(layer.forward(np.array([[-2.0, 0.0, 3.0]])), [[0.0, 0.0, 3.0]])
    assert np.array_equal(layer.backward(np.array([[4.0, 5.0, 6.0]])), [[0.0, 0.0, 6.0]])


def test_dense_backward_handles_a_batch():
    layer = Dense(2, 2)
    layer.params["W"] = np.array([[0.2, -0.3], [0.4, 0.5]])
    layer.params["b"] = np.array([0.1, -0.2])
    x = np.array([[1.0, 2.0], [-1.0, 3.0]])
    dout = np.array([[0.5, -1.0], [2.0, 0.25]])

    layer.forward(x)
    dx = layer.backward(dout)

    assert np.allclose(layer.grads["W"], [[-1.5, -1.25], [7.0, -1.25]])
    assert np.allclose(layer.grads["b"], [2.5, -0.75])
    assert np.allclose(dx, [[0.4, -0.3], [0.325, 0.925]])


def test_gradient_check_returns_structured_results_and_raises_on_failure():
    results = run_gradient_check(verbose=False)

    assert len(results) == 11
    assert all(set(result) == {"name", "relative_error", "passed"} for result in results)
    assert all(result["passed"] for result in results)
    assert all(np.isfinite(result["relative_error"]) for result in results)

    with pytest.raises(AssertionError):
        run_gradient_check(tolerance=0.0, verbose=False)


@pytest.mark.parametrize("bad_value", [0.0, np.nan])
def test_gradient_checker_rejects_incorrect_and_nonfinite_gradients(monkeypatch, bad_value):
    original = Conv2D.backward

    def corrupt_backward(layer, dout):
        dx = original(layer, dout)
        layer.grads["W"][:] = bad_value
        return dx

    # Tiêm lỗi số học ở tầng thật để xác nhận verifier không chỉ in FAIL.
    monkeypatch.setattr(Conv2D, "backward", corrupt_backward)
    with pytest.raises(AssertionError, match="Conv1.dW"):
        run_gradient_check(verbose=False)
