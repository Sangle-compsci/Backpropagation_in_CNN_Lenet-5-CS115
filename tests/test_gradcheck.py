import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from lenet5.layers import Conv2D, MaxPool2D, ReLU, Flatten, Dense
from lenet5.losses import SoftmaxCrossEntropy

np.set_printoptions(precision=4, suppress=True)


def build_numerical_proof_network():
    """Khởi tạo mạng với đúng bộ số liệu thực nghiệm trong Tài liệu 4."""
    conv1 = Conv2D(in_channels=2, out_channels=2, kernel_size=2, stride=1, padding=0)
    conv1.params['W'] = np.array([
        [[[1.0, -0.5], [0.0, 1.0]], [[0.5, 1.0], [-1.0, 0.0]]],
        [[[-0.5, 1.0], [1.5, 0.0]], [[1.0, -1.0], [0.0, 0.5]]]
    ], dtype=np.float64)
    conv1.params['b'] = np.array([0.2, -0.1], dtype=np.float64)

    relu1 = ReLU()
    pool1 = MaxPool2D(pool_size=2, stride=1)

    conv2 = Conv2D(in_channels=2, out_channels=2, kernel_size=2, stride=1, padding=0)
    conv2.params['W'] = np.array([
        [[[0.2, -0.4], [0.1, 0.0]], [[-0.1, 0.2], [0.0, 0.3]]],
        [[[0.1, 0.0], [-0.2, 0.1]], [[0.0, 0.3], [-0.1, 0.0]]]
    ], dtype=np.float64)
    conv2.params['b'] = np.array([-0.1, 0.1], dtype=np.float64)

    relu2 = ReLU()
    pool2 = MaxPool2D(pool_size=1, stride=1)
    flatten = Flatten()

    fc1 = Dense(2, 3)
    fc1.params['W'] = np.array([[0.2, -0.1, 0.1], [0.1, 0.3, -0.2]], dtype=np.float64)
    fc1.params['b'] = np.array([0.05, -0.05, 0.1], dtype=np.float64)
    relu_fc1 = ReLU()

    fc2 = Dense(3, 2)
    fc2.params['W'] = np.array([[0.3, -0.2], [-0.1, 0.4], [0.2, -0.1]], dtype=np.float64)
    fc2.params['b'] = np.array([-0.05, 0.05], dtype=np.float64)
    relu_fc2 = ReLU()

    fc3 = Dense(2, 2)
    fc3.params['W'] = np.array([[0.4, -0.3], [-0.2, 0.5]], dtype=np.float64)
    fc3.params['b'] = np.array([0.1, -0.1], dtype=np.float64)

    layers = [conv1, relu1, pool1, conv2, relu2, pool2, flatten, fc1, relu_fc1, fc2, relu_fc2, fc3]
    criterion = SoftmaxCrossEntropy()

    X = np.array([[
        [[1.0, 0.5, 0.0, 1.0],
         [2.0, 1.0, 1.5, 0.0],
         [0.0, 1.0, 2.0, 1.0],
         [1.0, 0.0, 0.5, 2.0]],
        [[0.0, 1.0, 2.0, 0.0],
         [1.0, 2.0, 0.0, 1.0],
         [0.5, 0.0, 1.0, 2.0],
         [1.0, 1.5, 0.0, 0.5]]
    ]], dtype=np.float64)
    Y = np.array([[1.0, 0.0]], dtype=np.float64)

    return layers, criterion, X, Y


def run_numerical_verification():
    print("=" * 75)
    print("1. ĐỐI CHIẾU SỐ LIỆU TƯỜNG MINH VỚI TÀI LIỆU 4 (FORWARD & BACKWARD PASS)")
    print("=" * 75)
    layers, criterion, X, Y = build_numerical_proof_network()

    # Lưu kết quả từng tầng trong đúng 1 lượt Forward Pass duy nhất
    forwards = {}
    out = X
    for idx, layer in enumerate(layers):
        out = layer.forward(out)
        forwards[idx] = out

    loss, probs = criterion.forward(out, Y)

    print("[LƯỢT ĐI - FORWARD PASS]")
    print(f"  + Z_conv1 (Channel 0 & 1):\n{forwards[0][0]}")
    print(f"  + P1 (MaxPool1 2x2, stride=1):\n{forwards[2][0]}")
    print(f"  + X_flat (Sau Conv2 & Pool2): {forwards[6]}")
    print(f"  + A_fc1: {forwards[8]}")
    print(f"  + A_fc2: {forwards[10]}")
    print(f"  + Logits Z_fc3: {forwards[11]} (Tài liệu 4: [[0.1460, -0.1341]])")
    print(f"  + Softmax Y_hat: {probs} (Tài liệu 4: [[0.5696, 0.4304]])")
    print(f"  + Cross-Entropy Loss L = {loss:.6f} (Tài liệu 4: 0.562881)")

    # Lưu kết quả từng tầng trong lượt Backward Pass
    backwards = {}
    dout = criterion.backward()
    dZ_fc3 = dout.copy()
    for idx in reversed(range(len(layers))):
        dout = layers[idx].backward(dout)
        backwards[idx] = dout

    print("\n[LƯỢT VỀ - BACKWARD PASS]")
    print(f"  + dZ_fc3: {dZ_fc3}")
    print(f"  + dW_fc3:\n{layers[11].grads['W']}")
    print(f"  + dW_fc2:\n{layers[9].grads['W']}")
    print(f"  + dW_fc1:\n{layers[7].grads['W']}")
    print(f"  + dP1 (Lỗi truyền về trước MaxPool1):\n{backwards[3][0]}")
    print(f"  + dA_conv1 (Sau MaxUnpool1 cộng dồn cửa sổ chồng lấp):\n{backwards[2][0]}")
    print(f"  + db_conv1: {layers[0].grads['b']} (HTML đã đính chính: [0.0054, -0.0121])")
    print(f"  + Gradient Ảnh đầu vào dX (Channel 0):\n{dout[0, 0]}")
    print(f"  + Gradient Ảnh đầu vào dX (Channel 1):\n{dout[0, 1]}")


def run_gradient_check(epsilon: float = 1e-7, tolerance: float = 1e-7,
                       verbose: bool = True) -> list[dict]:
    """So sánh đạo hàm tại fixture cố định, trả kết quả và dừng nếu có nhóm lỗi.

    Fixture dùng epsilon nhỏ để không đổi nhánh ReLU hay vị trí argmax.
    Không diễn giải sai phân trung tâm tại điểm gãy ReLU/max bằng đạo hàm.
    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if verbose:
        print("\n" + "=" * 75)
        print(f"2. KIỂM THỬ NUMERICAL GRADIENT CHECKING (TIÊU CHUẨN SAI SỐ < {tolerance:g})")
        print("=" * 75)
    results = []
    layers, criterion, X, Y = build_numerical_proof_network()

    # Tính Gradient giải tích (Analytical Gradient)
    out = X
    for layer in layers:
        out = layer.forward(out)
    criterion.forward(out, Y)
    dout = criterion.backward()
    for layer in reversed(layers):
        dout = layer.backward(dout)
    dX_analytical = dout.copy()

    def forward_loss(x_in):
        h = x_in
        for l in layers:
            h = l.forward(h)
        loss_val, _ = criterion.forward(h, Y)
        return loss_val

    # 1. Kiểm tra toàn bộ Trọng số W và Bias b của các lớp
    layer_names = {0: "Conv1", 3: "Conv2", 7: "FC1", 9: "FC2", 11: "FC3"}
    for idx, name in layer_names.items():
        layer = layers[idx]
        for param_name in ['W', 'b']:
            param = layer.params[param_name]
            grad_analytical = layer.grads[param_name].copy()
            grad_numerical = np.zeros_like(param)

            it = np.nditer(param, flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                ix = it.multi_index
                orig_val = param[ix]

                param[ix] = orig_val + epsilon
                loss_plus = forward_loss(X)

                param[ix] = orig_val - epsilon
                loss_minus = forward_loss(X)

                param[ix] = orig_val
                grad_numerical[ix] = (loss_plus - loss_minus) / (2.0 * epsilon)
                it.iternext()

            numerator = np.linalg.norm(grad_analytical - grad_numerical)
            denominator = np.linalg.norm(grad_analytical) + np.linalg.norm(grad_numerical)
            rel_error = numerator / (denominator + 1e-15)

            passed = bool(np.isfinite(rel_error) and rel_error < tolerance)
            results.append({"name": f"{name}.d{param_name}",
                            "relative_error": float(rel_error), "passed": passed})
            if verbose:
                status = "PASS" if passed else "FAIL"
                print(f"  [*] {name:5s} - d{param_name:1s}: Relative Error = {rel_error:.3e} -> {status}")

    # 2. Kiểm tra Gradient của chính Ảnh đầu vào X (dX)
    grad_x_numerical = np.zeros_like(X)
    it_x = np.nditer(X, flags=['multi_index'], op_flags=['readwrite'])
    while not it_x.finished:
        ix = it_x.multi_index
        orig_val = X[ix]

        X[ix] = orig_val + epsilon
        loss_plus = forward_loss(X)

        X[ix] = orig_val - epsilon
        loss_minus = forward_loss(X)

        X[ix] = orig_val
        grad_x_numerical[ix] = (loss_plus - loss_minus) / (2.0 * epsilon)
        it_x.iternext()

    rel_error_x = np.linalg.norm(dX_analytical - grad_x_numerical) / (
        np.linalg.norm(dX_analytical) + np.linalg.norm(grad_x_numerical) + 1e-15
    )
    passed_x = bool(np.isfinite(rel_error_x) and rel_error_x < tolerance)
    results.append({"name": "Input.dX", "relative_error": float(rel_error_x), "passed": passed_x})
    if verbose:
        status_x = "PASS" if passed_x else "FAIL"
        print(f"  [*] Input - dX: Relative Error = {rel_error_x:.3e} -> {status_x}")
        print("=" * 75)
    failed = [result["name"] for result in results if not result["passed"]]
    if failed:
        raise AssertionError(f"Gradient check failed: {', '.join(failed)}")
    return results


def test_numerical_proof_gradients():
    """Pytest phải thực sự chạy kiểm chứng toàn bộ 59 tham số và 32 đầu vào."""
    results = run_gradient_check(verbose=False)
    assert len(results) == 11
    assert all(result["passed"] for result in results)


if __name__ == "__main__":
    # Windows terminal có thể mặc định cp1252, không in được log tiếng Việt.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_numerical_verification()
    run_gradient_check()