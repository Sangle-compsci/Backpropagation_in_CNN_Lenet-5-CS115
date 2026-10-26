import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from lenet5.layers import Conv2D, MaxPool2D, ReLU, Flatten, Dense
from lenet5.losses import SoftmaxCrossEntropy

np.set_printoptions(precision=4, suppress=True)


def build_numerical_proof_network():
    """Khởi tạo mạng với bộ số liệu thực nghiệm trong tài liệu học tập."""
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
    print("=" * 70)
    print("1. KIỂM CHỨNG SỐ LIỆU VỚI FILE THỰC NGHIỆM (FORWARD & BACKWARD)")
    print("=" * 70)
    layers, criterion, X, Y = build_numerical_proof_network()

    out = X
    for layer in layers:
        out = layer.forward(out)

    loss, probs = criterion.forward(out, Y)
    print(f"[+] Z_conv1:\n{layers[0].forward(X)[0]}")
    print(f"[+] P1 (MaxPool1 Output):\n{layers[2].forward(layers[1].forward(layers[0].forward(X)))[0]}")
    print(f"[+] X_flat: {layers[6].forward(layers[5].forward(layers[4].forward(layers[3].forward(layers[2].forward(layers[1].forward(layers[0].forward(X)))))))}")
    print(f"[+] Logits Z_fc3: {out}")
    print(f"[+] Softmax Y_hat: {probs}")
    print(f"[+] Cross-Entropy Loss L = {loss:.6f} (Kỳ vọng: 0.562881)")

    dout = criterion.backward()
    print(f"[+] dZ_fc3: {dout}")
    for layer in reversed(layers):
        dout = layer.backward(dout)
    print(f"[+] dW_fc3:\n{layers[-1].grads['W']}")
    print(f"[+] Gradient Ảnh đầu vào dX (Channel 0):\n{dout[0, 0]}")


def run_gradient_check(epsilon: float = 1e-7):
    print("\n" + "=" * 70)
    print("2. KIỂM THỬ NUMERICAL GRADIENT CHECKING (TIÊU CHUẨN < 1e-7)")
    print("=" * 70)
    layers, criterion, X, Y = build_numerical_proof_network()

    # Tính Gradient giải tích (Analytical Gradient)
    out = X
    for layer in layers:
        out = layer.forward(out)
    criterion.forward(out, Y)
    dout = criterion.backward()
    for layer in reversed(layers):
        dout = layer.backward(dout)

    def forward_loss(x_in):
        h = x_in
        for l in layers:
            h = l.forward(h)
        loss_val, _ = criterion.forward(h, Y)
        return loss_val

    # Kiểm tra từng lớp có tham số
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

            # Tính Relative Error theo công thức Mục 5
            numerator = np.linalg.norm(grad_analytical - grad_numerical)
            denominator = np.linalg.norm(grad_analytical) + np.linalg.norm(grad_numerical)
            rel_error = numerator / (denominator + 1e-15)

            status = "PASS (HOÀN HẢO)" if rel_error < 1e-7 else "FAIL"
            print(f"[*] {name:5s} - d{param_name}: Relative Error = {rel_error:.3e} -> {status}")


if __name__ == "__main__":
    run_numerical_verification()
    run_gradient_check()