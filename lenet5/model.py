import numpy as np
from typing import List, Tuple
from .layers import Layer, Conv2D, MaxPool2D, ReLU, Flatten, Dense
from .losses import SoftmaxCrossEntropy


class ModernLeNet5:
    """
    Kiến trúc Modern LeNet-5 sử dụng cơ chế Lazy Initialization.
    Tự động thích ứng với mọi kích thước không gian ảnh đầu vào (28x28, 32x32, 64x64,...).
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 10) -> None:
        self.layers: List[Layer] = [
            Conv2D(in_channels, 6, kernel_size=5, stride=1, padding=2),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),

            Conv2D(6, 16, kernel_size=5, stride=1, padding=0),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),

            Flatten(),
            Dense(120),          # Lazy FC1: Tự động nhận diện D_in = C2 * Hp2 * Wp2
            ReLU(),
            Dense(84),           # Lazy FC2: Tự động nhận diện D1 = 120
            ReLU(),
            Dense(num_classes)   # Lazy FC3: Tự động nhận diện D2 = 84
        ]
        self.criterion = SoftmaxCrossEntropy()

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def compute_loss_and_backward(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
        logits = self.forward(x)
        loss, probs = self.criterion.forward(logits, y)

        dout = self.criterion.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)

        return loss, probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits = self.forward(x)
        return np.argmax(logits, axis=1)

    def summary(self, input_shape: Tuple[int, int, int, int] = (64, 1, 28, 28)) -> str:
        """
        Khởi chạy 1 luồng dummy forward để kích hoạt Lazy Layers và in bảng tổng kết
        kích thước Tensor cùng số lượng tham số học được (Trainable Parameters) tại mỗi tầng.
        """
        dummy_x = np.zeros(input_shape, dtype=np.float64)
        lines = []
        header = f"{'Idx':>3} | {'Layer Type':<15} | {'Output Shape':<22} | {'Param Shapes (W, b)':<28} | {'Params #':>10}"
        sep = "=" * len(header)
        lines.append(sep)
        lines.append(header)
        lines.append("-" * len(header))

        out = dummy_x
        total_params = 0
        for idx, layer in enumerate(self.layers):
            out = layer.forward(out)
            layer_name = layer.__class__.__name__
            out_shape_str = str(out.shape)

            if layer.params:
                w_shape = str(layer.params['W'].shape) if 'W' in layer.params else "-"
                b_shape = str(layer.params['b'].shape) if 'b' in layer.params else "-"
                param_shapes_str = f"W:{w_shape}, b:{b_shape}"
                num_p = sum(p.size for p in layer.params.values())
            else:
                param_shapes_str = "-"
                num_p = 0

            total_params += num_p
            lines.append(f"{idx:>3} | {layer_name:<15} | {out_shape_str:<22} | {param_shapes_str:<28} | {num_p:>10,d}")

        lines.append(sep)
        lines.append(f"Tổng số tham số huấn luyện (Total Trainable Parameters): {total_params:,d}")
        lines.append(sep)
        return "\n".join(lines)

    def _validate_weights(self, weight_dict: dict) -> None:
        """Kiểm tra đủ toàn bộ tham số trước khi lưu hoặc thay đổi mô hình."""
        trainable = [(idx, layer) for idx, layer in enumerate(self.layers)
                     if isinstance(layer, (Conv2D, Dense))]
        expected_keys = {f"layer_{idx}_{name}" for idx, _ in trainable for name in ("W", "b")}
        if set(weight_dict) != expected_keys:
            missing = sorted(expected_keys - set(weight_dict))
            extra = sorted(set(weight_dict) - expected_keys)
            raise ValueError(f"Invalid checkpoint keys: missing={missing}, unexpected={extra}")

        previous_dense_width = None
        conv_channels = None
        for idx, layer in trainable:
            W = weight_dict[f"layer_{idx}_W"]
            b = weight_dict[f"layer_{idx}_b"]
            for name, value in (("W", W), ("b", b)):
                if value.dtype.kind != "f" or not np.all(np.isfinite(value)):
                    raise ValueError(f"layer_{idx}_{name} must contain finite floating-point values")
            if isinstance(layer, Conv2D):
                expected_W = (layer.out_channels, layer.in_channels, layer.k, layer.k)
                expected_b = (layer.out_channels,)
                conv_channels = layer.out_channels
            else:
                # FC1 còn lazy nhận D_in từ checkpoint; FC2/FC3 phải nối đúng tầng trước.
                if W.ndim != 2 or W.shape[0] <= 0:
                    raise ValueError(f"Invalid weight shape for Dense layer {idx}: {W.shape}")
                input_width = previous_dense_width or layer.in_features or W.shape[0]
                if previous_dense_width is None and W.shape[0] % conv_channels != 0:
                    raise ValueError(f"Dense layer {idx} input width is incompatible with convolution channels")
                expected_W = (input_width, layer.out_features)
                expected_b = (layer.out_features,)
                previous_dense_width = layer.out_features
            if W.shape != expected_W or b.shape != expected_b:
                raise ValueError(
                    f"Invalid shapes for layer {idx}: W={W.shape}, b={b.shape}; "
                    f"expected W={expected_W}, b={expected_b}"
                )

    def save_weights(self, filepath: str) -> None:
        weight_dict = {}
        for idx, layer in enumerate(self.layers):
            for k, val in layer.params.items():
                weight_dict[f"layer_{idx}_{k}"] = val
        self._validate_weights(weight_dict)
        np.savez(filepath, **weight_dict)

    def load_weights(self, filepath: str) -> None:
        """Nạp định dạng NPZ cũ; checkpoint lỗi không được làm đổi bất kỳ tầng nào."""
        with np.load(filepath, allow_pickle=False) as data:
            weight_dict = {key: data[key] for key in data.files}
        self._validate_weights(weight_dict)

        # Chỉ cập nhật sau khi cả tệp đã đọc và xác thực thành công.
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, (Conv2D, Dense)):
                layer.params.update({name: weight_dict[f"layer_{idx}_{name}"] for name in ("W", "b")})
                if isinstance(layer, Dense):
                    layer.in_features = layer.params["W"].shape[0]