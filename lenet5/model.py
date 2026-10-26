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

    def save_weights(self, filepath: str) -> None:
        weight_dict = {}
        for idx, layer in enumerate(self.layers):
            for k, val in layer.params.items():
                weight_dict[f"layer_{idx}_{k}"] = val
        np.savez(filepath, **weight_dict)

    def load_weights(self, filepath: str) -> None:
        data = np.load(filepath)
        for idx, layer in enumerate(self.layers):
            for key in data.files:
                prefix = f"layer_{idx}_"
                if key.startswith(prefix):
                    param_name = key[len(prefix):]
                    layer.params[param_name] = data[key]
                    if isinstance(layer, Dense) and param_name == 'W':
                        layer.in_features = data[key].shape[0]