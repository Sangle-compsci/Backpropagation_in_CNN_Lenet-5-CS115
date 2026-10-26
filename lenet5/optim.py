import numpy as np
from typing import List, Dict
from .layers import Layer


class Optimizer:
    def __init__(self, layers: List[Layer], lr: float = 0.01) -> None:
        self.layers = layers
        self.lr = lr

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent hỗ trợ Momentum, L2 Weight Decay & Lazy Layers."""
    def __init__(
        self,
        layers: List[Layer],
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0
    ) -> None:
        super().__init__(layers, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities: List[Dict[str, np.ndarray]] = [{} for _ in self.layers]

    def step(self) -> None:
        for layer, v in zip(self.layers, self.velocities):
            for k, param in layer.params.items():
                # Cấp phát động bộ nhớ vận tốc nếu tham số vừa được Lazy Init
                if k not in v:
                    v[k] = np.zeros_like(param)

                grad = layer.grads[k]
                if k == 'W' and self.weight_decay > 0:
                    grad = grad + self.weight_decay * param

                v[k] = self.momentum * v[k] - self.lr * grad
                layer.params[k] += v[k]


class Adam(Optimizer):
    """Thuật toán tối ưu hóa Adam hỗ trợ hoàn toàn Lazy Initialization."""
    def __init__(
        self,
        layers: List[Layer],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8
    ) -> None:
        super().__init__(layers, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: List[Dict[str, np.ndarray]] = [{} for _ in self.layers]
        self.v: List[Dict[str, np.ndarray]] = [{} for _ in self.layers]

    def step(self) -> None:
        self.t += 1
        for layer, m_l, v_l in zip(self.layers, self.m, self.v):
            for k, param in layer.params.items():
                # Cấp phát động mô-men bậc 1 và bậc 2 cho các tham số Lazy
                if k not in m_l:
                    m_l[k] = np.zeros_like(param)
                    v_l[k] = np.zeros_like(param)

                g = layer.grads[k]
                m_l[k] = self.beta1 * m_l[k] + (1.0 - self.beta1) * g
                v_l[k] = self.beta2 * v_l[k] + (1.0 - self.beta2) * (g ** 2)

                m_hat = m_l[k] / (1.0 - self.beta1 ** self.t)
                v_hat = v_l[k] / (1.0 - self.beta2 ** self.t)

                layer.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)