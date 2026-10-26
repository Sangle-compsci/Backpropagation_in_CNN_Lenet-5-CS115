import numpy as np
from typing import Dict, Optional, Tuple
from .im2col import im2col, col2im


class Layer:
    """Lớp cơ sở (Abstract Base Class) cho tất cả các tầng trong mạng."""
    def __init__(self) -> None:
        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Conv2D(Layer):
    """
    Lớp Tích chập 2D (Convolutional Layer) thực thi qua phép nhân GEMM (im2col/col2im).
    - Forward:  Z_col = W_row @ X_col + b
    - Backward: dW_row = delta_col @ X_col.T
                db = sum(delta_col)
                dX = col2im(W_row.T @ delta_col)
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.s = stride
        self.p = padding

        # Khởi tạo trọng số He Initialization (tối ưu cho hàm kích hoạt ReLU)
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.params['W'] = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.params['b'] = np.zeros(out_channels, dtype=np.float64)

        self.cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        H_out = (H + 2 * self.p - self.k) // self.s + 1
        W_out = (W + 2 * self.p - self.k) // self.s + 1

        # 1. Biến đổi im2col cho X: (C_in * k * k, H_out * W_out * N)
        X_col = im2col(x, self.k, self.k, padding=self.p, stride=self.s)
        # 2. Duỗi phẳng trọng số W: (C_out, C_in * k * k)
        W_row = self.params['W'].reshape(self.out_channels, -1)

        # 3. Phép nhân ma trận GEMM: Z_col = W_row @ X_col + b
        Z_col = W_row @ X_col + self.params['b'].reshape(-1, 1)

        # 4. Reshape về lại Tensor 4D: (N, C_out, H_out, W_out)
        out = Z_col.reshape(self.out_channels, H_out, W_out, N).transpose(3, 0, 1, 2)
        self.cache = (x, X_col)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x, X_col = self.cache
        N, C, H, W = x.shape

        # 1. Trải phẳng dout (dZ) thành ma trận delta_col: (C_out, H_out * W_out * N)
        delta_col = dout.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)

        # 2. Gradient Trọng số: dW_row = delta_col @ X_col.T
        dW_row = delta_col @ X_col.T
        self.grads['W'] = dW_row.reshape(self.params['W'].shape)

        # 3. Gradient Bias: tổng theo các cột của delta_col
        self.grads['b'] = np.sum(delta_col, axis=1)

        # 4. Truyền lỗi lùi về đầu vào: dX_col = W_row.T @ delta_col -> col2im
        W_row = self.params['W'].reshape(self.out_channels, -1)
        dX_col = W_row.T @ delta_col
        dx = col2im(dX_col, x.shape, self.k, self.k, padding=self.p, stride=self.s)
        return dx


class MaxPool2D(Layer):
    """
    Lớp Hạ mẫu Cực đại (Max Pooling 2D) hỗ trợ lưu vết Max Mask cho Unpooling.
    Hoạt động chính xác cho cả cửa sổ trượt tách biệt (s=2) lẫn chồng lấp (s=1).
    """
    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.s = stride
        self.cache: Optional[Tuple[Tuple[int, ...], np.ndarray, np.ndarray]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        H_out = (H - self.pool_size) // self.s + 1
        W_out = (W - self.pool_size) // self.s + 1

        # Gộp N và C để áp dụng im2col độc lập trên từng kênh màu
        x_reshaped = x.reshape(N * C, 1, H, W)
        X_col = im2col(x_reshaped, self.pool_size, self.pool_size, padding=0, stride=self.s)

        # Tìm vị trí cực đại (Max Mask) trên mỗi cột cửa sổ trượt
        max_idx = np.argmax(X_col, axis=0)
        out = X_col[max_idx, np.arange(max_idx.size)]

        # Reshape về (N, C, H_out, W_out)
        out = out.reshape(H_out, W_out, N, C).transpose(2, 3, 0, 1)
        self.cache = (x.shape, X_col, max_idx)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x_shape, X_col, max_idx = self.cache
        N, C, H, W = x_shape

        # Khởi tạo ma trận 0 và bắn lỗi về đúng vị trí đạt Max (Max Unpooling)
        dX_col = np.zeros_like(X_col)
        dout_flat = dout.transpose(2, 3, 0, 1).ravel()
        dX_col[max_idx, np.arange(max_idx.size)] = dout_flat

        # Dùng col2im để cộng dồn lỗi (hỗ trợ cả trường hợp stride=1 chồng lấp)
        dx = col2im(dX_col, (N * C, 1, H, W), self.pool_size, self.pool_size, padding=0, stride=self.s)
        return dx.reshape(x_shape)


class ReLU(Layer):
    """
    Hàm kích hoạt ReLU:
    - Forward:  A = max(0, Z)
    - Backward: dZ = dA * I(Z > 0) (Phép nhân từng phần tử Hadamard)
    """
    def __init__(self) -> None:
        super().__init__()
        self.mask: Optional[np.ndarray] = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        self.mask = (z > 0)
        return np.where(self.mask, z, 0.0)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask


class Flatten(Layer):
    """Duỗi phẳng Tensor 4D (N, C, H, W) thành Ma trận 2D (N, D_in) và ngược lại."""
    def __init__(self) -> None:
        super().__init__()
        self.orig_shape: Optional[Tuple[int, ...]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.orig_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout.reshape(self.orig_shape)


class Dense(Layer):
    """
    Lớp Kết nối Đầy đủ (Fully Connected / Linear Layer) hỗ trợ Lazy Initialization:
    - Dùng Dense(out_features): Tự động suy luận in_features (D_in) ở lượt forward đầu tiên.
    - Dùng Dense(in_features, out_features): Khởi tạo tường minh ngay lập tức.
    """
    def __init__(self, in_or_out_features: int, out_features: Optional[int] = None) -> None:
        super().__init__()
        if out_features is None:
            # Chế độ Lazy: chỉ biết trước số nơ-ron đầu ra
            self.in_features: Optional[int] = None
            self.out_features: int = in_or_out_features
        else:
            # Chế độ Explicit: biết cả chiều đầu vào và đầu ra
            self.in_features = in_or_out_features
            self.out_features = out_features
            self._init_weights(self.in_features)

        self.params['b'] = np.zeros(self.out_features, dtype=np.float64)
        self.x: Optional[np.ndarray] = None

    def _init_weights(self, in_features: int) -> None:
        """Khởi tạo ma trận trọng số W theo chuẩn He Initialization."""
        self.in_features = in_features
        scale = np.sqrt(2.0 / in_features)
        self.params['W'] = np.random.randn(in_features, self.out_features) * scale

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Khởi tạo lười (Lazy Init) ngay khi thấy chiều D_in của dữ liệu đầu vào
        if 'W' not in self.params:
            self._init_weights(x.shape[1])

        self.x = x
        return x @ self.params['W'] + self.params['b']

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.grads['W'] = self.x.T @ dout
        self.grads['b'] = np.sum(dout, axis=0)
        return dout @ self.params['W'].T