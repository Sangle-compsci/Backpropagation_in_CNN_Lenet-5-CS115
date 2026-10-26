import numpy as np
from typing import Tuple


def get_im2col_indices(
    x_shape: Tuple[int, int, int, int],
    field_height: int,
    field_width: int,
    padding: int = 0,
    stride: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính toán ma trận chỉ số (indices) cho phép biến đổi im2col và col2im."""
    N, C, H, W = x_shape
    out_height = (H + 2 * padding - field_height) // stride + 1
    out_width = (W + 2 * padding - field_width) // stride + 1

    i0 = np.repeat(np.arange(field_height), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height), out_width)

    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width), out_height)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), field_height * field_width).reshape(-1, 1)

    return k, i, j


def im2col(
    x: np.ndarray,
    field_height: int,
    field_width: int,
    padding: int = 0,
    stride: int = 1
) -> np.ndarray:
    """
    Biến đổi Tensor ảnh 4D (N, C, H, W) thành Ma trận 2D X_col.
    Kích thước đầu ra: (C * k * k, N * H_out * W_out)
    """
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')

    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)
    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    # Chuyển trục để ghép tất cả cửa sổ trượt của N mẫu thành các cột
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    return cols


def col2im(
    cols: np.ndarray,
    x_shape: Tuple[int, int, int, int],
    field_height: int,
    field_width: int,
    padding: int = 0,
    stride: int = 1
) -> np.ndarray:
    """
    Thuật toán cộng dồn ngược từ ma trận 2D dX_col về Tensor 4D dX (N, C, H, W).
    Xử lý chính xác các vùng cửa sổ trượt chồng lấp (overlapping windows).
    """
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)

    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)
    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)

    # Cộng dồn gradient tại các tọa độ chồng lấp
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)

    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]