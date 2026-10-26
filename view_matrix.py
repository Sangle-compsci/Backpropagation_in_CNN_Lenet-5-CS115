import numpy as np
from train_mnist import download_and_parse_mnist

def print_image_matrix(index: int = 0):
    print("Đang nạp dữ liệu...")
    X_train, y_train, _, _ = download_and_parse_mnist()
    
    # Trích xuất ma trận 28x28 của bức ảnh tại vị trí 'index' (Kênh màu 0)
    img_matrix = X_train[index, 0, :, :]
    label = y_train[index]
    
    # Chuyển đổi dữ liệu (0.0 -> 1.0) về lại dải số nguyên (0 -> 255) để dễ đọc
    img_matrix_int = (img_matrix * 255).astype(int)
    
    print(f"\n[+] Bức ảnh tại vị trí index = {index} có nhãn là: {label}")
    print(f"[+] Kích thước ma trận đầu vào (H_in, W_in): {img_matrix_int.shape}")
    print("=" * 115)
    
    # In từng hàng của ma trận
    for row in img_matrix_int:
        # Nếu giá trị là 0, in dấu chấm. Nếu > 0, in con số với độ rộng 3 ký tự
        row_str = " ".join([f"{val:3d}" if val > 0 else "  ." for val in row])
        print(row_str)
        
    print("=" * 115)
    print("Đây chính là ma trận X đầu vào sẽ được đưa vào hàm im2col() để nhân với trọng số W!")

if __name__ == "__main__":
    # Bạn có thể đổi index thành 1, 2, 3... để xem các bức ảnh và ma trận khác nhau
    print_image_matrix(index=0)