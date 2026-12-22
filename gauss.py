
import cv2
import numpy as np
import os

def add_gaussian_noise(image_path, output_path, sigma=5):
    # 读取图像
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    # 生成均值为0、标准差为sigma的高斯噪声
    noise = np.random.normal(0, sigma, img.shape)

    # 添加噪声并限制像素范围
    noisy_img = img.astype(np.float32) + noise
    noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

    # 保存图像
    cv2.imwrite(output_path, noisy_img)

    print(f"加噪完成: {output_path}")


if __name__ == "__main__":
    add_gaussian_noise(
        image_path="./data/raw/celebdf/Celeb_V2/Test/fake/id11_id7_0000_face_1344.jpg",
        output_path="noisy.png",
        sigma=5
    )
