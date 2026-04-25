import cv2
import numpy as np
import os


def apply_gaussian_blur(image, kernel_size):
    """模拟前向散射造成的细节丢失"""
    if kernel_size[0] == 0:
        return image
    return cv2.GaussianBlur(image, kernel_size, 0)


def apply_optical_haze(image, haze_weight, haze_color=(170, 210, 190)):
    """
    核心修改：模拟后向散射造成的对比度下降和雾化效应
    haze_weight: 雾化程度 (0 到 1)，值越大，对比度越低，越浑浊
    haze_color: 模拟的悬浮物/水体颜色，默认为偏灰绿色的海水 BGR格式
    """
    if haze_weight == 0:
        return image

    # 创建一层与原图大小相同的纯色“水雾层”
    haze_layer = np.full(image.shape, haze_color, dtype=np.uint8)

    # 按照权重将原图与水雾层融合： I(x) = J(x)*(1-w) + A*w
    blended = cv2.addWeighted(image, 1 - haze_weight, haze_layer, haze_weight, 0)
    return blended


def apply_salt_and_pepper_noise(image, prob):
    """模拟大颗粒悬浮物遮挡"""
    if prob == 0:
        return image
    noisy_image = np.copy(image)
    row, col, ch = noisy_image.shape
    rand_matrix = np.random.rand(row, col)
    # 水下悬浮物反光
    noisy_image[rand_matrix < (prob / 2)] = [220, 230, 220]
    # 遮挡
    noisy_image[rand_matrix > 1 - (prob / 2)] = [30, 40, 30]
    return noisy_image


def generate_scientifically_degraded_dataset(input_dir, output_dir, level_params):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
    image_paths = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.lower().endswith(valid_extensions)
    ]

    if not image_paths:
        print(f"⚠️ 警告：在 {input_dir} 中没有找到图片！")
        return

    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # 按照光学物理过程叠加：先加颗粒遮挡，再模糊，最后被整片水雾覆盖
        img_noisy = apply_salt_and_pepper_noise(img, prob=level_params['noise_prob'])
        img_blurred = apply_gaussian_blur(img_noisy, kernel_size=level_params['blur_kernel'])

        # 应用新的雾化融合函数取代降亮度
        img_final = apply_optical_haze(img_blurred, haze_weight=level_params['haze_weight'])

        save_path = os.path.join(output_dir, img_name)
        cv2.imwrite(save_path, img_final)

    print(f"✅ 已完成 {len(image_paths)} 张图片的退化处理，保存在: {output_dir}")


if __name__ == "__main__":
    INPUT_TEST_DIR = "dataset/bvn/images/test"  # 你的测试集原图路径

    # 重新定义的退化等级，采用 haze_weight (对比度丧失程度) 替代亮度下降
    DEGRADATION_LEVELS = {
        "Level_1": {"blur_kernel": (3, 3), "haze_weight": 0.05, "noise_prob": 0.005},
        "Level_2": {"blur_kernel": (5, 5), "haze_weight": 0.1, "noise_prob": 0.01},
        "Level_3": {"blur_kernel": (9, 9), "haze_weight": 0.15, "noise_prob": 0.015},
        "Level_4": {"blur_kernel": (15, 15), "haze_weight": 0.2, "noise_prob": 0.02}
    }

    for level_name, params in DEGRADATION_LEVELS.items():
        print(f"正在生成 {level_name} 光学退化数据集...")
        OUTPUT_TEST_DIR = f"dataset/bvn/images/test_{level_name}"
        generate_scientifically_degraded_dataset(INPUT_TEST_DIR, OUTPUT_TEST_DIR, params)