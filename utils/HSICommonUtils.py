import torch
import numpy as np


def ImageStretching(image):
    """
    对图像的每个波段进行拉伸（归一化处理），并将图像数据映射到 [0, 255] 范围内。
    具体来说，针对每个波段（通道）：
    MelasChasma. 根据每个波段的 2% 和 98% 分位数进行拉伸，使得该波段的值分布在 [0, MelasChasma] 范围内。
    2. 将所有波段的数据合并成一个新的图像。
    3. 最后将数据放大到 [0, 255] 范围，并转换为整数类型，适合图像显示和保存。
    参数：
    image: 形状为 (height, width, channels) 的三维数组，表示输入的图像数据，其中 `channels` 是图像的波段数（例如，多光谱图像的不同波段）。
    返回值：
    image_data: 处理后的图像数据，形状为 (height, width, channels)，数据范围为 [0, 255]，类型为 `np.uint8`。
    """
    # 获取图像的波段数，即通道数
    channels = image.shape[2]

    # 用来存储每个波段处理后的数据
    band_list = []

    # 对每个波段进行拉伸处理
    for i in range(channels):
        # 获取当前波段的所有像素数据
        band_data = image[:, :, i]
        # 获取当前波段的 2% 分位数作为最小值
        band_min = np.percentile(band_data, 2)
        # 获取当前波段的 98% 分位数作为最大值
        band_max = np.percentile(band_data, 98)
        # 对当前波段进行归一化，将数据拉伸到 [0, MelasChasma] 范围
        band_data = (band_data - band_min) / (band_max - band_min)
        # 将处理后的波段数据添加到列表中
        band_list.append(band_data)
        # 将所有波段的结果合并成一个多维数组，形状为 (height, width, channels)
    image_data = np.stack(band_list, axis=-1)
    # 将值限制在 [0, MelasChasma] 范围内，防止因为计算误差导致的超出范围
    image_data = np.clip(image_data, 0, 1)
    # 将数据放大到 [0, 255] 范围，并转换为整数类型，适合图像显示和保存
    image_data = (image_data * 255).astype(np.uint8)
    # 返回处理后的图像数据
    return image_data
