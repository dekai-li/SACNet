import numpy as np
import pandas as pd
from skimage.morphology import reconstruction
from sklearn.preprocessing import QuantileTransformer
import torch

def first_step(X, orgin, numComponents):
    """
    执行ETR方法的第一步：计算协方差矩阵，进行特征分解，并将数据投影到前'numComponents'个主成分上。
    """
    # 计算相关矩阵和协方差矩阵
    correlation_matrix = np.corrcoef(orgin.T)
    covariance_matrix = np.cov(X.T)  # 结果是一个半正定矩阵

    # 从协方差矩阵中减去相关矩阵
    final_matrix = covariance_matrix - correlation_matrix

    # 对协方差矩阵进行特征值分解
    eigen_values, eigen_vectors = np.linalg.eig(final_matrix)

    # 处理可能的零特征值，避免除以零
    eigen_values = np.nan_to_num(eigen_values, nan=1e-10)

    # 计算每个主成分的方差贡献率
    variance_explained = [(i / sum(eigen_values)) * 100 for i in eigen_values]
    cumulative_variance_explained = np.cumsum(variance_explained)

    # 投影数据到前'numComponents'个主成分
    projection_matrix = (eigen_vectors.T[:][:numComponents]).T
    X_w = X.dot(projection_matrix)  # 使用投影矩阵转换数据

    return X_w


def extract_pixels(X, y):
    """
    将高光谱图像数据和标签转换为DataFrame，以便于后续处理。
    """
    q = X.reshape(-1, X.shape[2])
    df = pd.DataFrame(data=q)
    df = pd.concat([df, pd.DataFrame(data=y.ravel())], axis=1)
    df.columns = [f'band{i}' for i in range(1, 1 + X.shape[2])] + ['class']
    return df


def ETR(X1, y1, band_no, status='max', min_no=1, numComponents=15):
    """
    ETR（增强变换和重构）方法，用于特征提取和降维。
    """
    try:
        # 第一步：提取像素并准备数据
        df = extract_pixels(X1, y1)
        X = df.iloc[:, :-1]  # 提取特征（不包括标签列）
        y = df.iloc[:, -1]   # 提取标签

        # 第二步：应用first_step进行降维
        X = first_step(X, X.iloc[:, :], numComponents)

        # 第三步：应用变换（最大值或均值）
        X_mean = X
        if status == 'max':
            X_mean['mean'] = X_mean.max(axis=1) * min_no
        elif status == 'mean':
            X_mean['mean'] = X_mean.mean(axis=1)
        else:
            raise ValueError("无效的status参数，请使用'max'或'mean'。")

        # 第四步：创建重构的种子
        Avr = [X_mean['mean']]
        rep_Avr = np.repeat(Avr, numComponents)
        rep_Avr = np.reshape(rep_Avr, (-1, numComponents))
        main_X = X.iloc[:, :-1]
        seed = main_X - rep_Avr

        # 第五步：应用重构
        dilated = reconstruction(seed.values, main_X.values)

        # 第六步：使用Quantile Transformer进行标准化
        scaler = QuantileTransformer(n_quantiles=15, random_state=0, output_distribution='normal')
        scaler = scaler.fit_transform(dilated)

    except Exception as e:
        print(f"ETR处理过程中发生错误：{e}")
        return None, None

    return scaler, y
