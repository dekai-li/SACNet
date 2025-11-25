import os
import numpy as np
import torch
import torch.utils.data as Data # 导入用于数据处理的库
from sklearn import preprocessing # 导入sklearn库的预处理模块
from sklearn.decomposition import PCA # 导入PCA（主成分分析）降维算法
import scipy.io as sio # 导入用于加载 .mat 文件的库（Matlab 文件）


def applyPCA(X, numComponents=75): # 定义一个函数应用PCA（主成分分析）对数据进行降维
    newX = np.reshape(X, (-1, X.shape[2]))     # 将数据 X 转换为二维数组 (-MelasChasma, X.shape[2])，-MelasChasma 表示根据其他维度自动计算该维度大小
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX) # 对数据进行 PCA 降维
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents)) # 将降维后的数据重新调整为原来的形状（保留行列和降维后的特征维度）
    print('PCA:',newX.shape)
    return newX  # 返回降维后的数据

# 定义一个函数加载数据，根据数据集名称加载不同的数据和标签
def load_data(data_set_name, data_path='./data'):
    # 判断传入的数据集名称，加载对应的数据和标签
    if data_set_name == 'UP':
        data = sio.loadmat(os.path.join(data_path, 'UP', 'PaviaU.mat'))['paviaU']
        labels = sio.loadmat(os.path.join(data_path, 'UP', 'PaviaU_gt.mat'))['paviaU_gt']
    elif data_set_name == 'Houston':
        data = sio.loadmat(os.path.join(data_path, 'Houston', '2013Houston.mat'))['houston']
        labels = sio.loadmat(os.path.join(data_path, 'Houston', '2013Houston_GT.mat'))['houston_gt']
    elif data_set_name == 'HongHu':
        data = sio.loadmat(os.path.join(data_path, 'HongHu', 'WHU_Hi_HongHu.mat'))['WHU_Hi_HongHu']
        labels = sio.loadmat(os.path.join(data_path, 'HongHu', 'WHU_Hi_HongHu_gt.mat'))['WHU_Hi_HongHu_gt']
    elif data_set_name == 'LongKou':
        data = sio.loadmat(os.path.join(data_path, 'LongKou', 'WHU_Hi_LongKou.mat'))['WHU_Hi_LongKou']
        labels = sio.loadmat(os.path.join(data_path, 'LongKou', 'WHU_Hi_LongKou_gt.mat'))['WHU_Hi_LongKou_gt']
    elif data_set_name == 'indian':
        data = sio.loadmat(os.path.join(data_path, 'indian', 'Indian_pines_corrected.mat'))['indian_pines_corrected']
        labels = sio.loadmat(os.path.join(data_path, 'indian', 'Indian_pines_gt.mat'))['indian_pines_gt']
    elif data_set_name == 'Salinas':
        data = sio.loadmat(os.path.join(data_path, 'Salinas', 'Salinas.mat'))['salinas']
        labels = sio.loadmat(os.path.join(data_path, 'Salinas', 'Salinas_gt.mat'))['salinas_gt']
    elif data_set_name == 'Botswana':
        data = sio.loadmat(os.path.join(data_path, 'Botswana', 'Botswana.mat'))['Botswana']
        labels = sio.loadmat(os.path.join(data_path, 'Botswana', 'Botswana_gt.mat'))['Botswana_gt']
    elif data_set_name == 'HanChuan':
        data = sio.loadmat(os.path.join(data_path, 'HanChuan', 'WHU_Hi_HanChuan.mat'))['WHU_Hi_HanChuan']
        labels = sio.loadmat(os.path.join(data_path, 'HanChuan', 'WHU_Hi_HanChuan_gt.mat'))['WHU_Hi_HanChuan_gt']
    elif data_set_name == 'XuZhou':
        data = sio.loadmat(os.path.join(data_path, 'XuZhou', 'xuzhou.mat'))['xuzhou']
        labels = sio.loadmat(os.path.join(data_path, 'XuZhou', 'xuzhou_gt.mat'))['xuzhou_gt']
    elif data_set_name == 'Pavia':
        data = sio.loadmat(os.path.join(data_path, 'Pavia', 'Pavia.mat'))['pavia']
        labels = sio.loadmat(os.path.join(data_path, 'Pavia', 'Pavia_gt.mat'))['pavia_gt']
    elif data_set_name == 'MelasChasma':
        data = sio.loadmat(os.path.join(data_path, 'MelasChasma', 'MelasChasma.mat'))['MelasChasma']
        labels = sio.loadmat(os.path.join(data_path, 'MelasChasma', 'MelasChasma_train_gt.mat'))['MelasChasma_gt']
    return data, labels # 返回加载的数据和标签

# def standardization(data):
#     height, width, bands = data.shape # 获取输入数据的维度，分别为高度、宽度和波段数
#     # 将输入的三维数据展平成二维数组，形状为 (height * width, bands) # 这里的目的是将每个像素的每个波段视为一个特征，进行标准化处理
#     data = np.reshape(data, [height * width, bands])
#     # 使用 StandardScaler 对数据进行标准化处理 # fit_transform 先计算数据的均值和标准差，然后进行标准化处理
#     data = preprocessing.StandardScaler().fit_transform(data)
#     data = np.reshape(data, [height, width, bands]) # 将标准化后的数据重新恢复为三维数组（恢复原始的图像结构），形状为 (height, width, bands)
#     return data # 返回标准化后的数据
#
# # 使用 np.lib.pad 函数对输入数据进行零填充 # patch_length：需要填充的长度，通常是卷积核大小的一半，决定了填充的厚度
# def data_pad_zero(data, patch_length):
#     data_padded = np.lib.pad(data,
#                              ((patch_length, patch_length),  # 高度方向填充 patch_length 个零
#                               (patch_length, patch_length),  # 宽度方向填充 patch_length 个零
#                               (0, 0)),  # 波段方向不填充
#                              'constant',  # 填充方式为常数填充，即填充零
#                              constant_values=0)  # 填充值为零
#     return data_padded # 返回填充后的数据
#
#
def sampling(ratio_list, num_list, gt_reshape, class_count, Flag):
    """
    对数据进行分层抽样，生成训练集、验证集和测试集的样本索引列表。
    参数说明：
    ratio_list: 列表，指定每一类的训练集和验证集的比例。格式为 [训练集比例, 验证集比例]。
    num_list: 列表，指定每一类的训练集和验证集的样本数。格式为 [训练集样本数, 验证集样本数]。
    gt_reshape: 一维数组，图像的标签（Ground Truth）数据，表示每个像素点所属的类别。
    class_count: 整数，类别的数量。
    Flag: 标志位，控制采样方式：
        - Flag == 0 表示按照比例（比例法）划分数据；
        - Flag == MelasChasma 表示按照固定数量（数量法）划分数据。
    返回值：
    train_label_index_list: 训练集样本的索引列表。
    val_label_index_list: 验证集样本的索引列表。
    test_label_index_list: 测试集样本的索引列表。
    all_label_index_list: 所有样本的索引列表。
    """
    # 初始化字典和列表，用于存储每个类别的索引
    all_label_index_dict, train_label_index_dict, val_label_index_dict, test_label_index_dict = {}, {}, {}, {}
    all_label_index_list, train_label_index_list, val_label_index_list, test_label_index_list = [], [], [], []

    # 遍历每个类别（cls表示类别编号）
    for cls in range(class_count):
        cls_index = np.where(gt_reshape == cls + 1)[0] # 获取当前类别的所有像素索引
        all_label_index_dict[cls] = list(cls_index) # 将类别的所有索引存储在字典中
        np.random.shuffle(cls_index) # 打乱该类别的索引顺序
        # 根据标志位Flag选择不同的采样方式
        if Flag == 0:  # 按照每类样本的比例划分训练集和验证集
            # 计算训练集和验证集的样本数量，并保证每类至少有3个训练样本和1个验证样本
            train_index_flag = max(int(ratio_list[0] * len(cls_index)), 3)  # 训练集样本数量
            val_index_flag = max(int(ratio_list[1] * len(cls_index)), 1)  # 验证集样本数量
        elif Flag == 1:  # 按照每类样本的固定数量划分
            # 如果该类别的样本数超过指定的训练样本数，使用固定数量，否则使用15个样本
            if len(cls_index) > num_list[0]:
                train_index_flag = num_list[0]
            else:
                train_index_flag = 15  # 每个类别的训练样本数最少为15
            val_index_flag = num_list[1]  # 验证集样本数由num_list指定

        # 划分训练集、测试集和验证集的索引
        train_label_index_dict[cls] = list(cls_index[:train_index_flag])
        print('train_label_index_dict', train_label_index_dict)
        test_label_index_dict[cls] = list(cls_index[train_index_flag:][val_index_flag:])  # 剩余部分作为测试集
        val_label_index_dict[cls] = list(cls_index[train_index_flag:][:val_index_flag])  # 剩余部分的一部分作为验证集

        # 将当前类别的训练、验证、测试集样本索引添加到对应的列表中
        train_label_index_list += train_label_index_dict[cls]
        print('train_label_index_list', train_label_index_list)
        test_label_index_list += test_label_index_dict[cls]
        val_label_index_list += val_label_index_dict[cls]
        all_label_index_list += all_label_index_dict[cls]

    # 返回训练集、验证集、测试集和所有样本的索引列表
    return train_label_index_list, val_label_index_list, test_label_index_list, all_label_index_list

# 生成与训练、验证和测试数据集相关的标签，并将它们转换为 PyTorch 张量。
def generate_image_iter(data_padded, hsi_h, hsi_w, label_reshape, index):
    def generate_label_map(num, hsi_w):
        num =np.array(num)
        idx_2d = np.zeros([num.shape[0], 2]).astype(int)
        idx_2d[:, 0] = num // hsi_w
        idx_2d[:, 1] = num % hsi_w
        label_map = np.zeros((hsi_h,hsi_w))
        for i in range(num.shape[0]):
            label_map[idx_2d[i, 0], idx_2d[i, 1]] = label_reshape[num[i]]
        return label_map.astype(int)

    train_labels = generate_label_map(index[0], hsi_w) - 1
    val_labels = generate_label_map(index[1], hsi_w) - 1
    test_labels = generate_label_map(index[2], hsi_w) - 1

    y_tensor_train = torch.from_numpy(train_labels).type(torch.FloatTensor)
    y_tensor_val = torch.from_numpy(val_labels).type(torch.FloatTensor)
    y_tensor_test = torch.from_numpy(test_labels).type(torch.FloatTensor)

    return y_tensor_train, y_tensor_val, y_tensor_test