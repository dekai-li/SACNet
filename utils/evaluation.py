import numpy as np


class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        # confusion_matrix：初始化一个零矩阵，形状为 (num_class, num_class)，即类别数 × 类别数。混淆矩阵用来统计每个类别的预测结果与真实标签之间的关系。

    def Kappa(self):
        # xsum 和 ysum 分别是混淆矩阵按行和按列的和，P0 是准确率，Pe 是偶然一致性。
        xsum = np.sum(self.confusion_matrix, axis=1)  # sum by row
        ysum = np.sum(self.confusion_matrix, axis=0)  # sum by column
        Pe = np.sum(ysum * xsum) * 1.0 / (self.confusion_matrix.sum() ** 2)
        P0 = np.diag(self.confusion_matrix).sum() / self.confusion_matrix.sum()  # predict right / all the data
        cohens_coefficient = (P0 - Pe) / (1 - Pe)
        return cohens_coefficient

    def ProducerA(self):
        #生产者准确率（Producer Accuracy）：表示每个类别的召回率，即该类别的真实样本中有多少被正确分类。计算方式为混淆矩阵对角线元素除以该行的总和。
        return np.diag(self.confusion_matrix) / np.sum(self.confusion_matrix, axis=1)

    def UserA(self):
        #用户准确率（User Accuracy）：表示每个类别的精确度，即该类别的预测样本中有多少是正确的。计算方式为混淆矩阵对角线元素除以该列的总和。
        return np.diag(self.confusion_matrix) / np.sum(self.confusion_matrix, axis=0)

    def Pixel_Accuracy(self):
        # 素准确率（Pixel Accuracy）：表示整体像素中预测正确的比例。计算方式是混淆矩阵对角线元素的和除以所有像素的总和。
        Acc = np.diag(self.confusion_matrix).sum() / self.confusion_matrix.sum()
        return Acc

    def Pixel_Accuracy_Class(self):
        # 类别像素准确率（Pixel Accuracy per Class）：计算每个类别的像素准确率，并返回每个类别的准确率以及所有类别的平均准确率。
        Acc = np.diag(self.confusion_matrix) / self.confusion_matrix.sum(axis=1)
        # each pred right class is in diag. sum by row is the count of corresponding class
        mAcc = np.nanmean(Acc)  #
        return mAcc, Acc

    def Mean_Intersection_over_Union(self):
        # 均值交并比（Mean Intersection over Union, mIoU）：每个类别的交并比是该类别的预测交集与真实交集的比值。
        IoU = np.diag(self.confusion_matrix) / (
                np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
                np.diag(self.confusion_matrix))
        MIoU = np.nanmean(IoU)
        return MIoU, IoU

    def Frequency_Weighted_Intersection_over_Union(self):
        # 加权交并比（Frequency Weighted IoU, FWIoU）：基于每个类别的频率（真实类别在数据集中出现的频率）加权计算 IoU。计算方式是类别的频率乘以该类别的 IoU，最后求和。
        freq = np.sum(self.confusion_matrix, axis=1) / np.sum(self.confusion_matrix)
        iu = np.diag(self.confusion_matrix) / (
                np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
                np.diag(self.confusion_matrix))
        FWIoU = (freq[freq > 0] * iu[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        # 这个方法通过 gt_image（真实标签图像）和 pre_image（预测标签图像）生成混淆矩阵。它首先根据标签有效范围创建一个掩码（mask），然后统计预测值和真实值的组合，并构建混淆矩阵。
        # gt_image = batch_size*256*256   pre_image = batch_size*256*256
        mask = (gt_image >= 0) & (gt_image < self.num_class)  # valid in mask show True, ignored in mask show False
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        # gt_image[mask] : find out valid pixels. elements with 0,MelasChasma,2,3 , so label range in  0-15
        # 调试信息：检查 label 的最大值和最小值，确保它们在合法范围内
        print(f"Max label value: {label.max()}")
        print(f"Min label value: {label.min()}")

        # 检查 label 中的最大值是否小于 self.num_class^2
        if label.max() >= self.num_class ** 2:
            raise ValueError(f"Invalid label value: {label.max()} exceeds {self.num_class ** 2 - 1}")

        count = np.bincount(label, minlength=self.num_class ** 2)
        # 调试信息：检查 count 的形状
        print(f"Count array shape: {count.shape}")
        # [0, MelasChasma, 2, 3,  confusion_matrix like this:
        #  4, 5, 6, 7,  and if the element is on the diagonal, it means predict the right class.
        #  8, 9, 10,11, row means the real label, column means pred label
        #  12,13,14,15]
        # return a array [a,b....], each letters holds the count of a class and map to class0, class1...
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        # add_batch：该方法将一个批次的预测和真实标签添加到当前的混淆矩阵中。每次调用都会更新混淆矩阵，累加新的评估数据。
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        # reset：重置混淆矩阵，为新的评估开始一个新的计数。
        self.confusion_matrix = np.zeros((self.num_class,) * 2)