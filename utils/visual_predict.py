import numpy as np
import spectral as spy
from spectral import spy_colors


def visualize_predict(gt, predict_label, save_predict_path, save_gt_path, only_vis_label=False):
    # 获取真实标签图像的行和列数
    row, col = gt.shape[0], gt.shape[1]

    # 将预测标签reshape为与真实标签相同的形状，并加1
    # 加1操作是因为有时标签从0开始，而图像保存时通常从1开始
    predict = np.reshape(predict_label, (row, col)) + 1

    if only_vis_label:
        # 如果只可视化标签（即将背景区域的预测值保留为真实标签）
        vis_predict = np.where(gt == 0, gt, predict)
    else:
        # 否则直接使用预测值进行可视化
        vis_predict = predict

    # 使用spy.save_rgb保存预测标签图像，指定颜色映射
    spy.save_rgb(save_predict_path, vis_predict, colors=spy_colors)

    # 保存真实标签图像，使用相同的颜色映射
    spy.save_rgb(save_gt_path, gt, colors=spy_colors)

def vis_a_image(gt_vis, pred_vis, save_single_predict_path, save_single_gt_path, only_vis_label=False):
    visualize_predict(gt_vis, pred_vis, save_single_predict_path, save_single_gt_path, only_vis_label=only_vis_label)
    visualize_predict(gt_vis, pred_vis, save_single_predict_path.replace('.png', '_mask.png'), save_single_gt_path, only_vis_label=True)
