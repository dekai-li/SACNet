import os
import torch
import time
import numpy as np
import random
import argparse
from model.test_model import CNN_2D,CNN_3D
from model.SACNet import SACNet
from model.SSFCN import SSFCN
from model.EI import EI,EI_SinglePath,EI_NoAttention,EI_NoSpectral,EI_NoSpatial
from utils.setup_logger import setup_logger
import utils.data_load_operate as data_load_operate
from utils.evaluation import Evaluator
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from utils.HSICommonUtils import ImageStretching
from utils.Loss import head_loss, resize
from utils.visual_predict import vis_a_image
from torchvision import transforms
from calflops import calculate_flops
from torch.cuda.amp import autocast, GradScaler
torch.autograd.set_detect_anomaly(True)
scaler = GradScaler() # GradScaler 是 PyTorch 中一个用于 混合精度训练 的工具，主要用于处理梯度的缩放（scaling）操作。

if torch.cuda.is_available(): # 检查是否有可用的GPU
    print(f"当前系统有 {torch.cuda.device_count()} 个GPU")     # 获取并打印GPU数量
    print(f"第0号GPU的名称: {torch.cuda.get_device_name(0)}")     # 获取并打印第0号GPU的名称
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'     # 设置使用第0号GPU（可根据需要选择其他GPU）
else:
    print("没有检测到CUDA支持的GPU，将使用CPU。")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # 根据CUDA的可用性选择设备（GPU 或 CPU）
print(f"当前使用的设备：{device}")  # 输出选择的设备

time_current = time.strftime("%y-%m-%d-%H.%M", time.localtime()) # 获取当前时间并格式化为 'yy-mm-dd-HH.MM' 格式
print(f"当前时间：{time_current}")


def setup_seed(seed): # 设置随机种子 确保实验结果的可重复性。
    torch.manual_seed(seed)  # 设置 CPU 上的随机种子
    torch.cuda.manual_seed_all(seed)  # 设置所有 GPU 的随机种子
    os.environ['PYTHONHASHSEED'] = str(seed)  # 设置 Python 哈希种子
    np.random.seed(seed)  # 设置 NumPy 的随机种子
    random.seed(seed)  # 设置 Python 内建 random 模块的随机种子
    torch.backends.cudnn.deterministic = True  # 确保每次计算的结果是确定性的
    torch.backends.cudnn.benchmark = False  # 禁用 cuDNN 自动优化，确保每次运行的一致性
seed_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

def get_parser(): # 获取命令行参数
    parser = argparse.ArgumentParser(description="训练参数配置")
    # 添加命令行参数
    parser.add_argument('--dataset_index', type=int, default=8, help='数据集索引')
    parser.add_argument('--data_set_path', type=str, default='./data', help='数据集路径')
    parser.add_argument('--work_dir', type=str, default='./', help='工作目录')
    parser.add_argument('--lr', type=float, default=0.0003, help='学习率')
    parser.add_argument('--max_epoch', type=int, default=50, help='最大训练轮次')
    parser.add_argument('--train_samples', type=int, default=30, help='训练样本数量')
    parser.add_argument('--val_samples', type=int, default=10, help='验证样本数量')
    parser.add_argument('--exp_name', type=str, default='RUNS', help='实验名称')
    parser.add_argument('--record_computecost', type=bool, default=True, help='是否记录计算开销')
    args = parser.parse_args() # 解析命令行参数
    return args
# 获取命令行参数
args = get_parser()

dataset_index = args.dataset_index
learning_rate = args.lr
max_epoch = args.max_epoch
exp_name = args.exp_name
data_set_path = args.data_set_path  # ./data
work_dir = args.work_dir  # ./
num_list = [args.train_samples, args.val_samples] # 用于存储训练样本数和验证样本数
record_computecost = args.record_computecost
net_name = 'CNN_3D'
paras_dict = {'net_name': net_name, 'dataset_index': dataset_index, 'num_list': num_list,
              'lr': learning_rate, 'seed_list': seed_list}
print("命令行参数如下：")  # 输出解析的参数
for key, value in paras_dict.items():
    print(f"{key}: {value}")

data_set_name_list = ['UP', 'HanChuan', 'HongHu', 'Houston','LongKou','Salinas','indian','Botswana','XuZhou','Pavia']
data_set_name = data_set_name_list[dataset_index]
split_image = data_set_name in ['HanChuan', 'Houston','Pavia']
dataset_name = data_set_name

transform = transforms.Compose([
    transforms.ToTensor(),
]) # 图像数据从 PIL 图片或 numpy 数组转换为 PyTorch 张量（Tensor）

if __name__ == '__main__':
    setting_name = 'tr{}val{}'.format(str(args.train_samples), str(args.val_samples)) + '_lr{}'.format(str(learning_rate)) # tr30val10_lr0.0003
    save_folder = os.path.join(work_dir, exp_name, net_name, dataset_name)  # './RUNS/net_name/dataset_name' 实验保存路径
    if not os.path.exists(save_folder): # 如果路径不存在创建路径
        os.makedirs(save_folder) # 创建文件夹
        print("makedirs {}".format(save_folder))  # 输出创建文件夹的路径

    save_log_path = os.path.join(save_folder, 'train_tr{}_val{}.log'.format(num_list[0], num_list[1])) # './RUNS/net_name/dataset_name/train_tr30_val10.log' 日志保存路径
    logger = setup_logger(name='{}'.format(dataset_name), logfile=save_log_path) # 设置日志记录器
    torch.cuda.empty_cache() # 清理 PyTorch 的 GPU 显存缓存
    logger.info(f"experiment result path: {save_folder}") # 打印日志路径

    data, gt = data_load_operate.load_data(data_set_name, data_set_path) # data: (h,w,b) label: (h,w)
    print('data_shape:  ',data.shape)
    print('label_shape: ',gt.shape)
    data_filtered = gaussian_filter(data, sigma=1) # data_filtered: (h,w,b)
    print('data_filtered: ',data_filtered.shape)
    data_reshaped = data_filtered.reshape(-1, data_filtered.shape[2]) # data_reshaped: (h*w,b)
    print('data_reshaped: ',data_reshaped.shape)
    pca = PCA(n_components=30)
    data_pca = pca.fit_transform(data_reshaped) # data_pca: (h*w,n_components)
    data_pca = data_pca.reshape(data_filtered.shape[0], data_filtered.shape[1], -1) # data_pca: (h,w,n_components)
    print('data_pca: ',data_pca.shape)
    height, width, channels = data_pca.shape
    gt_reshape = gt.reshape(-1)  #  gt_reshape:(h*w,)
    print('gt_reshape: ',gt_reshape.shape)
    img = ImageStretching(data_pca) # img: (h,w,n_components)
    print('img: ',img.shape)
    class_count = max(np.unique(gt))  # 计算类别数量
    print('class_count: ',class_count)

    flag_list = [0, 1]  # 选择按比例训练【0】， 还是按固定值训练【MelasChasma】
    ratio_list = [0.1, 0.01]  # [train_ratio, val_ratio]
    loss_func = torch.nn.CrossEntropyLoss(ignore_index=-1) # 设置交叉熵损失函数，忽略索引为 -MelasChasma 的标签

    OA_ALL = []  # 用于存储所有实验的总体精度（Overall Accuracy，OA）
    AA_ALL = []  # 用于存储所有实验的平均精度（Average Accuracy，AA）
    KPP_ALL = []  # 用于存储所有实验的Kappa系数（Kappa Coefficient，KPP）
    EACH_ACC_ALL = []  # 用于存储每个类别的精度（Class-wise Accuracy）
    Train_Time_ALL = []  # 用于存储每个实验的训练时间
    Test_Time_ALL = []  # 用于存储每个实验的测试时间
    CLASS_ACC = np.zeros([len(seed_list), class_count])  # 用于存储每个实验和每个类别的准确度
    evaluator = Evaluator(num_class=class_count) # 评估性能

    # 循环执行多个实验 使用 enumerate 遍历 seed_list，每次迭代都会返回当前的索引 (exp_idx) 和当前的种子值 (curr_seed)。
    for exp_idx, curr_seed in enumerate(seed_list):
        setup_seed(curr_seed) # 设置随机种子

        single_experiment_name = 'run{}_seed{}'.format(str(exp_idx), str(curr_seed))  # 实验结果保存名称 run0_seed0
        save_single_experiment_folder = os.path.join(save_folder, single_experiment_name) # 实验结果保存目录 './RUNS/net_name/dataset_name/run0_seed0'
        if not os.path.exists(save_single_experiment_folder):
            os.mkdir(save_single_experiment_folder)
        save_vis_folder = os.path.join(save_single_experiment_folder, 'vis')  # 可视化结果保存目录 './RUNS/net_name/dataset_name/run0_seed0/vis'
        if not os.path.exists(save_vis_folder):
            os.makedirs(save_vis_folder)
        save_weight_path = os.path.join(save_single_experiment_folder, 'best_tr{}_val{}.pth'.format(num_list[0], num_list[1]))       # 保存模型的最佳权重文件路径
        results_save_path = os.path.join(save_single_experiment_folder, 'result_tr{}_val{}.txt'.format(num_list[0], num_list[1]))    # 保存实验结果的文本文件路径
        predict_save_path = os.path.join(save_single_experiment_folder, 'pred_vis_tr{}_val{}.png'.format(num_list[0], num_list[1]))  # 保存模型预测结果可视化图像的路径
        gt_save_path = os.path.join(save_single_experiment_folder, 'gt_vis_tr{}_val{}.png'.format(num_list[0], num_list[1]))         # 保存真实标签可视化图像的路径

        train_data_index, val_data_index, test_data_index, all_data_index = data_load_operate.sampling(ratio_list, num_list, gt_reshape, class_count, flag_list[1])
        index = (train_data_index, val_data_index, test_data_index)

        train_label, val_label, test_label = data_load_operate.generate_image_iter(data_pca, height, width, gt_reshape, index) # (h,w)
        train_label = train_label.to(device)
        test_label = test_label.to(device)
        val_label = val_label.to(device)

        logger.info(paras_dict)
        net = CNN_3D(in_channels=channels, num_classes=class_count)
        net.to(device)
        logger.info(net)

        x = transform(np.array(img)) # (n_components,h,w)
        x = x.unsqueeze(0).float().to(device) # (MelasChasma,n_components,h,w)
        print(f"x shape: {x.shape}")

        train_loss_list = [100] # 训练损失初始值
        train_acc_list = [0] # 训练准确率初始值
        val_loss_list = [100]
        val_acc_list = [0]
        best_loss = 99999
        best_val_acc = 0
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-5)
        logger.info(optimizer)

        if record_computecost:
            net.eval()
            torch.cuda.empty_cache()
            # Reduce the input size for calculating FLOPs to avoid out-of-memory errors
            # flops：每秒浮点运算数，是衡量模型计算复杂度的指标。
            # macs1：乘加操作数，表示模型计算过程中所执行的乘法加法操作的总数。
            # para：模型的参数总数，表示模型的大小。
            flops, macs1, para = calculate_flops(model=net, input_shape=(1, x.shape[1], x.shape[2], x.shape[3]))
            logger.info("para:{}\n,flops:{}".format(para, flops))

        tic1 = time.perf_counter() # 开始计时
        for epoch in range(max_epoch):
            y_train = train_label.unsqueeze(0) # (MelasChasma, h, w)
            train_acc_sum, trained_samples_counter = 0.0, 0
            batch_counter, train_loss_sum = 0, 0
            time_epoch = time.time()
            loss_dict = {}

            net.train() # 训练模式
            if split_image:
                # 将输入图像和标签拆分成两部分
                x_part1 = x[:, :, :x.shape[2] // 2 + 5, :]
                y_part1 = y_train[:, :x.shape[2] // 2 + 5, :]
                x_part2 = x[:, :, x.shape[2] // 2 - 5:, :]
                y_part2 = y_train[:, x.shape[2] // 2 - 5:, :]
                # 第一部分前向传播
                y_pred_part1 = net(x_part1)  # 网络前向传播
                ls1 = head_loss(loss_func, y_pred_part1, y_part1.long())  # 计算损失
                optimizer.zero_grad()  # 清除之前的梯度
                ls1.backward()  # 反向传播
                optimizer.step()  # 更新模型参数
                torch.cuda.empty_cache()  # 清理缓存，避免内存泄漏
                # 第二部分前向传播
                y_pred_part2 = net(x_part2)  # 网络前向传播
                ls2 = head_loss(loss_func, y_pred_part2, y_part2.long())  # 计算损失
                optimizer.zero_grad()  # 清除之前的梯度
                ls2.backward()  # 反向传播
                optimizer.step()  # 更新模型参数
                torch.cuda.empty_cache()  # 清理缓存，避免内存泄漏
                # 记录日志
                logger.info('Iter:{}|loss:{}'.format(epoch, (ls1 + ls2).detach().cpu().numpy()))
            else:
                try:
                    # autocast()：这个上下文管理器启用混合精度训练，它可以减少计算时间并减少显存占用。scaler 用于处理梯度缩放，使得反向传播时能更稳定。
                    with autocast():
                         y_pred = net(x)
                         ls = head_loss(loss_func, y_pred, y_train.long())
                    optimizer.zero_grad()  # 清除之前的梯度
                    scaler.scale(ls).backward()  # 使用缩放因子进行反向传播
                    scaler.step(optimizer)  # 更新优化器
                    scaler.update()  # 更新缩放因子
                    torch.cuda.empty_cache()

                # except 处理：如果内存不足或计算出现问题（比如 OOM 错误），会切换为 split_image = True，重新将图像切分为两部分并训练。这是一个容错机制，防止内存不足导致训练崩溃。
                except:
                    optimizer.zero_grad() # 清除之前计算的梯度信息。
                    torch.cuda.empty_cache() # 清理 GPU 缓存
                    split_image = True # 切换到拆分图像模式
                    x_part1 = x[:, :, :x.shape[2] // 2 + 5, :]
                    y_part1 = y_train[:, :x.shape[2] // 2 + 5, :]
                    x_part2 = x[:, :, x.shape[2] // 2 - 5:, :]
                    y_part2 = y_train[:, x.shape[2] // 2 - 5:, :]

                    y_pred_part1 = net(x_part1)
                    ls1 = head_loss(loss_func, y_pred_part1, y_part1.long())
                    optimizer.zero_grad()
                    ls1.backward()
                    optimizer.step()

                    y_pred_part2 = net(x_part2)
                    ls2 = head_loss(loss_func, y_pred_part2, y_part2.long())
                    optimizer.zero_grad()
                    ls2.backward()
                    optimizer.step()

                    logger.info('Iter:{}|loss:{}'.format(epoch, (ls1 + ls2).detach().cpu().numpy()))
            torch.cuda.empty_cache()

            net.eval() # 验证模式
            with torch.no_grad():
                evaluator.reset()
                output_val = net(x) # 使用验证数据进行前向传播。
                y_val = val_label.unsqueeze(0)
                seg_logits = resize(input=output_val, size=y_val.shape[1:], mode='bilinear', align_corners=True)
                predict = torch.argmax(seg_logits, dim=1).cpu().numpy() # 将模型输出的 logits 转换为类别标签
                Y_val_np = val_label.cpu().numpy()
                Y_val_255 = np.where(Y_val_np == -1, 255, Y_val_np)
                evaluator.add_batch(np.expand_dims(Y_val_255, axis=0), predict)
                OA = evaluator.Pixel_Accuracy()
                mIOU, IOU = evaluator.Mean_Intersection_over_Union()
                mAcc, Acc = evaluator.Pixel_Accuracy_Class()
                Kappa = evaluator.Kappa()
                logger.info('Evaluate {}|OA:{}|MACC:{}|Kappa:{}|MIOU:{}|IOU:{}|ACC:{}'.format(epoch, OA, mAcc, Kappa, mIOU, IOU, Acc))

                if OA >= best_val_acc:
                    best_epoch = epoch + 1
                    best_val_acc = OA
                    torch.save(net.state_dict(), save_weight_path)

                if (epoch + 1) % 50 == 0:
                    save_single_predict_path = os.path.join(save_vis_folder, 'predict_{}.png'.format(str(epoch + 1)))
                    save_single_gt_path = os.path.join(save_vis_folder, 'gt.png')
                    vis_a_image(gt, predict, save_single_predict_path, save_single_gt_path)

            torch.cuda.empty_cache()
        toc1 = time.perf_counter()  # 记录结束时间
        train_time = toc1 - tic1  # 计算时间间隔
        print(f"train_time: {train_time} seconds")
        logger.info(f"train_time: {train_time} seconds")

        logger.info("\n\n====================Starting evaluation for testing set.========================\n")
        tic2 = time.perf_counter()
        pred_test = []
        load_weight_path = save_weight_path
        net.update_params = None
        best_net = CNN_3D(in_channels=channels, num_classes=class_count)
        best_net.to(device)
        best_net.load_state_dict(torch.load(load_weight_path))
        best_net.eval()
        test_evaluator = Evaluator(num_class=class_count)
        # 确保在推理阶段不会计算梯度，减少内存消耗。
        with torch.no_grad():
            test_evaluator.reset() # 重置评估器的混淆矩阵，以便对新的预测结果进行统计。
            output_test = best_net(x) # 将输入 x（测试集图像）传入模型 best_net，获取预测输出 output_test。
            y_test = test_label.unsqueeze(0) # 使用 resize 将模型输出的尺寸调整为与实际标签 y_test 相同的大小。resize 使用双线性插值来调整输出尺寸。
            seg_logits_test = resize(input=output_test, size=y_test.shape[1:], mode='bilinear', align_corners=True)
            predict_test = torch.argmax(seg_logits_test, dim=1).cpu().numpy() # 对模型输出进行分类，选择每个像素点的最大概率类作为预测类别。
            Y_test_np = test_label.cpu().numpy()
            Y_test_255 = np.where(Y_test_np == -1, 255, Y_test_np) # 这里将标签中为 -MelasChasma 的部分替换为 255，通常用于标记忽略的区域。
            test_evaluator.add_batch(np.expand_dims(Y_test_255, axis=0), predict_test) # 将预测结果和真实标签传递给评估器进行评估
            OA_test = test_evaluator.Pixel_Accuracy()
            mIOU_test, IOU_test = test_evaluator.Mean_Intersection_over_Union()
            mAcc_test, Acc_test = test_evaluator.Pixel_Accuracy_Class()
            Kappa_test = evaluator.Kappa()
            logger.info('Test {}|OA:{}|MACC:{}|Kappa:{}|MIOU:{}|IOU:{}|ACC:{}'.format(epoch, OA_test, mAcc_test, Kappa_test, mIOU_test, IOU_test, Acc_test))
            vis_a_image(gt, predict_test, predict_save_path, gt_save_path)
        toc2 = time.perf_counter()  # 记录结束时间
        test_time = toc2 - tic2  # 计算时间间隔

        f = open(results_save_path, 'a+') # 打开文件并准备进行读写操作
        str_results = '\n======================' \
                      + " exp_idx=" + str(exp_idx) \
                      + " seed=" + str(curr_seed) \
                      + " learning rate=" + str(learning_rate) \
                      + " epochs=" + str(max_epoch) \
                      + " train ratio=" + str(ratio_list[0]) \
                      + " val ratio=" + str(ratio_list[1]) \
                      + " ======================" \
                      + "\nOA=" + str(OA_test) \
                      + "\nAA=" + str(mAcc_test) \
                      + '\nkpp=' + str(Kappa_test) \
                      + '\nmIOU_test:' + str(mIOU_test) \
                      + "\nIOU_test:" + str(IOU_test) \
                      + "\nAcc_test:" + str(Acc_test) + "\n"
        logger.info(str_results)
        f.write(str_results)
        f.close()

        OA_ALL.append(OA_test)
        AA_ALL.append(mAcc_test)
        KPP_ALL.append(Kappa_test)
        EACH_ACC_ALL.append(Acc_test)
        Train_Time_ALL.append(train_time)
        Test_Time_ALL.append(test_time)
        torch.cuda.empty_cache()

    OA_ALL = np.array(OA_ALL)
    AA_ALL = np.array(AA_ALL)
    KPP_ALL = np.array(KPP_ALL)
    EACH_ACC_ALL = np.array(EACH_ACC_ALL)
    Train_Time_ALL = np.array(Train_Time_ALL)
    Test_Time_ALL = np.array(Test_Time_ALL)

    np.set_printoptions(precision=4) # 打印 NumPy 数组时，小数点后最多保留 4 位数字
    logger.info("\n====================Mean result of {} times runs =========================".format(len(seed_list)))
    logger.info('List of OA: {}'.format(list(OA_ALL)))
    logger.info('List of AA: {}'.format(list(AA_ALL)))
    logger.info('List of KPP: {}'.format(list(KPP_ALL)))
    logger.info('OA: {:.2f} ± {:.2f}'.format(np.mean(OA_ALL) * 100, np.std(OA_ALL) * 100))
    logger.info('AA: {:.2f} ± {:.2f}'.format(np.mean(AA_ALL) * 100, np.std(AA_ALL) * 100))
    logger.info('Kpp: {:.2f} ± {:.2f}'.format(np.mean(KPP_ALL) * 100, np.std(KPP_ALL) * 100))
    logger.info('Acc per class: {} ± {}'.format(
        np.round(np.mean(EACH_ACC_ALL, 0) * 100, decimals=2).tolist(),
        np.round(np.std(EACH_ACC_ALL, 0) * 100, decimals=2).tolist()
    ))
    # 检查训练时间和测试时间数组是否为空
    if len(Train_Time_ALL) > 0:
        avg_train_time = np.mean(Train_Time_ALL)
        std_train_time = np.std(Train_Time_ALL)
    else:
        avg_train_time, std_train_time = 0, 0  # 默认值
        logger.warning("Train_Time_ALL 为空，训练时间无法计算，使用默认值 0。")

    if len(Test_Time_ALL) > 0:
        avg_test_time = np.mean(Test_Time_ALL) * 1000
        std_test_time = np.std(Test_Time_ALL) * 1000
    else:
        avg_test_time, std_test_time = 0, 0  # 默认值
        logger.warning("Test_Time_ALL 为空，测试时间无法计算，使用默认值 0。")
    # 日志记录
    logger.info('Average training time: {:.2f} ± {:.3f}'.format(avg_train_time, std_train_time))
    logger.info('Average testing time: {:.2f} ± {:.3f}'.format(avg_test_time, std_test_time))

    mean_result_path = os.path.join(save_folder, 'mean_result.txt')
    with open(mean_result_path, 'w') as f:
        str_results = '\n\n***************Mean result of ' + str(len(seed_list)) + ' times runs ********************' \
                      + '\nList of OA:' + str(list(OA_ALL)) \
                      + '\nList of AA:' + str(list(AA_ALL)) \
                      + '\nList of KPP:' + str(list(KPP_ALL)) \
                      + '\nOA=' + str(round(np.mean(OA_ALL) * 100, 2)) + '+-' + str(round(np.std(OA_ALL) * 100, 2)) \
                      + '\nAA=' + str(round(np.mean(AA_ALL) * 100, 2)) + '+-' + str(round(np.std(AA_ALL) * 100, 2)) \
                      + '\nKpp=' + str(round(np.mean(KPP_ALL) * 100, 2)) + '+-' + str(round(np.std(KPP_ALL) * 100, 2)) \
                      + '\nAcc per class=\n' + str(np.round(np.mean(EACH_ACC_ALL, 0) * 100, 2)) + '+-' + str(
            np.round(np.std(EACH_ACC_ALL, 0) * 100, 2)) \
                      + "\nAverage training time=" + str(np.round(np.mean(Train_Time_ALL), decimals=2)) + '+-' + str(
            np.round(np.std(Train_Time_ALL), decimals=3)) \
                      + "\nAverage testing time=" + str(np.round(np.mean(Test_Time_ALL) * 1000, decimals=2)) + '+-' + str(
            np.round(np.std(Test_Time_ALL) * 100, decimals=3))
        f.write(str_results)
    del net
torch.cuda.empty_cache()