import warnings
import torch.nn.functional as F

def resize(input,
           size=None,
           scale_factor=None,
           mode='nearest',
           align_corners=None,
           warning=True):
    if warning:
        # 如果启用了警告机制，且提供了目标尺寸，并且开启了align_corners
        if size is not None and align_corners:
            input_h, input_w = tuple(int(x) for x in input.shape[2:])
            output_h, output_w = tuple(int(x) for x in size)
            # 判断输出尺寸是否大于输入尺寸，并且满足某些条件
            if output_h > input_h or output_w > output_h:
                if ((output_h > 1 and output_w > 1 and input_h > 1
                     and input_w > 1) and (output_h - 1) % (input_h - 1)
                        and (output_w - 1) % (input_w - 1)):
                    warnings.warn(
                        f'When align_corners={align_corners}, '
                        'the output would more aligned if '
                        f'input size {(input_h, input_w)} is `x+1` and '
                        f'out size {(output_h, output_w)} is `nx+1`')
    # 调用PyTorch的F.interpolate进行插值调整尺寸
    return F.interpolate(input, size, scale_factor, mode, align_corners)


def head_loss(loss_func, logits, label, align_corners=True):
    # 使用resize将logits调整为和标签label相同的尺寸
    seg_logits = resize(
        input=logits,
        size=label.shape[1:],  # 获取标签的高和宽，调整logits大小
        mode='bilinear',  # 选择插值模式为双线性插值
        align_corners=align_corners)
    # 计算损失并返回
    loss = loss_func(seg_logits, label)
    return loss
