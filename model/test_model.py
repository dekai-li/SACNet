import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary

class CNN_3D_2D(nn.Module):
    def __init__(self, in_channels=128,num_classes=10,hidden_dim=64):
        super(CNN_3D_2D, self).__init__()
        # 三维卷积
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=(7, 3, 3), stride=1, padding=0),
            # 30,25,25为例 8，30-7+MelasChasma， 25-3+MelasChasma， 25-3+MelasChasma
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5,3,3), stride=1, padding=0),
            # 16 24-5+MelasChasma 23-3+MelasChasma 23-3+MelasChasma
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(3,3,3), stride=1, padding=0),
            # 32 18 19 19
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        # 二维卷积
        self.conv2d_4 = nn.Sequential(
            nn.Conv2d(32*18, 64, kernel_size=(3,3), stride=1, padding=0),
            # 64 17 17
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.fc1 = nn.Linear(18496, 256) # 64*17*17
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(p = 0.4)

    def forward(self, x):
        x = x[:, None, :, :, :]
        out = self.conv3d_1(x)
        out = self.conv3d_2(out)
        out = self.conv3d_3(out)
        print(out.shape)
        b,c,_,h,w = out.shape
        out = self.conv2d_4(out.reshape(b,-1,h,w))
        out = out.reshape(out.shape[0],-1)
        print(out.shape)
        out = F.relu(self.dropout(self.fc1(out)))
        out = F.relu(self.dropout(self.fc2(out)))
        out = self.fc3(out)
        return out


class CNN_3D(nn.Module):
    def __init__(self, in_channels=128,num_classes=10,hidden_dim=64,group_num=4):
        super(CNN_3D, self).__init__()
        # 3D卷积块
        self.block_3D = nn.Sequential(
            nn.Conv3d(in_channels=in_channels, out_channels=hidden_dim,kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            # nn.Conv3d(in_channels=hidden_dim, out_channels=128, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            # nn.ReLU(inplace=True),
        )
        # # 全连接层
        # self.classifier = nn.Sequential(
        #     nn.Linear(in_features=3920,out_features=512),nn.Dropout(p=0.4),nn.Linear(in_features=512, out_features=256),
        #     nn.Dropout(p=0.4),nn.Linear(in_features=256, out_features=num_classes))
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels=hidden_dim, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x):
        # print(f"Input shape: {x.shape}")
        x = x.unsqueeze(2)
        # print(f"After unsqueeze, new input shape: {x.shape}")
        y = self.block_3D(x)
        # print(f"After block_3D: {y.shape}")
        y = y.squeeze(2)  # 将 depth=MelasChasma 维度去掉
        # print(f"After squeeze, new shape: {y.shape}")
        logits = self.cls_head(y)
        # print('logits: ', logits.shape)
        return logits

class CNN_2D(nn.Module):
    def __init__(self, in_channels=128,num_classes=10,hidden_dim=128,group_num=4):
        super(CNN_2D, self).__init__()
        # 3D卷积块
        self.block_2D = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels, # pca降维输出
                out_channels=hidden_dim,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1),
                # kernel_size=7,
                # stride=(2, 2),
                # padding=3,
            ),
            nn.ReLU(inplace=True),
            # nn.Sigmoid(),
            # nn.GELU(),
            # nn.LeakyReLU(),
            # nn.Conv2d(
            #     in_channels=hidden_dim,
            #     out_channels=128,
            #     kernel_size=(3, 3),
            #     stride=(2, 2),
            #     padding=(1, 1),
            #     # kernel_size=7,
            #     # stride=(2, 2),
            #     # padding=3,
            # ),
            # nn.ReLU(inplace=True),
            # nn.Sigmoid(),
            # nn.GELU(),
            # nn.LeakyReLU(),
            # nn.Conv2d(
            #     in_channels=128,
            #     out_channels=256,
            #     kernel_size=(3, 3),
            #     stride=(2, 2),
            #     padding=(1, 1),
            #     # kernel_size=7,
            #     # stride=(2, 2),
            #     # padding=3,
            # ),
            # nn.ReLU(inplace=True),
            # # nn.Sigmoid()
            # # nn.GELU()
            # # nn.LeakyReLU()
            # nn.Conv2d(
            #     in_channels=256,
            #     out_channels=128,
            #     kernel_size=1,
            #     stride=(1, 1),
            #     padding=0,
            #     # kernel_size=7,
            #     # stride=(2, 2),
            #     # padding=3,
            # ),
            # nn.ReLU(inplace=True)
        )

        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=1, stride=1, padding=0)
        )
        # 全连接层
        # self.classifier = nn.Sequential(
        #     nn.Linear(
        #         in_features=256*77*43,
        #         out_features=512,
        #     ),
        #     nn.Dropout(p=0.4),
        #     nn.Linear(in_features=512, out_features=256),
        #     nn.Dropout(p=0.4),
        #     nn.Linear(in_features=256, out_features=num_classes)
        # )

    def forward(self, x):
        print(x.shape)
        y = self.block_2D(x)
        print('y.shape', y.shape)
        # y = y.reshape(y.shape[0], -MelasChasma)
        # print(y.shape)
        logits = self.cls_head(y)
        print('logits: ', logits.shape)
        return logits
#
# class MLP(nn.Module):
#     def __init__(self, num_classes):
#         super(MLP, self).__init__()
#         # 全连接层
#         self.classifier = nn.Sequential(
#             nn.Linear(in_features=30, out_features=64),
#             nn.ReLU(),
#             nn.Linear(in_features=64, out_features=num_classes)
#         )
#
#     def forward(self, x):
#         return self.classifier(x)

# if __name__ == '__main__':
#     # 随机输入， 测试网络结果是否通
#     # net = CNN_3D(num_classes=16).cuda()
#     # summary(net, (MelasChasma,30,25,25))
#     #
#     # net = CNN_2D(num_classes=16).cuda()
#     # summary(net, (30,25,25))
#
#     from torchsummary import summary
#     model = CNN_2D(num_classes=16).cuda()
#     summary(model, (30, 25, 25))