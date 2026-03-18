import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

# --- 1. 环境与参数设置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = r'D:\毕业设计\dataset'
batch_size = 64
epochs = 100
learning_rate = 0.0002

# --- 2. 加载数据 (PEMS08) ---
# 目标：原始完整数据；输入：带随机缺失的数据
gt_data = np.load(os.path.join(data_dir, 'PEMS08_scaled.npy'))
input_data = np.load(os.path.join(data_dir, 'PEMS08_random_missing.npy'))

# 转换为 PyTorch 张量 (取前 80% 作为训练集)
train_split = int(len(gt_data) * 0.8)
x_train = torch.FloatTensor(input_data[:train_split]).to(device)
y_train = torch.FloatTensor(gt_data[:train_split]).to(device)


# --- 3. 定义简易 GAN 模型 ---
class Generator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, dim)
        )

    def forward(self, x): return self.model(x)


class Discriminator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1), nn.Sigmoid()
        )

    def forward(self, x): return self.model(x)


# 初始化
node_dim = gt_data.shape[1]
netG = Generator(node_dim).to(device)
netD = Discriminator(node_dim).to(device)

# 优化器
optG = optim.Adam(netG.parameters(), lr=learning_rate)
optD = optim.Adam(netD.parameters(), lr=learning_rate)
criterion = nn.BCELoss()  # 判别损失
l1_loss = nn.L1Loss()  # 修复精准度损失

# --- 4. 训练循环 ---
print("开始对 PEMS08 进行初次修复训练...")
for epoch in range(epochs):
    # 这里为了演示简化了 Batch 处理，实际建议使用 DataLoader
    # --- 训练判别器 ---
    netD.zero_grad()
    real_output = netD(y_train)
    fake_data = netG(x_train)
    fake_output = netD(fake_data.detach())

    lossD_real = criterion(real_output, torch.ones_like(real_output))
    lossD_fake = criterion(fake_output, torch.zeros_like(fake_output))
    lossD = lossD_real + lossD_fake
    lossD.backward()
    optD.step()

    # --- 训练生成器 ---
    netG.zero_grad()
    output = netD(fake_data)
    # 生成器的目标：1. 让判别器觉得是真的；2. 补出来的点要接近真实值
    lossG_gan = criterion(output, torch.ones_like(output))
    lossG_fix = l1_loss(fake_data, y_train)  # 修复损失
    lossG = lossG_gan + 10 * lossG_fix
    lossG.backward()
    optG.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}] LossD: {lossD.item():.4f} LossG: {lossG.item():.4f}")

# 保存模型
torch.save(netG.state_dict(), 'generator_pems08.pth')
print("训练完成！模型已保存。")