import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --- 1. 路径强制重新配置 ---
# 读数据用 D 盘 (因为数据在那)
DATA_SRC = r'D:\毕业设计\dataset'
# 存模型用当前文件夹 (避免 D 盘权限/路径报错)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, 'results')

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

print(f"✅ 数据读取自: {DATA_SRC}")
print(f"✅ 模型和结果将存至: {SAVE_DIR}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据集信息
datasets_info = {'PEMS03': 358, 'PEMS04': 307, 'PEMS07': 883, 'PEMS08': 170}
epochs = 100
learning_rate = 0.0002


# --- 2. 模型定义 ---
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


final_stats = []

# --- 3. 批量循环 ---
for ds_name, node_dim in datasets_info.items():
    print(f"\n" + "=" * 40)
    print(f"正在处理: {ds_name}")

    # 读取 D 盘数据
    path_gt = os.path.join(DATA_SRC, f'{ds_name}_scaled.npy')
    path_miss = os.path.join(DATA_SRC, f'{ds_name}_random_missing.npy')

    if not os.path.exists(path_gt):
        print(f"跳过 {ds_name}, 没找到数据。")
        continue

    gt_data = np.load(path_gt)
    input_data = np.load(path_miss)
    x_train = torch.FloatTensor(input_data).to(device)
    y_train = torch.FloatTensor(gt_data).to(device)

    # 模型初始化
    netG = Generator(node_dim).to(device)
    netD = Discriminator(node_dim).to(device)
    optG = optim.Adam(netG.parameters(), lr=learning_rate)
    optD = optim.Adam(netD.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()
    l1_loss = nn.L1Loss()

    # 训练
    for epoch in range(epochs):
        netD.zero_grad()
        real_out = netD(y_train)
        fake_data = netG(x_train)
        fake_out = netD(fake_data.detach())
        lossD = criterion(real_out, torch.ones_like(real_out)) + \
                criterion(fake_out, torch.zeros_like(fake_out))
        lossD.backward()
        optD.step()

        netG.zero_grad()
        output = netD(fake_data)
        lossG = criterion(output, torch.ones_like(output)) + 10 * l1_loss(fake_data, y_train)
        lossG.backward()
        optG.step()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] LossD: {lossD.item():.4f}")

    # 评估
    netG.eval()
    with torch.no_grad():
        reconstructed = netG(x_train).cpu().numpy()

    mae = mean_absolute_error(gt_data, reconstructed)
    rmse = np.sqrt(mean_squared_error(gt_data, reconstructed))
    final_stats.append({'Dataset': ds_name, 'MAE': round(mae, 4), 'RMSE': round(rmse, 4)})

    # --- 核心修正：绝对不再碰 D 盘 ---
    # 强制文件名拼接在 SAVE_DIR 下
    model_name = f'generator_{ds_name}.pth'
    full_save_path = os.path.join(SAVE_DIR, model_name)

    # 再次强制转换成绝对路径，防止任何意外
    full_save_path = os.path.abspath(full_save_path)

    torch.save(netG.state_dict(), full_save_path)
    print(f"✅ {ds_name} 模型已成功保存在: {full_save_path}")

# 保存表格
if final_stats:
    df = pd.DataFrame(final_stats)
    df.to_csv(os.path.join(SAVE_DIR, 'final_results.csv'), index=False, encoding='utf_8_sig')
    print("\n所有任务已完成！结果表格就在 results 文件夹里。")
    print(df)