import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --- 1. 环境与模型加载 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = r'D:\毕业设计\dataset'
node_dim = 170  # PEMS08的节点数

class Generator(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, dim)
        )
    def forward(self, x): return self.model(x)

# 加载模型
netG = Generator(node_dim).to(device)
model_path = 'generator_pems08.pth' # 确保这个文件在你的当前目录下
if os.path.exists(model_path):
    netG.load_state_dict(torch.load(model_path))
    netG.eval()
    print("模型加载成功！")
else:
    print(f"错误：未找到模型文件 {model_path}，请先运行训练脚本。")

# --- 2. 准备数据 ---
orig = np.load(os.path.join(data_dir, 'PEMS08_scaled.npy'))
missing = np.load(os.path.join(data_dir, 'PEMS08_random_missing.npy'))

# --- 3. 进行修复 ---
input_tensor = torch.FloatTensor(missing).to(device)
with torch.no_grad():
    reconstructed = netG(input_tensor).cpu().numpy()

# --- 4. 计算定量误差 (论文核心数据) ---
mae = mean_absolute_error(orig, reconstructed)
rmse = np.sqrt(mean_squared_error(orig, reconstructed))

print(f"\n" + "="*30)
print(f"PEMS08 修复效果评价报告")
print(f"-"*30)
print(f"平均绝对误差 (MAE): {mae:.4f}")
print(f"均方根误差 (RMSE): {rmse:.4f}")
print(f"="*30 + "\n")

# --- 5. 可视化对比 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(15, 6))
node_idx = 0
plot_len = 288

plt.plot(orig[:plot_len, node_idx], label='原始真实值', color='blue', alpha=0.4)
plt.plot(missing[:plot_len, node_idx], label='缺失状态', color='green', linewidth=1)
plt.plot(reconstructed[:plot_len, node_idx], label='GAN修复结果', color='red', linestyle='--')

plt.title(f'PEMS08 数据修复效果 (MAE: {mae:.4f})')
plt.legend()
plt.show()