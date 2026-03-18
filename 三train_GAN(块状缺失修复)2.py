import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. 环境与模型加载
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = r'D:\毕业设计\dataset'
node_dim = 170  # PEMS08的节点数

# 重新定义生成器结构 (必须和训练时一致)
class Generator(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, dim)
        )
    def forward(self, x): return self.model(x)

netG = Generator(node_dim).to(device)
netG.load_state_dict(torch.load('generator_pems08.pth'))
netG.eval() # 切换到预测模式

# 2. 准备测试数据 (加载那个带坑的块状缺失数据)
orig = np.load(os.path.join(data_dir, 'PEMS08_scaled.npy'))
missing = np.load(os.path.join(data_dir, 'PEMS08_block_missing.npy'))

# 3. 进行修复
input_tensor = torch.FloatTensor(missing).to(device)
with torch.no_grad():
    reconstructed = netG(input_tensor).cpu().numpy()

# 4. 可视化对比
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(15, 6))
node_idx = 0 # 观察第0个节点
plot_len = 288 # 观察第一天

plt.plot(orig[:plot_len, node_idx], label='原始真实值', color='blue', alpha=0.4)
plt.plot(missing[:plot_len, node_idx], label='缺失状态', color='green', linewidth=2)
plt.plot(reconstructed[:plot_len, node_idx], label='GAN修复结果', color='red', linestyle='--')

plt.title('PEMS08 数据修复效果对比')
plt.legend()
plt.show()