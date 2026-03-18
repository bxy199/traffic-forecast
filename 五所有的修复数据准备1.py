import torch
import numpy as np
import os

# 配置路径
data_src = r'D:\毕业设计\dataset'
base_path = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(base_path, 'results')  # 刚才存模型的地方


# 模型结构 (必须保持一致)
class Generator(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, dim)
        )

    def forward(self, x): return self.model(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
datasets = {'PEMS03': 358, 'PEMS04': 307, 'PEMS07': 883, 'PEMS08': 170}

print("正在导出修复后的干净数据...")
for ds, dim in datasets.items():
    # 加载带坑的数据
    missing_data = np.load(os.path.join(data_src, f'{ds}_random_missing.npy'))

    # 加载对应的 GAN 生成器
    netG = Generator(dim).to(device)
    netG.load_state_dict(torch.load(os.path.join(model_dir, f'generator_{ds}.pth')))
    netG.eval()

    # 修复
    with torch.no_grad():
        reconstructed = netG(torch.FloatTensor(missing_data).to(device)).cpu().numpy()

    # 保存为新文件：_fixed.npy
    save_path = os.path.join(data_src, f'{ds}_fixed.npy')
    np.save(save_path, reconstructed)
    print(f"✅ {ds} 修复数据已保存至: {save_path}")

print("\n所有修复数据准备就绪，可以开始写预测模型了！")