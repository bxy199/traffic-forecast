import torch
import torch.nn as nn
import numpy as np
import os


# --- 1. 准备预测用的滑动窗口数据 ---
def create_dataset(data, window_size=12, label_size=1):
    """
    用过去1小时(12个点)预测未来5分钟(1个点)
    """
    X, y = [], []
    for i in range(len(data) - window_size - label_size):
        X.append(data[i: i + window_size, :])
        y.append(data[i + window_size: i + window_size + label_size, :])
    return np.array(X), np.array(y)


# --- 2. 定义 LSTM 预测模型 ---
class TrafficPredictor(nn.Module):
    def __init__(self, node_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(node_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, node_dim)

    def forward(self, x):
        # x shape: (batch, window_size, node_dim)
        out, _ = self.lstm(x)
        # 取最后一个时间步的输出进行预测
        out = self.fc(out[:, -1, :])
        return out


# --- 3. 运行预测实验 (以 PEMS08 为例) ---
data_dir = r'D:\毕业设计\dataset'
ds_name = 'PEMS08'
node_dim = 170

# 加载你刚刚导出的 GAN 修复后的数据
data_fixed = np.load(os.path.join(data_dir, f'{ds_name}_fixed.npy'))

# 制作数据集
X, y = create_dataset(data_fixed)
# 划分训练集和测试集
split = int(len(X) * 0.8)
train_X = torch.FloatTensor(X[:split]).cuda() if torch.cuda.is_available() else torch.FloatTensor(X[:split])
train_y = torch.FloatTensor(y[:split]).squeeze().cuda() if torch.cuda.is_available() else torch.FloatTensor(
    y[:split]).squeeze()

# 初始化预测模型
model = TrafficPredictor(node_dim).cuda() if torch.cuda.is_available() else TrafficPredictor(node_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

print(f"开始训练 {ds_name} 的预测模型...")
for epoch in range(50):  # 预测模型通常收敛较快
    model.train()
    optimizer.zero_grad()
    pred = model(train_X)
    loss = criterion(pred, train_y)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/50] Prediction Loss: {loss.item():.4f}")

print(f"{ds_name} 预测模型训练完成！")