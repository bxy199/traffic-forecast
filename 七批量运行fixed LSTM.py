import torch
import torch.nn as nn
import numpy as np
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error

# --- 1. 配置与设备自适应 ---
# 检查 GPU 是否可用，不可用则使用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的计算设备: {device}")

data_dir = r'D:\毕业设计\dataset'
base_path = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(base_path, 'results')

# 确保保存目录存在
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

datasets_info = {'PEMS03': 358, 'PEMS04': 307, 'PEMS07': 883, 'PEMS08': 170}


# 定义模型结构
class TrafficPredictor(nn.Module):
    def __init__(self, node_dim):
        super().__init__()
        self.lstm = nn.LSTM(node_dim, 64, batch_first=True)
        self.fc = nn.Linear(64, node_dim)

    def forward(self, x):
        # x shape: (batch, window, node_dim)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])  # 取序列最后一个时间步


def create_dataset(data, window=12):
    X, y = [], []
    for i in range(len(data) - window - 1):
        X.append(data[i:i + window, :])
        y.append(data[i + window, :])
    return torch.FloatTensor(np.array(X)), torch.FloatTensor(np.array(y))


# --- 2. 批量训练循环 ---
pred_stats = []

for ds, dim in datasets_info.items():
    print(f"\n" + "=" * 40)
    print(f"正在处理数据集: {ds}")

    fixed_path = os.path.join(data_dir, f'{ds}_fixed.npy')
    if not os.path.exists(fixed_path):
        print(f"❌ 跳过 {ds}：未找到修复后的数据文件 {fixed_path}")
        continue

    # 加载数据
    data = np.load(fixed_path)
    X, y = create_dataset(data)

    # 划分训练集和测试集 (80% 训练, 20% 测试)
    split = int(len(X) * 0.8)
    # 使用 .to(device) 代替 .cuda()
    train_X, test_X = X[:split].to(device), X[split:].to(device)
    train_y, test_y = y[:split].to(device), y[split:].to(device)

    # 初始化模型并搬运到指定设备
    model = TrafficPredictor(dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    crit = nn.MSELoss()

    # 开始训练
    print(f"开始训练 {ds} 预测模型...")
    for e in range(50):
        model.train()
        opt.zero_grad()
        output = model(train_X)
        loss = crit(output, train_y)
        loss.backward()
        opt.step()

        if (e + 1) % 10 == 0:
            print(f"Epoch [{e + 1}/50] Loss: {loss.item():.4f}")

    # 测试集评价
    model.eval()
    with torch.no_grad():
        preds = model(test_X).cpu().numpy()
        truth = test_y.cpu().numpy()
        mae = mean_absolute_error(truth, preds)

    # 记录结果
    pred_stats.append({'Dataset': ds, 'Predict_MAE': round(mae, 4)})

    # 保存预测模型权重
    model_save_path = os.path.join(save_dir, f'lstm_{ds}.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f"✅ {ds} 预测训练完成! 测试集 MAE: {mae:.4f}")

# --- 3. 保存最终报表 ---
if pred_stats:
    df = pd.DataFrame(pred_stats)
    report_path = os.path.join(save_dir, 'prediction_report.csv')
    df.to_csv(report_path, index=False, encoding='utf_8_sig')
    print("\n" + "!" * 40)
    print(f"所有预测实验已完成！汇总表格存放在: {report_path}")
    print(df)