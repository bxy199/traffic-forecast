import numpy as np
import os
from sklearn.preprocessing import StandardScaler

data_dir = r'D:\毕业设计\dataset'
datasets = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']

for ds in datasets:
    file_path = os.path.join(data_dir, f'{ds}.npz')
    if os.path.exists(file_path):
        # 加载
        data = np.load(file_path)['data'][:, :, 0]  # 提取流量

        # 归一化 (每个数据集独立进行)
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data)

        # 保存预处理后的结果，供 GAN 模型使用
        save_path = os.path.join(data_dir, f'{ds}_scaled.npy')
        np.save(save_path, scaled_data)

        print(f"{ds} 预处理完成，形状: {scaled_data.shape}，已保存至: {save_path}")