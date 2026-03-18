import numpy as np
import matplotlib.pyplot as plt
import os

# --- 绘图配置：消除警告并支持中文 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文
plt.rcParams['axes.unicode_minus'] = False  # 关键：解决负号 '-' 显示为方块及警告的问题


def generate_missing_data(data, random_rate=0.2, block_size=12):
    """
    生成缺失数据
    random_rate: 随机缺失比例
    block_size: 块状缺失长度（12个点代表1小时）
    """
    # 1. 生成随机缺失
    mask_random = np.random.rand(*data.shape) > random_rate
    data_random = data.copy()
    data_random[~mask_random] = 0

    # 2. 生成连续块状缺失
    data_block = data.copy()
    # 为每个节点单独模拟一段通信中断
    for n in range(data.shape[1]):
        start_point = np.random.randint(0, data.shape[0] - block_size)
        data_block[start_point: start_point + block_size, n] = 0

    return data_random, data_block


# 数据所在目录
data_dir = r'D:\毕业设计\dataset'
datasets = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']

# 循环处理四个数据集
for ds in datasets:
    input_file = os.path.join(data_dir, f'{ds}_scaled.npy')

    if not os.path.exists(input_file):
        print(f"跳过 {ds}：未找到预处理后的文件 {input_file}")
        continue

    # 加载标准化后的数据
    data = np.load(input_file)

    # 执行缺失模拟
    random_missing, block_missing = generate_missing_data(data)

    # 保存残缺数据，作为 GAN 模型的输入
    np.save(os.path.join(data_dir, f'{ds}_random_missing.npy'), random_missing)
    np.save(os.path.join(data_dir, f'{ds}_block_missing.npy'), block_missing)

    print(f"{ds} 缺失模拟数据已生成并保存。")

# --- 选一个数据集（如PEMS08）画图展示成果，放入论文素材 ---
# 重新加载刚才生成的 PEMS08 数据进行绘图
sample_ds = 'PEMS08'
orig = np.load(os.path.join(data_dir, f'{sample_ds}_scaled.npy'))
rand_m = np.load(os.path.join(data_dir, f'{sample_ds}_random_missing.npy'))
block_m = np.load(os.path.join(data_dir, f'{sample_ds}_block_missing.npy'))

plt.figure(figsize=(15, 8))
plot_len = 288  # 展示第一天数据
node_idx = 0  # 展示第一个节点

plt.subplot(3, 1, 1)
plt.plot(orig[:plot_len, node_idx], color='blue', label='原始完整流量')
plt.title(f'{sample_ds} 原始流量 (标准化后)')
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(rand_m[:plot_len, node_idx], color='red', label='20% 随机缺失')
plt.title('模拟传感器随机丢包 (随机缺失)')
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(block_m[:plot_len, node_idx], color='green', label='连续 1小时 中断')
plt.title('模拟通信链路故障 (块状缺失)')
plt.legend()

plt.tight_layout()
plt.show()