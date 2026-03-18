import numpy as np
import matplotlib.pyplot as plt
import os

# --- 绘图配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

data_dir = r'D:\毕业设计\dataset'
sample_ds = 'PEMS08'

# 加载数据
orig = np.load(os.path.join(data_dir, f'{sample_ds}_scaled.npy'))
# 我们这里重新模拟一次，为了拿到 start_point 这个变量来做放大镜
def get_demo_data(data, block_size=12):
    data_block = data.copy()
    # 随机选一个起始点
    start_point = np.random.randint(50, 200) # 选在白天，看得清楚
    data_block[start_point : start_point + block_size, 0] = 0
    return data_block, start_point

block_m, start_p = get_demo_data(orig)

# --- 绘图 ---
fig = plt.figure(figsize=(15, 10))

# 1. 原始全景
plt.subplot(4, 1, 1)
plt.plot(orig[:288, 0], color='blue', label='原始完整流量', alpha=0.5)
plt.title(f'{sample_ds} 原始数据全景')
plt.legend()

# 2. 块状缺失全景
plt.subplot(4, 1, 2)
plt.plot(block_m[:288, 0], color='green', label='块状缺失 (1小时)')
plt.title('模拟通信故障全景 (看起来和上面很像)')
plt.legend()

# 3. 重点：局部放大特写 (Zoom In)
plt.subplot(4, 1, 3)
# 放大镜范围：缺失点前后各加 12 个点
zoom_start = max(0, start_p - 12)
zoom_end = min(288, start_p + 24)

plt.plot(range(zoom_start, zoom_end), orig[zoom_start:zoom_end, 0],
         color='blue', linestyle='--', label='原始路径', alpha=0.3)
plt.plot(range(zoom_start, zoom_end), block_m[zoom_start:zoom_end, 0],
         color='green', marker='o', markersize=4, label='实际采样值')

# 用阴影标出缺失区间
plt.axvspan(start_p, start_p + 12, color='red', alpha=0.2, label='数据丢失区间')

plt.title(f'局部特写：第 {start_p} 到 {start_p+12} 时间步的数据丢失详情')
plt.xlabel('时间步 (5分钟/步)')
plt.ylabel('标准化流量')
plt.legend()

plt.tight_layout()
plt.show()

print(f"局部放大图已生成！缺失起始点：{start_p}")