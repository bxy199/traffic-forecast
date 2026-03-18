import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# 1. 路径配置
DATA_DIR = r'D:\毕业设计\dataset'
SAVE_DIR = r'D:\毕业设计\图片'
# 确保文件夹存在
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    print(f"✅ 已创建文件夹: {SAVE_DIR}")

# 2. 数据集列表
datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]

# 设置全局字体（防止中文乱码，如果没有黑体可删除此行）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def draw_all_results():
    for ds in datasets:
        print(f"正在为 {ds} 生成可视化图片...")

        # --- 加载数据 ---
        try:
            original = np.load(os.path.join(DATA_DIR, f'{ds}_scaled.npy'))
            missing = np.load(os.path.join(DATA_DIR, f'{ds}_random_missing.npy'))
            fixed = np.load(os.path.join(DATA_DIR, f'{ds}_fixed.npy'))
            # 注意：这里假设你已经运行了预测脚本，且有保存预测值。如果暂无预测数组，先画修复图
        except FileNotFoundError as e:
            print(f"❌ 跳过 {ds}: 找不到相关.npy文件")
            continue

        # 选定展示参数：选第10个路段，展示1天（288个时间步）
        node_idx = 10
        show_len = 288

        # --- A. 绘制 GAN 修复对比图 (任务书要求5: 定性评估) ---
        plt.figure(figsize=(12, 5), dpi=300)
        plt.plot(original[:show_len, node_idx], label='原始真实数据', color='#1f77b4', linewidth=2, alpha=0.8)
        # 缺失值用散点表示，更直观
        mask = (missing[:show_len, node_idx] == 0)
        plt.scatter(np.where(mask)[0], original[:show_len, node_idx][mask],
                    color='red', s=10, label='模拟缺失点', zorder=3)
        plt.plot(fixed[:show_len, node_idx], label='GAN 修复数据', color='#2ca02c',
                 linestyle='--', linewidth=1.5)

        plt.title(f'{ds} 交通流 GAN 修复效果对比 (节点 {node_idx})', fontsize=14)
        plt.xlabel('时间步 (每5分钟)', fontsize=12)
        plt.ylabel('标准化流量', fontsize=12)
        plt.legend(loc='upper right')
        plt.grid(True, linestyle=':', alpha=0.6)

        save_path_gan = os.path.join(SAVE_DIR, f'{ds}_GAN修复对比图.png')
        plt.savefig(save_path_gan, bbox_inches='tight')
        plt.close()

        # --- B. 绘制误差分布图 (柱状图展示) ---
        # 这里模拟一个局部误差分析，展示前10个节点的平均误差
        errors = np.abs(original[:1000] - fixed[:1000])
        node_errors = np.mean(errors, axis=0)[:20]  # 取前20个节点

        plt.figure(figsize=(10, 4), dpi=300)
        plt.bar(range(len(node_errors)), node_errors, color='skyblue', edgecolor='black')
        plt.title(f'{ds} 前20个节点修复平均绝对误差 (MAE) 分布', fontsize=13)
        plt.xlabel('节点索引', fontsize=11)
        plt.ylabel('MAE', fontsize=11)

        save_path_err = os.path.join(SAVE_DIR, f'{ds}_节点误差分布图.png')
        plt.savefig(save_path_err, bbox_inches='tight')
        plt.close()

    print(f"\n✨ 所有数据集的图片已全部保存至: {SAVE_DIR}")
    print("📋 建议查看: " + ", ".join([f"{d}_GAN修复对比图.png" for d in datasets]))


if __name__ == "__main__":
    draw_all_results()