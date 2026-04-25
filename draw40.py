import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# 创建数据
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})

x = np.array(['Original', 'Mild', 'Moderate', 'Severe', 'Extreme'])  # 横坐标
bar_data = np.array([0.9565, 0.9508, 0.7508, 0.6649, 0.6462])  # 柱状图数据precision
line_data = np.array([0.9572, 0.9457, 0.8322, 0.5703, 0.3552])  # 折线图数据map50

fig, ax1 = plt.subplots(figsize=(10, 6))

# 第一个Y轴（柱状图）
ax1.bar(x, bar_data,width=0.4, color='skyblue', alpha=0.7, label='Precision')
ax1.set_ylabel('Precision')
ax1.yaxis.set_major_formatter(PercentFormatter(1.0))


# 第二个Y轴（折线图）
ax2 = ax1.twinx()
ax2.plot(x, line_data, color='orange', marker='o', label='mAP50')
ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
ax2.set_ylabel('mAP50')

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# plt.title('', fontsize=14)
plt.savefig('plot.png', dpi=300, bbox_inches='tight')
plt.show()

