import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_grouped_map(csv_path):
    df = pd.read_csv(csv_path)

    labels = df['Group'].tolist()
    base_map = df['mAP_Baseline'].tolist()
    atfl_map = df['mAP_GPYOLO'].tolist()
    gains = df['Gain'].tolist()

    x = np.arange(len(labels))
    width = 0.35  # 柱子的宽度

    # 学术期刊字体设置
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

    # 绘制两组柱状图
    rects1 = ax.bar(x - width / 2, base_map, width, label='Baseline (w/o ATFL)', color='#7FB3D5', edgecolor='black',
                    zorder=3)
    rects2 = ax.bar(x + width / 2, atfl_map, width, label='GPYOLO (with ATFL)', color='#C0392B', edgecolor='black',
                    zorder=3)

    # 设置坐标轴标签与标题
    ax.set_ylabel('mAP@0.5 (%)', fontweight='bold', fontsize=12)
#    ax.set_title('Performance Comparison Across Head, Mid, and Tail Classes', fontweight='bold', fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold', fontsize=11)
    ax.set_ylim(0, max(max(base_map), max(atfl_map)) + 15)  # 留出顶部空间显示文字

    # 添加网格线
    ax.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

    # 在 GPYOLO 柱子上方添加增量标注
    for i in range(len(x)):
        gain_val = gains[i]
        color = 'green' if gain_val >= 0 else 'red'
        sign = '+' if gain_val >= 0 else ''
        # 在红柱子上标注增益
        ax.annotate(f"{sign}{gain_val}%",
                    xy=(x[i] + width / 2, atfl_map[i]),
                    xytext=(0, 3),  # 垂直偏移3个点
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=color)

        # 可选：在原柱子上也标上具体数值
        # ax.text(x[i] - width/2, base_map[i] + 1, f"{base_map[i]}", ha='center', fontsize=9)
        # ax.text(x[i] + width/2, atfl_map[i] + 7, f"{atfl_map[i]}", ha='center', fontsize=9)

    ax.legend(loc='upper left', framealpha=1, edgecolor='black')

    # 去掉右侧和顶部的边框线，呈现 Nature 极简风格
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('grouped_tail_performance.png', format='png', bbox_inches='tight')
    print("图表已生成并保存为: grouped_tail_performance.png")
    plt.show()


if __name__ == "__main__":
    plot_grouped_map("grouped_atfl_results.csv")