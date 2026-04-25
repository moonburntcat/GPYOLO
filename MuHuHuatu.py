import matplotlib.pyplot as plt
import numpy as np

# ================= 填入你的实际数据 =================
# 将第一步代码输出的 map50 数组填在这里。
# 第一个数据为你论文中的原始基线数据 0.9572 (95.72%) [cite: 16]
map50_scores = [0.989, 0.9868, 0.9751, 0.9114, 0.6976] # 这里是演示数据，请替换！
# ====================================================

# X 轴标签
levels = ['Level 0\n(Original)', 'Level 1\n(Mild)', 'Level 2\n(Moderate)', 'Level 3\n(Severe)', 'Level 4\n(Extreme)']

# 设置全局字体大小，适应学术期刊要求
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

# 创建画布
plt.figure(figsize=(9, 6))

# 绘制折线图：使用实心圆点，较粗的线条，学术常用的蓝色
plt.plot(levels, map50_scores, marker='o', markersize=9, linestyle='-', linewidth=2.5, color='#1f77b4', label='DMYOLO mAP@0.5')

# 在每个数据点上方添加具体的数值标签 (百分比格式)
for i, score in enumerate(map50_scores):
    plt.text(i, score + 0.015, f"{score*100:.1f}%", ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333333')

# 设置图表标题和坐标轴标签
#plt.title('DMYOLO Performance Degradation under Simulated Turbidity', fontsize=15, fontweight='bold', pad=15)
plt.xlabel('Simulated Turbidity Degradation Level', fontsize=13, fontweight='bold', labelpad=10)
plt.ylabel('mAP@0.5', fontsize=13, fontweight='bold', labelpad=10)

# 设置 Y 轴范围，留出顶部空间显示数据标签
min_score = min(map50_scores)
plt.ylim(max(0.0, min_score - 0.1), 1.05)

# 添加虚线网格，提升可读性
plt.grid(True, linestyle='--', alpha=0.6)

# 添加图例
plt.legend(loc='lower left', fontsize=12, framealpha=0.9)

# 调整布局以防标签被截断
plt.tight_layout()

# 保存为 300 DPI 的高清图片，满足期刊要求
plt.savefig('turbidity_degradation_curve.png', dpi=300, bbox_inches='tight')
plt.savefig('turbidity_degradation_curve.pdf', bbox_inches='tight') # 同时保存矢量图格式

# 显示图表
plt.show()

print("✅ 折线图已成功保存为 turbidity_degradation_curve.png 和 .pdf")