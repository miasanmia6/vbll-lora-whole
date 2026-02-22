import matplotlib.pyplot as plt
import numpy as np

# ================= 数据准备 =================
# 来源: image_3e55c0.png 表格
# 这是一个字典，key是方法名，value是对应 [1, 2, 4, 8, 16, 32] shots 的 Accuracy
shots = [1, 2, 4, 8, 16, 32] # 这里的数值将直接作为X轴坐标

data = {
    "CrossModal":   [69.79, 71.56, 74.32, 77.08, 80.19, 82.28],
    "TaskRes":      [70.63, 73.21, 75.87, 78.24, 80.77, 82.65],
    "LP++":         [69.99, 72.55, 75.19, 77.48, 79.68, 80.94],
    "CLAP":         [70.77, 73.42, 76.37, 78.45, 80.77, 82.10],
    "BayesAdapter": [68.78, 72.30, 75.52, 78.10, 80.82, 82.99],
    "vbll+lora":    [71.40, 75.17, 78.35, 81.35, 83.99, 86.32],
    "t-vbll+lora":  [72.03, 74.01, 76.37, 79.11, 81.97, 84.77], 
    "t-vbll+Newton-km": [72.02, 73.86, 76.31, 78.99, 81.62, 84.30],
    "t-vbll+unite-km": [72.02, 73.82, 76.30, 78.97, 81.65, 84.27]
}

# ================= 绘图设置 =================
# 设置全局字体和风格
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.linewidth': 1,
})

# 定义颜色和标记 (参考提供的图示风格)
styles = {
    "CrossModal":   {'color': '#d62728', 'marker': 'o', 'label': 'CrossModal'}, # 红
    "TaskRes":      {'color': '#2ca02c', 'marker': 'o', 'label': 'TaskRes'},    # 绿
    "LP++":         {'color': '#ff7f0e', 'marker': 'o', 'label': 'LP++'},       # 橙
    "CLAP":         {'color': '#1f77b4', 'marker': 'o', 'label': 'CLAP'},       # 蓝
    "BayesAdapter": {'color': 'black',   'marker': 'o', 'label': 'BayesAdapter'}, # 黑
    # 您的数据表中加粗的项，作为 Ours 高亮
    "vbll+lora":    {'color': '#9467bd', 'marker': '*', 'label': 'vbll+lora', 'linewidth': 2.5, 'markersize': 9}, # 紫
    "t-vbll+lora":  {'color': '#8c564b', 'marker': '*', 'label': 't-vbll+lora', 'linewidth': 2.5, 'markersize': 9}, # 棕
    "t-vbll+Newton-km":  {'color': '#e377c2', 'marker': '*', 'label': 't-vbll+Newton-km', 'linewidth': 2.5, 'markersize': 9},# 粉
    "t-vbll+unite-km":  {'color': '#7f7f7f', 'marker': '*', 'label': 't-vbll+unite-km', 'linewidth': 2.5, 'markersize': 9} # 灰
}

# 创建画布
fig, ax = plt.subplots(figsize=(8, 6))

# 设置背景色 (模仿参考图的浅灰底)
ax.set_facecolor('#EAEAF2')
# 设置网格线为白色 (反白网格)
ax.grid(color='white', linestyle='-', linewidth=1.2)
ax.set_axisbelow(True) 

# ================= 绘制线条 =================
for name, values in data.items():
    style = styles.get(name, {'color': 'gray', 'marker': 'x'})
    # 关键点：直接使用 shots 列表 [1, 2, 4...] 作为 X 坐标
    ax.plot(shots, values, 
            color=style['color'], 
            marker=style['marker'], 
            label=style.get('label', name),
            linewidth=style.get('linewidth', 1.5),
            markersize=style.get('markersize', 5))

# ================= 关键：X轴刻度设置 =================
# 强制显示 1, 2, 4, 8, 16, 32 这些刻度
ax.set_xticks(shots)
# 为了防止 1 和 2 的标签重叠，或者太挤，可以稍微调整一下
# 由于是线性坐标，1和2确实会靠得很近，这是符合物理间距的
ax.set_xticklabels(shots, fontsize=12)

ax.set_xlabel("Number of shots", fontsize=14)
ax.set_ylabel("Accuracy (%)", fontsize=14)

# 设置 X 轴范围，留出一点边缘空间
ax.set_xlim(0, 34)

# Y轴范围自动调整
all_values = [v for sublist in data.values() for v in sublist]
ax.set_ylim(min(all_values) - 1, max(all_values) + 1.5)

# 图例设置
ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='lightgray', fontsize=11)

plt.tight_layout()
save_path = 'accuracy_shots.png'
plt.savefig(save_path, dpi=300)
print(f"Plot saved to {save_path}")
plt.show()