import matplotlib.pyplot as plt
import numpy as np

# ================= 数据准备 =================
# 数据来源: image_3e6f6d.png 表格
# 为了匹配参考图 (image_3e6fc8.png) 的Y轴 (0.04, 0.06...)
# 我们将表格中的百分数数据除以 100
shots = [1, 2, 4, 8, 16, 32]

data = {
    "CrossModal":   [x / 100 for x in [5.21, 5.02, 4.20, 3.45, 2.95, 2.48]],
    "TaskRes":      [x / 100 for x in [4.47, 4.28, 5.24, 4.73, 4.42, 3.70]],
    "LP++":         [x / 100 for x in [11.25, 9.58, 9.34, 7.96, 7.04, 4.95]],
    "CLAP":         [x / 100 for x in [4.39, 4.26, 5.09, 5.42, 6.13, 6.81]],
    "BayesAdapter": [x / 100 for x in [6.10, 4.59, 3.61, 3.16, 2.87, 2.67]],
    # 您的新方法 vbll+lora
    "vbll+lora":    [x / 100 for x in [1.75, 1.61, 1.53, 1.46, 1.44, 1.32]],
    "t-vbll+lora":  [x / 100 for x in [2.82, 2.61, 2.51, 2.53, 2.03, 2.42]],
    "t-vbll+Newton-km":  [x / 100 for x in [1.88, 1.89, 1.60, 1.55, 1.44, 1.50]], # 与 t-vbll+lora 相同
    "t-vbll+unite-km":  [x / 100 for x in [1.89, 1.84, 1.57, 1.51, 1.47, 1.54]] # 与 t-vbll+lora 相同
}

# ================= 绘图设置 =================
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.linewidth': 1.5, # 加粗边框
})

# 颜色映射 (参考 image_3e6fc8.png)
styles = {
    "CrossModal":   {'color': '#d62728', 'marker': 'o', 'label': 'CrossModal'}, # 红
    "TaskRes":      {'color': '#2ca02c', 'marker': 'o', 'label': 'TaskRes'},    # 绿
    "LP++":         {'color': '#ff7f0e', 'marker': 'o', 'label': 'LP++'},       # 橙
    "CLAP":         {'color': '#1f77b4', 'marker': 'o', 'label': 'CLAP'},       # 蓝
    "BayesAdapter": {'color': 'black',   'marker': 'o', 'label': 'BayesAdapter'}, # 黑
    # vbll+lora 高亮显示 (紫色星号)
    "vbll+lora":    {'color': '#9467bd', 'marker': '*', 'label': 'vbll+lora', 'linewidth': 2.5, 'markersize': 9},
    "t-vbll+lora":  {'color': '#8c564b', 'marker': '*', 'label': 't-vbll+lora', 'linewidth': 2.5, 'markersize': 9}, # 棕
    "t-vbll+Newton-km":  {'color': '#e377c2', 'marker': '*', 'label': 't-vbll+Newton-km', 'linewidth': 2.5, 'markersize': 9},# 粉
    "t-vbll+unite-km":  {'color': '#7f7f7f', 'marker': '*', 'label': 't-vbll+unite-km', 'linewidth': 2.5, 'markersize': 9} # 灰
}

fig, ax = plt.subplots(figsize=(8, 6))

# 设置背景和网格 (复刻参考图风格)
ax.set_facecolor('#EAEAF2') # 浅灰背景
ax.grid(color='white', linestyle='-', linewidth=1.2) # 白色网格
ax.set_axisbelow(True)

# ================= 绘制线条 =================
for name, values in data.items():
    style = styles.get(name, {'color': 'gray', 'marker': 'x'})
    
    # 使用 shots 的真实数值作为 X 坐标 -> 产生非均匀视觉间距
    ax.plot(shots, values, 
            color=style['color'], 
            marker=style['marker'], 
            label=style.get('label', name),
            linewidth=style.get('linewidth', 1.5),
            markersize=style.get('markersize', 6))

# ================= 坐标轴设置 =================
# X轴: 强制显示特定刻度
ax.set_xticks(shots)
ax.set_xticklabels(shots)
ax.set_xlim(0, 34) # 限制范围，留出边缘
ax.set_xlabel("Number of shots", fontsize=14)

# Y轴
ax.set_ylabel("Expected Calibration Error", fontsize=14)
# 调整Y轴范围，使其看起来像参考图 (0.0 到 0.12 左右)
# 注意 vbll+lora 的值很低 (0.01左右)，所以下限设为 0
ax.set_ylim(0, 0.12)

# 图例
ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray', fontsize=11)

plt.tight_layout()
save_path = 'ece_shots.png'
plt.savefig(save_path, dpi=300)
print(f"Plot saved to {save_path}")
plt.show()