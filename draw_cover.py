import matplotlib.pyplot as plt
import numpy as np

# ================= 数据准备 =================
# 数据来源: image_3ec97f.png 表格
# 将百分数数据除以 100 转换为小数 (例如 20.01 -> 0.2001)
shots = [1, 2, 4, 8, 16, 32]

data = {
    "CrossModal":   [x / 100 for x in [10.97, 11.53, 11.49, 16.85, 21.61, 26.61]],
    "TaskRes":      [x / 100 for x in [9.93, 10.55, 10.93, 13.16, 16.83, 21.46]],
    "LP++":         [x / 100 for x in [1.82, 2.40, 2.87, 5.11, 8.58, 15.22]],
    "CLAP":         [x / 100 for x in [10.46, 10.77, 11.32, 11.77, 13.23, 13.71]],
    "BayesAdapter": [x / 100 for x in [12.01, 12.25, 15.92, 19.09, 24.70, 26.84]],
    # 您的新方法 vbll+lora
    "vbll+lora":    [x / 100 for x in [18.19, 22.17, 26.52, 31.36, 36.63, 40.03]]
}

# ================= 绘图设置 =================
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.linewidth': 1.5,
})

# 定义颜色和标记 (参考之前的风格)
styles = {
    "CrossModal":   {'color': '#d62728', 'marker': 'o', 'label': 'CrossModal'}, # 红
    "TaskRes":      {'color': '#2ca02c', 'marker': 'o', 'label': 'TaskRes'},    # 绿
    "LP++":         {'color': '#ff7f0e', 'marker': 'o', 'label': 'LP++'},       # 橙
    "CLAP":         {'color': '#1f77b4', 'marker': 'o', 'label': 'CLAP'},       # 蓝
    "BayesAdapter": {'color': 'black',   'marker': 'o', 'label': 'BayesAdapter'}, # 黑
    # vbll+lora 高亮显示
    "vbll+lora":    {'color': '#9467bd', 'marker': '*', 'label': 'vbll+lora', 'linewidth': 2.5, 'markersize': 9}
}

fig, ax = plt.subplots(figsize=(8, 6))

# 设置背景和网格 (复刻参考图风格)
ax.set_facecolor('#EAEAF2') # 浅灰背景
ax.grid(color='white', linestyle='-', linewidth=1.2) # 白色网格
ax.set_axisbelow(True)

# ================= 绘制线条 =================
for name, values in data.items():
    style = styles.get(name, {'color': 'gray', 'marker': 'x'})
    
    # 使用 shots 的真实数值作为 X 坐标 -> 线性间距
    ax.plot(shots, values, 
            color=style['color'], 
            marker=style['marker'], 
            label=style.get('label', name),
            linewidth=style.get('linewidth', 1.5),
            markersize=style.get('markersize', 6))

# ================= 坐标轴设置 =================
# X轴
ax.set_xticks(shots)
ax.set_xticklabels(shots)
ax.set_xlim(0, 34) 
ax.set_xlabel("Number of shots", fontsize=14)

# Y轴
ax.set_ylabel("Coverage at 99% confidence", fontsize=14)

# 自动调整Y轴范围
# 因为 vbll+lora 达到了 0.44，我们将上限设为 0.5，比参考图的 0.2 要高
ax.set_ylim(0, 0.50)

# 图例 (放在左上角比较空旷的位置，或者根据遮挡情况调整)
ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='lightgray', fontsize=11)

plt.tight_layout()
save_path = 'coverage_99.png'
plt.savefig(save_path, dpi=300)
print(f"Plot saved to {save_path}")
plt.show()