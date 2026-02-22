import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置区域 =================
# CSV 文件所在的根文件夹路径
CSV_FOLDER = './reliability_stats_csv' 

# 要分析的数据集名称 ('all' 代表读取所有子文件夹下的所有 CSV)
TARGET_DATASET = 'all' 

# 图片保存路径
SAVE_PATH = 'confidence_histogram_with_vertical_lines_all.png'
# ===========================================

def parse_bin_range(bin_str):
    """
    解析 bin 字符串，例如 "[0.1, 0.2)" -> (0.1, 0.2)
    """
    try:
        clean_str = bin_str.replace('[', '').replace(')', '').replace(']', '')
        low, high = map(float, clean_str.split(','))
        return low, high
    except:
        return None, None

def main():
    # 1. 获取文件列表 (支持递归搜索)
    if TARGET_DATASET == 'all':
        # 核心修改：使用 ** 和 recursive=True 搜索所有子目录
        search_pattern = os.path.join(CSV_FOLDER, "**", "*.csv")
        csv_files = glob.glob(search_pattern, recursive=True)
    else:
        # 如果指定特定数据集，先看有没有同名子文件夹
        target_dir = os.path.join(CSV_FOLDER, TARGET_DATASET)
        if os.path.isdir(target_dir):
            search_pattern = os.path.join(target_dir, "*.csv")
            csv_files = glob.glob(search_pattern)
        else:
            # 否则在根目录找
            search_pattern = os.path.join(CSV_FOLDER, f"{TARGET_DATASET}_*.csv")
            csv_files = glob.glob(search_pattern)
    
    print(f"Scanning {CSV_FOLDER} for dataset: {TARGET_DATASET}")
    print(f"Found {len(csv_files)} CSV files for processing.")

    if not csv_files:
        print(f"No CSV files found in {CSV_FOLDER}. Please check directory structure.")
        return

    print("Aggregating data...")

    # 2. 全局聚合变量
    total_samples_global = 0
    weighted_acc_sum_global = 0
    weighted_conf_sum_global = 0
    
    # 存储每个 bin 的样本数，用于画直方图
    # key: bin_low (例如 0.0, 0.1 ...)
    bins_counts = {}
    bins_labels = {} 

    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            if 'confidence_bin' not in df.columns: continue
            
            for idx, row in df.iterrows():
                bin_str = row['confidence_bin']
                n = row['num_samples']
                conf = row['mean_confidence']
                acc = row['accuracy']
                
                low, high = parse_bin_range(bin_str)
                if low is None: continue
                
                # --- 1. 累加用于计算全局平均 ---
                total_samples_global += n
                weighted_conf_sum_global += conf * n
                weighted_acc_sum_global += acc * n
                
                # --- 2. 累加用于画直方图 ---
                key = low
                if key not in bins_counts:
                    bins_counts[key] = 0
                    bins_labels[key] = f"{low:.1f}-{high:.1f}"
                
                bins_counts[key] += n
                
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    if total_samples_global == 0:
        print("No samples found.")
        return

    # 3. 计算全局平均值 (Scalars)
    global_avg_acc = weighted_acc_sum_global / total_samples_global
    global_avg_conf = weighted_conf_sum_global / total_samples_global

    print(f"Global Avg Accuracy:   {global_avg_acc:.4f}")
    print(f"Global Avg Confidence: {global_avg_conf:.4f}")

    # 4. 准备直方图数据
    sorted_keys = sorted(bins_counts.keys())
    
    x_labels = [bins_labels[k] for k in sorted_keys]
    y_values = [(bins_counts[k] / total_samples_global) * 100 for k in sorted_keys]
    
    # 5. 绘图
    plt.figure(figsize=(8, 6))
    plt.rcParams.update({'font.size': 14})

    # --- A. 画柱状图 ---
    x_pos = np.arange(len(x_labels))
    bars = plt.bar(x_pos, y_values, width=0.9, color='#1f77b4', alpha=0.7, edgecolor='black', label='% of Samples')

    # 在柱子上标数值 (只标较高的)
    for bar in bars:
        height = bar.get_height()
        if height > 5: 
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    # --- B. 画垂直线 (Avg Acc & Avg Conf) ---
    n_bins = len(x_labels)
    
    # 映射公式: value * n_bins - 0.5 
    # 解释: 0.05(bin 0 center) -> 0.0; 0.15(bin 1 center) -> 1.0
    bin_width = 1.0 / n_bins
    x_acc = (global_avg_acc / bin_width) - 0.5
    x_conf = (global_avg_conf / bin_width) - 0.5

    # 绘制 Avg Accuracy 线 (蓝色虚线)
    plt.axvline(x=x_acc, color='blue', linestyle='--', linewidth=3, 
                label=f'Avg Acc: {global_avg_acc:.3f}')
    
    # 绘制 Avg Confidence 线 (红色虚线)
    plt.axvline(x=x_conf, color='red', linestyle='--', linewidth=3, 
                label=f'Avg Conf: {global_avg_conf:.3f}')

    # --- C. 设置标签和标题 ---
    plt.xlabel('Confidence', fontsize=16)
    plt.ylabel('% of Samples', fontsize=16)
    
    # 标题显示 Aggregate
    title_text = f"Confidence Histogram\nAggregated (All Datasets)" if TARGET_DATASET == 'all' else f"Confidence Histogram\n{TARGET_DATASET}"
    plt.title(title_text, fontsize=18)
    
    plt.xticks(x_pos, x_labels, rotation=45)
    plt.ylim(0, max(y_values) * 1.3) # 留出更多空间给图例
    
    plt.legend(loc='upper left', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=300)
    print(f"Plot saved to {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    main()