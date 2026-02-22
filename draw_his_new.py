import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置区域 =================
CSV_FOLDER = './reliability_stats_csv' 
TARGET_DATASET = 'all' 
SAVE_PATH = 'confidence_histogram.png'
# ===========================================

def parse_bin_range(bin_str):
    try:
        clean_str = bin_str.replace('[', '').replace(')', '').replace(']', '')
        low, high = map(float, clean_str.split(','))
        return low, high
    except:
        return None, None

def main():
    if TARGET_DATASET == 'all':
        search_pattern = os.path.join(CSV_FOLDER, "**", "*.csv")
        csv_files = glob.glob(search_pattern, recursive=True)
    else:
        target_dir = os.path.join(CSV_FOLDER, TARGET_DATASET)
        if os.path.isdir(target_dir):
            search_pattern = os.path.join(target_dir, "*.csv")
            csv_files = glob.glob(search_pattern)
        else:
            search_pattern = os.path.join(CSV_FOLDER, f"{TARGET_DATASET}_*.csv")
            csv_files = glob.glob(search_pattern)
    
    print(f"Scanning {CSV_FOLDER} for dataset: {TARGET_DATASET}")

    if not csv_files:
        print(f"No CSV files found.")
        # 演示数据
        total_samples_global = 1000
        global_avg_acc = 0.829
        global_avg_conf = 0.829
        bins_counts = {0.0: 5, 0.1: 15, 0.2: 25, 0.3: 40, 0.4: 50, 
                       0.5: 60, 0.6: 58, 0.7: 66, 0.8: 95, 0.9: 586}
        sorted_keys = sorted(bins_counts.keys())
    else:
        print(f"Found {len(csv_files)} CSV files. Aggregating data...")
        total_samples_global = 0
        weighted_acc_sum_global = 0
        weighted_conf_sum_global = 0
        bins_counts = {}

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
                    
                    total_samples_global += n
                    weighted_conf_sum_global += conf * n
                    weighted_acc_sum_global += acc * n
                    
                    key = low
                    if key not in bins_counts:
                        bins_counts[key] = 0
                    bins_counts[key] += n
                    
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        if total_samples_global == 0:
            print("No samples found.")
            return

        global_avg_acc = weighted_acc_sum_global / total_samples_global
        global_avg_conf = weighted_conf_sum_global / total_samples_global
        sorted_keys = sorted(bins_counts.keys())

    print(f"Global Avg Accuracy:   {global_avg_acc:.4f}")
    print(f"Global Avg Confidence: {global_avg_conf:.4f}")

    # --- 绘图准备 ---
    x_centers = [k * 100 + 5 for k in sorted_keys]
    y_values = [(bins_counts[k] / total_samples_global) * 100 for k in sorted_keys]
    
    plt.rcParams.update({
        'font.size': 14,
        'axes.linewidth': 1.2, 
        'xtick.direction': 'in', 
        'ytick.direction': 'in', 
        'xtick.major.size': 6,   
        'ytick.major.size': 6,
    })

    plt.figure(figsize=(8, 5))

    # 画柱状图
    plt.bar(x_centers, y_values, width=9, color='#333333', alpha=0.9, edgecolor='#333333', linewidth=1)

    # --- 画垂直线 (调整部分) ---
    val_acc = global_avg_acc * 100
    val_conf = global_avg_conf * 100

    # 之前是 0.6，现在改成 0.15
    # 这样它们会紧贴在一起，看起来像是“几乎重叠”
    offset = 0.15 
    
    # Avg Confidence (绿色) - 往左微偏
    plt.axvline(x=val_conf - offset, color='tab:green', linestyle='--', linewidth=2, 
                label='Avg Conf.')
    
    # Avg Accuracy (蓝色) - 往右微偏
    plt.axvline(x=val_acc + offset, color='tab:blue', linestyle='--', linewidth=2, 
                label='Avg Acc.')

    plt.ylabel('% of samples', fontsize=16)
    plt.xlabel('Confidence score', fontsize=16)
    
    plt.xlim(0, 100)
    plt.xticks(np.arange(0, 101, 20))
    plt.ylim(0, max(y_values) * 1.2) 
    
    plt.legend(loc='upper left', fontsize=13, frameon=True, edgecolor='lightgray')
    plt.grid(True, which='major', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=300)
    print(f"Plot saved to {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    main()