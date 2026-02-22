import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置区域 =================
CSV_FOLDER = './reliability_stats_csv' 
TARGET_DATASET = 'all' 
SAVE_PATH = 'aggregated_reliability_diagram_all_datasets.png'
# ===========================================

def parse_bin_str(bin_str):
    try:
        clean_str = bin_str.replace('[', '').replace(')', '').replace(']', '')
        low, high = map(float, clean_str.split(','))
        return (low + high) / 2 * 100
    except:
        return None

def main():
    # 1. 获取文件列表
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
    
    print(f"Found {len(csv_files)} CSV files for processing.")
    if not csv_files:
        print("No CSV files found. Please check the path and dataset name.")
        return

    # 2. 聚合数据
    bins_agg = {}
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            if 'confidence_bin' not in df.columns:
                continue
            for idx, row in df.iterrows():
                bin_str = row['confidence_bin']
                n = row['num_samples']
                if n == 0: continue
                conf = row['mean_confidence']
                acc = row['accuracy']
                if idx not in bins_agg:
                    bins_agg[idx] = {'bin_str': bin_str, 'w_conf': 0, 'w_acc': 0, 'samples': 0}
                bins_agg[idx]['w_conf'] += conf * n
                bins_agg[idx]['w_acc'] += acc * n
                bins_agg[idx]['samples'] += n
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    # 3. 计算聚合结果
    final_results = []
    sorted_keys = sorted(bins_agg.keys())
    for k in sorted_keys:
        item = bins_agg[k]
        n = item['samples']
        if n > 0:
            avg_conf = item['w_conf'] / n
            avg_acc = item['w_acc'] / n
            midpoint = parse_bin_str(item['bin_str'])
            final_results.append({
                'bin_mid': midpoint,
                'confidence': avg_conf * 100,
                'accuracy': avg_acc * 100,
                'samples': n
            })

    if not final_results:
        print("No valid data to plot.")
        return

    # 4. 绘图
    plt.figure(figsize=(10, 8))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.rcParams.update({'font.size': 18})

    # 完美校准线
    plt.plot([0, 100], [0, 100], color='gray', linestyle='--', linewidth=1.5, label='Perfect Calibration')

    # 设置坐标轴刻度（每10单位）
    plt.xticks(range(0, 101, 10))
    plt.yticks(range(0, 101, 10))

    midpoints = [r['bin_mid'] for r in final_results]
    confs = [r['confidence'] for r in final_results]
    accs = [r['accuracy'] for r in final_results]
    bin_width = 100 / len(final_results)

    for i, x in enumerate(midpoints):
        if x is None: continue
        acc = accs[i]
        conf = confs[i]
        left = x - bin_width / 2
        right = x + bin_width / 2
        bottom = min(acc, conf)
        height = abs(acc - conf)
        
        plt.bar(x=left, height=height, bottom=bottom, width=bin_width, 
                align='edge', color='pink', alpha=0.6, edgecolor='none', 
                label='Gap' if i == 0 else "")
        plt.hlines(y=conf, xmin=left, xmax=right, colors='green', linewidth=4, 
                   label='Confidence' if i == 0 else "", alpha=0.8)
        plt.hlines(y=acc, xmin=left, xmax=right, colors='blue', linewidth=4, 
                   label='Accuracy' if i == 0 else "", alpha=0.8)

    # 坐标轴标签（按要求修改）
    plt.xlabel('Confidence score', fontsize=20)
    plt.ylabel('Accuracy and Confidence', fontsize=20)
    
    # 移除标题（关键修改）
    plt.title('')  
    
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.legend(loc='upper left', fontsize=16)
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=300)
    print(f"Plot saved to {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    main()