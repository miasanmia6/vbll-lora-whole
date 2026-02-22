import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置区域 =================
# CSV 文件所在的根文件夹路径
CSV_FOLDER = './reliability_stats_csv' 

# 要分析的数据集名称（'all' 代表读取所有子文件夹下的所有 CSV）
TARGET_DATASET = 'all' 

# 图片保存路径
SAVE_PATH = 'aggregated_reliability_diagram_all_datasets.png'
# ===========================================

def parse_bin_str(bin_str):
    """
    解析 bin 字符串，例如 "[0.1, 0.2)" -> 0.15 (中点)
    """
    try:
        # 去掉括号和空格
        clean_str = bin_str.replace('[', '').replace(')', '').replace(']', '')
        low, high = map(float, clean_str.split(','))
        return (low + high) / 2 * 100  # 转为百分比
    except:
        return None

def main():
    # 1. 获取文件列表 (支持递归搜索)
    if TARGET_DATASET == 'all':
        # 核心修改：加入 "**" 和 recursive=True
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
    
    print(f"Found {len(csv_files)} CSV files for processing.")

    if not csv_files:
        print("No CSV files found. Please check the path and dataset name.")
        return

    # 2. 初始化聚合容器
    bins_agg = {} 

    # 3. 遍历读取并聚合
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            
            # 过滤无效文件
            if 'confidence_bin' not in df.columns:
                continue

            for idx, row in df.iterrows():
                # 假设 CSV 的 bin 顺序一致，直接用索引或解析 bin_str 均可
                # 这里使用解析 bin_str 的 low 值作为 key 更稳健
                bin_str = row['confidence_bin']
                
                # 简单解析获取 key (这里沿用您代码中的 idx 逻辑，假设顺序固定)
                bin_idx = idx 
                
                n = row['num_samples']
                if n == 0: continue 

                conf = row['mean_confidence']
                acc = row['accuracy']

                if bin_idx not in bins_agg:
                    bins_agg[bin_idx] = {'bin_str': bin_str, 'w_conf': 0, 'w_acc': 0, 'samples': 0}
                
                # 累加加权和
                bins_agg[bin_idx]['w_conf'] += conf * n
                bins_agg[bin_idx]['w_acc'] += acc * n
                bins_agg[bin_idx]['samples'] += n
                
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    # 4. 计算最终平均值
    final_results = []
    total_global_samples = 0
    total_ece_gap = 0

    sorted_keys = sorted(bins_agg.keys())
    
    for k in sorted_keys:
        item = bins_agg[k]
        n = item['samples']
        if n > 0:
            avg_conf = item['w_conf'] / n
            avg_acc = item['w_acc'] / n
            gap = np.abs(avg_conf - avg_acc)
            
            midpoint = parse_bin_str(item['bin_str'])
            
            final_results.append({
                'bin_mid': midpoint,
                'confidence': avg_conf * 100,
                'accuracy': avg_acc * 100,
                'gap': gap * 100,
                'samples': n
            })
            
            total_global_samples += n
            total_ece_gap += gap * n 

    global_ece = total_ece_gap / total_global_samples if total_global_samples > 0 else 0
    print(f"Aggregated ECE (All Datasets): {global_ece:.4f}")

    # 5. 绘图
    if not final_results:
        print("No valid data to plot.")
        return

    plt.figure(figsize=(10, 8))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.rcParams.update({'font.size': 18})

    plt.plot([0, 100], [0, 100], color='gray', linestyle='--', linewidth=1.5, label='Perfect Calibration')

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

    plt.text(95, 5, f'Overall ECE: {global_ece:.4f}', ha='right', va='bottom', 
             bbox=dict(facecolor='white', alpha=0.8), fontsize=20)
    
    plt.xlabel('Confidence (%)', fontsize=20)
    plt.ylabel('Accuracy (%)', fontsize=20)
    # 如果是 all，标题显示 Aggregated
    title_ds = "Aggregated (All Datasets)" if TARGET_DATASET == 'all' else TARGET_DATASET
    plt.title(f'Reliability Diagram - {title_ds}', fontsize=22)
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.legend(loc='upper left', fontsize=16)
    
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=300)
    print(f"Plot saved to {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    main()