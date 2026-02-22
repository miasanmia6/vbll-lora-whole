import numpy as np
import os
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

# =========================================================
# 1. 核心计算逻辑 (自动转换为 TNR 和 Accuracy)
# =========================================================

def load_scores():
    """读取 4 个分数文件"""
    files = {
        'Base_In': './softmax_scores/confidence_Base_In.txt',
        'Base_Out': './softmax_scores/confidence_Base_Out.txt',
        'Our_In': './softmax_scores/confidence_Our_In.txt',
        'Our_Out': './softmax_scores/confidence_Our_Out.txt'
    }

    # 检查文件
    for name, path in files.items():
        if not os.path.exists(path):
            print(f"❌ Error: 文件未找到: {path}")
            return None

    # 读取数据 (格式: 0, 0, score，取第3列)
    try:
        base_in = np.loadtxt(files['Base_In'], delimiter=',')[:, 2]
        base_out = np.loadtxt(files['Base_Out'], delimiter=',')[:, 2]
        our_in = np.loadtxt(files['Our_In'], delimiter=',')[:, 2]
        our_out = np.loadtxt(files['Our_Out'], delimiter=',')[:, 2]
    except Exception as e:
        print(f"❌ Error 读取数据失败: {e}")
        return None

    return base_in, base_out, our_in, our_out

def calculate_metrics(id_scores, ood_scores):
    """
    计算 TNR95, AUROC, Detection Accuracy, AUPR
    """
    # 1. 准备标签 (ID=1, OOD=0)
    y_true = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    y_scores = np.concatenate([id_scores, ood_scores])

    # ---------------------------
    # 1. AUROC (↑)
    # ---------------------------
    auroc = roc_auc_score(y_true, y_scores)

    # ---------------------------
    # 2. TNR95 (at TPR 95%) (↑)
    # ---------------------------
    # 逻辑：先算 FPR95，然后 1 - FPR95 就是 TNR95
    
    # 排序 ID 分数
    id_sorted = np.sort(id_scores)
    # 找到 95% TPR 的阈值 (保留 95% 的 ID 样本)
    threshold_idx = int(len(id_scores) * 0.05) 
    threshold = id_sorted[threshold_idx]
    
    # 计算 FPR (OOD 中有多少大于阈值)
    fpr95 = np.sum(ood_scores >= threshold) / float(len(ood_scores))
    
    # ✅ 转换为 TNR95
    tnr95 = 1.0 - fpr95

    # ---------------------------
    # 3. Detection Accuracy (↑)
    # ---------------------------
    # 逻辑：遍历所有阈值，找最小错误率，然后 1 - Error
    # 使用 sklearn 的 roc_curve 可以快速遍历所有有效阈值
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    
    # Detection Error = 0.5 * (1 - TPR) + 0.5 * FPR
    det_errors = 0.5 * (1 - tpr) + 0.5 * fpr
    min_det_error = np.min(det_errors)
    
    # ✅ 转换为 Detection Accuracy
    det_acc = 1.0 - min_det_error

    # ---------------------------
    # 4. AUPR In & Out (↑)
    # ---------------------------
    # AUPR In (ID is Positive)
    precision_in, recall_in, _ = precision_recall_curve(y_true, y_scores)
    aupr_in = auc(recall_in, precision_in)

    # AUPR Out (OOD is Positive)
    y_true_out = 1 - y_true 
    y_scores_out = -y_scores 
    precision_out, recall_out, _ = precision_recall_curve(y_true_out, y_scores_out)
    aupr_out = auc(recall_out, precision_out)

    return {
        'TNR95': tnr95,
        'AUROC': auroc,
        'DetAcc': det_acc,
        'AUPR_In': aupr_in,
        'AUPR_Out': aupr_out
    }

# =========================================================
# 2. 主执行函数
# =========================================================

def main():
    print("🚀 OOD Evaluation (Higher is Better Mode)")
    print("   Metrics: TNR95, AUROC, DetAcc, AUPR")
    print("   -----------------------------------------")

    # 1. 加载
    data = load_scores()
    if data is None: return
    base_in, base_out, our_in, our_out = data

    print(f"   ID Samples:  {len(base_in)}")
    print(f"   OOD Samples: {len(base_out)}")
    print("   -----------------------------------------")

    # 2. 计算
    print("   Calculating Baseline metrics...")
    metrics_base = calculate_metrics(base_in, base_out)

    print("   Calculating Our Method metrics...")
    metrics_our = calculate_metrics(our_in, our_out)

    # 3. 打印 (模仿论文格式)
    print("\n" + "="*65)
    print(f"{'METRIC (Higher is Better ↑)':<25} | {'BASELINE':<15} | {'OUR METHOD':<15}")
    print("-" * 61)
    
    keys = [
        ('TNR95', 'TNR95'),
        ('AUROC', 'AUROC'),
        ('Detection Acc', 'DetAcc'),
        ('AUPR In', 'AUPR_In'),
        ('AUPR Out', 'AUPR_Out')
    ]

    for label, key in keys:
        val_base = metrics_base[key] * 100
        val_our = metrics_our[key] * 100
        
        # 判断胜负
        mark = "✅" if val_our > val_base else "  "
        
        print(f"{label:<25} | {val_base:13.2f}% | {val_our:13.2f}% {mark}")

    print("="*65)

if __name__ == '__main__':
    main()