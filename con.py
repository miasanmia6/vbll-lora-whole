import torch
import numpy as np
import clip
from tqdm import tqdm
from collections import defaultdict
import pandas as pd
import os

from datasets import build_dataset
from datasets.utils import build_data_loader
from run_utils import set_random_seed
from clip.model import VBLL_CLIP
from loralib.utils import apply_lora, load_lora

# ==============================================================================
# 配置
# ==============================================================================
class Config:
    def __init__(self):
        self.dataset = 'imagenet'
        # self.shots = 2  <-- 这里的 shots 会在循环中动态修改
        self.seeds = [1, 2, 3] 
        self.save_path = './output_checkpoints'
        self.filename = 'lora_weights'    
        self.backbone = 'ViT-B/16'
        self.root_path = ''
        self.position = 'all'
        self.encoder = 'both'
        self.params = ['q', 'k', 'v']
        self.r = 2
        self.alpha = 1
        self.dropout_rate = 0.25
        self.eval_only = True

def calc_metric_b(msp_scores, predictions, targets, threshold):
    """
    方法 B: 基于 MSP 阈值的统计
    1. 覆盖率 (Coverage): MSP > threshold 的样本占比
    2. 真实准确率 (Real Acc): 被选中样本的实际准确率
    """
    n = len(msp_scores)
    # 筛选
    mask = msp_scores > threshold
    covered_count = np.sum(mask)
    
    # 1. 计算覆盖率
    coverage = covered_count / n * 100
    
    # 2. 计算选中样本的真实准确率
    if covered_count == 0:
        real_acc = 0.0 # 没选中任何样本
    else:
        covered_preds = predictions[mask]
        covered_targets = targets[mask]
        real_acc = np.mean(covered_preds == covered_targets) * 100
    
    return coverage, real_acc

def main():
    args = Config()
    shots_list = [1, 2, 4, 8, 16, 32]
    thresholds = [0.99, 0.95, 0.90, 0.85, 0.80]
    
    # 用于存储最终汇总数据的大字典
    # final_results[shot][threshold] = {'cov_mean': ..., 'cov_std': ..., 'acc_mean': ..., 'acc_std': ...}
    final_results = defaultdict(dict)
    
    # 用于保存到 CSV 的列表
    csv_data = []

    print(f"🚀 MSP Threshold Analysis | Dataset: {args.dataset} | Shots: {shots_list}")

    # ==========================================================================
    # 1. 外层循环：遍历所有 Shot
    # ==========================================================================
    for shot in shots_list:
        args.shots = shot
        print(f"\n{'#'*80}")
        print(f"👉 Processing {shot}-Shots Task")
        print(f"{'#'*80}")

        # 1.1 准备数据 (每个 shot 需要重新构建 dataset)
        print(">> Preparing Dataset...")
        _, preprocess = clip.load(args.backbone)
        # 使用第一个 seed 初始化 dataset (test set 是固定的，train set 会随 shot 变，但这里只用 test)
        set_random_seed(args.seeds[0]) 
        dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
        
        if args.dataset == 'imagenet':
            test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=4, shuffle=False, pin_memory=True)
        else:
            test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False, num_workers=4)

        # 存储当前 shot 下所有 seed 的结果
        # current_shot_stats[threshold]['cov'] = [seed1, seed2, seed3]
        current_shot_stats = defaultdict(lambda: {'cov': [], 'acc': []})

        # ======================================================================
        # 2. 中层循环：遍历所有 Seed
        # ======================================================================
        for seed in args.seeds:
            print(f"\n   🔄 Processing Seed {seed}...")
            args.seed = seed
            set_random_seed(seed)

            # Code B 标准加载 (先上 GPU)
            clip_model, _ = clip.load(args.backbone) 
            vbll_clip_model = VBLL_CLIP(clip_model, regularization_weight=1e-4, num_classes=dataset.num_classes)
            vbll_clip_model = vbll_clip_model.cuda() # 关键：先上 GPU
            
            list_lora_layers = apply_lora(args, vbll_clip_model.clip_model)
            vbll_clip_model = vbll_clip_model.cuda() # 再次确认

            # 加载权重
            try:
                temp = load_lora(args, list_lora_layers, vbll_layer=vbll_clip_model.vbll_layer)
                loaded_temp = float(temp) if temp is not None and not isinstance(temp, tuple) else 1.0
            except FileNotFoundError:
                print(f"      ❌ Seed {seed} checkpoint missing! Skipping...")
                continue

            # 推理
            all_msp, all_preds, all_targets = [], [], []
            logit_scale = vbll_clip_model.clip_model.logit_scale.exp().item()
            vbll_clip_model.eval()
            
            with torch.no_grad():
                for images, target in tqdm(test_loader, desc="      Inference", leave=False):
                    images = images.cuda()
                    with torch.cuda.amp.autocast():
                        image_features = vbll_clip_model.encode_image(images)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    outs = vbll_clip_model.vbll_inference((logit_scale * image_features).float(), temperature=loaded_temp)
                    
                    probs = outs.predictive if hasattr(outs, 'predictive') else outs
                    vals, idxs = probs.max(dim=-1)
                    all_msp.append(vals.cpu())
                    all_preds.append(idxs.cpu())
                    all_targets.append(target)

            all_msp = torch.cat(all_msp).numpy()
            all_preds = torch.cat(all_preds).numpy()
            all_targets = torch.cat(all_targets).numpy()

            # 计算各阈值指标并暂存
            for t in thresholds:
                cov, acc = calc_metric_b(all_msp, all_preds, all_targets, threshold=t)
                current_shot_stats[t]['cov'].append(cov)
                current_shot_stats[t]['acc'].append(acc)

            # 清理显存
            del vbll_clip_model, list_lora_layers, clip_model
            torch.cuda.empty_cache()

        # ======================================================================
        # 3. 汇总当前 Shot 的统计结果 (Mean ± Std)
        # ======================================================================
        print(f"\n   📊 Results for {shot}-Shots:")
        for t in thresholds:
            cov_vals = np.array(current_shot_stats[t]['cov'])
            acc_vals = np.array(current_shot_stats[t]['acc'])
            
            if len(cov_vals) == 0:
                print(f"      Warning: No valid seeds for threshold {t}")
                continue

            cov_mean, cov_std = np.mean(cov_vals), np.std(cov_vals)
            acc_mean, acc_std = np.mean(acc_vals), np.std(acc_vals)
            
            # 存入 final_results
            final_results[shot][t] = {
                'cov_mean': cov_mean, 'cov_std': cov_std,
                'acc_mean': acc_mean, 'acc_std': acc_std
            }
            
            # 存入 CSV data
            csv_data.append({
                'dataset': args.dataset,
                'shots': shot,
                'threshold': t,
                'coverage_mean': cov_mean,
                'coverage_std': cov_std,
                'real_acc_mean': acc_mean,
                'real_acc_std': acc_std,
                'num_seeds': len(cov_vals)
            })

    # ==========================================================================
    # 4. 最终打印所有结果的大表
    # ==========================================================================
    print("\n" + "="*120)
    print(f"🌍 GRAND SUMMARY: Reliability Analysis ({args.dataset})")
    print("="*120)
    
    # 表头
    header = f"{'Shot':<6} | {'Threshold':<10} | {'Coverage (%)':<30} | {'Real Accuracy (%)':<30}"
    print(header)
    print("-" * 120)

    for shot in shots_list:
        for t in thresholds:
            if t in final_results[shot]:
                res = final_results[shot][t]
                cov_str = f"{res['cov_mean']:6.2f} ± {res['cov_std']:4.2f}"
                acc_str = f"{res['acc_mean']:6.2f} ± {res['acc_std']:4.2f}"
                thresh_str = f"> {t:.2f}"
                
                print(f"{shot:<6} | {thresh_str:<10} | {cov_str:<30} | {acc_str:<30}")
            else:
                print(f"{shot:<6} | {t:<10} | {'N/A':<30} | {'N/A':<30}")
        print("-" * 120) # 每个 shot 之间画条线分隔

    print("="*120)

    # ==========================================================================
    # 5. 保存 CSV
    # ==========================================================================
    if csv_data:
        os.makedirs(args.save_path, exist_ok=True)
        csv_filename = f"full_reliability_stats_{args.dataset}.csv"
        csv_path = os.path.join(args.save_path, csv_filename)
        
        df = pd.DataFrame(csv_data)
        # 调整列顺序
        cols = ["dataset", "shots", "threshold", "coverage_mean", "coverage_std", "real_acc_mean", "real_acc_std", "num_seeds"]
        df = df[cols]
        
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Full statistics saved to: {csv_path}")

if __name__ == '__main__':
    main()