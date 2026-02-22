import torch
import numpy as np
import clip
from tqdm import tqdm
import os
import sys
import pandas as pd  # 新增：用于处理CSV

# 假设这些模块在你本地存在，保持引用
from datasets import build_dataset
from datasets.utils import build_data_loader
from run_utils import set_random_seed
from clip.model import VBLL_CLIP
from loralib.utils import apply_lora, load_lora

class Config:
    def __init__(self):
        self.dataset = 'imagenet'
        # 修改：定义需要遍历的所有 shot
        self.shots_list = [1, 2, 4, 8, 16, 32] 
        self.shots = 1  # 当前循环的 shot，会在 main 中动态更新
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
        # 新增：CSV保存路径
        self.csv_output_dir = './reliability_stats_csv'

def print_tensor_stats(name, tensor):
    with torch.no_grad():
        print(f"   📊 [Debug {name}] Shape: {tensor.shape} | Sum: {tensor.sum().item():.4f}")

# ==============================================================================
# 修改函数：保存分箱统计到 CSV (Save Reliability Stats to CSV)
# ==============================================================================
def save_reliability_to_csv(confidences, predictions, targets, save_path, n_bins=10):
    """
    计算统计数据并保存为 CSV 文件
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    # 准备列表存储数据
    data_list = []
    
    ece = 0.0
    total_samples = len(confidences)

    print(f"\n📊 Calculating Stats for CSV: {os.path.basename(save_path)}")

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        # 确定区间字符串格式，例如 "[0.1, 0.2)"
        # 注意：最后一个区间闭合 [0.9, 1.0]
        if i == n_bins - 1:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            bin_str = f"[{bin_lower:.1f}, {bin_upper:.1f}]"
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            bin_str = f"[{bin_lower:.1f}, {bin_upper:.1f})"
            
        bin_count = np.sum(in_bin)
        
        if bin_count > 0:
            avg_conf = np.mean(confidences[in_bin])
            avg_acc = np.mean(predictions[in_bin] == targets[in_bin])
            gap = avg_conf - avg_acc
            ece += np.abs(gap) * (bin_count / total_samples)
            
            data_list.append({
                'confidence_bin': bin_str,
                'mean_confidence': avg_conf,
                'accuracy': avg_acc,
                'num_samples': bin_count,
                'gap': gap
            })
        else:
            # 如果该分箱没有数据，也可以选择不记录或记录为NaN
            data_list.append({
                'confidence_bin': bin_str,
                'mean_confidence': 0.0,  # 或者 np.nan
                'accuracy': 0.0,         # 或者 np.nan
                'num_samples': 0,
                'gap': 0.0
            })

    # 创建 DataFrame
    df = pd.DataFrame(data_list)
    
    # 在最后添加一行 ECE 汇总信息 (可选，或者作为文件名的一部分，这里为了方便直接读)
    # 或者打印出来
    print(f"📉 Calculated ECE: {ece:.4f}")
    
    # 保存 ECE 到最后一行元数据，或者只需保存 bin 数据供 draw_ece.py 使用
    # 这里我们添加一列 metadata 或者直接保存
    # 为了兼容性，我们在文件末尾追加一行总计，或者你可以依赖外部代码计算 ECE
    # 这里选择：保存纯净的 bin 数据，并额外保存一个 info 文件，或者将 ECE 写在最后一行 comment
    
    # 将 ECE 添加到 DataFrame 的一个新列，所有行相同，方便读取
    df['overall_ece'] = ece
    
    # 保存 CSV
    df.to_csv(save_path, index=False)
    print(f"✅ CSV Saved to: {save_path}\n")

def main():
    args = Config()
    
    # 创建 CSV 输出目录
    output_dir = os.path.join(args.csv_output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🚀 STARTING JOB: {args.dataset} | Shots: {args.shots_list} | Seeds: {args.seeds}")
    
    # --------------------------------------------------------------------------
    # 1. 外层循环：遍历所有 Shot
    # --------------------------------------------------------------------------
    for shot in args.shots_list:
        args.shots = shot  # 更新当前 shot
        print(f"\n{'#'*80}")
        print(f"⏩ Processing {args.shots}-Shots")
        print(f"{'#'*80}")

        # ----------------------------------------------------------------------
        # 2. 内层循环：遍历所有 Seed
        # ----------------------------------------------------------------------
        for seed in args.seeds:
            print(f"\n{'='*60}")
            print(f"🔄 Processing Seed {seed} (Shot {shot})")
            print(f"{'='*60}")
            
            args.seed = seed
            set_random_seed(seed)

            # ------------------------------------------------------------------
            # 3. 准备数据 (每次循环都需要重新构建，因为 shot 和 seed 变了)
            # ------------------------------------------------------------------
            print(">> Preparing Dataset...")
            _, preprocess = clip.load(args.backbone)
            # 注意：build_dataset 内部通常会根据 args.shots 和随机种子进行采样
            dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
            
            if args.dataset == 'imagenet':
                test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=4, shuffle=False, pin_memory=True)
            else:
                test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False, num_workers=4)

            # ------------------------------------------------------------------
            # 4. 加载模型
            # ------------------------------------------------------------------
            print("   -> Loading clean CLIP model...")
            clip_model, _ = clip.load(args.backbone) 
            
            vbll_clip_model = VBLL_CLIP(clip_model, regularization_weight=1e-4, num_classes=dataset.num_classes)
            vbll_clip_model = vbll_clip_model.cuda()
            
            # 应用 LoRA
            list_lora_layers = apply_lora(args, vbll_clip_model.clip_model)
            vbll_clip_model = vbll_clip_model.cuda()

            # 加载权重
            # 注意：load_lora 通常需要根据 args (dataset/shot/seed) 找到对应的路径
            # 确保 args.shots 和 args.seed 已经更新
            loaded_temp = 1.0 
            checkpoint_found = False
            try:
                # 假设 load_lora 内部使用 args 来构建路径寻找权重
                temp = load_lora(args, list_lora_layers, vbll_layer=vbll_clip_model.vbll_layer)
                if temp is not None and not isinstance(temp, tuple):
                    loaded_temp = float(temp)
                    print(f"   -> Checkpoint Loaded. Temp: {loaded_temp:.4f}")
                    checkpoint_found = True
                elif temp is not None: # 如果是 tuple 或其他
                     print(f"   -> Checkpoint Loaded (structure type).")
                     checkpoint_found = True
                else:
                    # 如果返回 None 但没报错，可能需要检查逻辑
                    # 这里假设 load_lora 会抛出错误或返回 None
                    if temp is None:
                        print("⚠️ Warning: load_lora returned None. Using random init/default.")

            except FileNotFoundError:
                print(f"❌ Error: Checkpoint not found for Shot {shot} Seed {seed}!")
                # 如果没有权重，跳过此循环，避免生成错误的 CSV
                del vbll_clip_model, list_lora_layers, clip_model
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"❌ Error loading lora: {e}")
                continue

            # ------------------------------------------------------------------
            # 5. 推理 (Inference)
            # ------------------------------------------------------------------
            all_msp_scores = []
            all_predictions = []
            all_targets = []
            
            logit_scale = vbll_clip_model.clip_model.logit_scale.exp().item()

            with torch.no_grad():
                for i, (images, target) in enumerate(tqdm(test_loader, desc=f"   -> Inference", leave=False)):
                    images = images.cuda()
                    target = target.cuda()
                    
                    with torch.cuda.amp.autocast():
                        image_features = vbll_clip_model.encode_image(images)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    
                    raw_logits = (logit_scale * image_features).float()
                    outs = vbll_clip_model.vbll_inference(raw_logits, temperature=loaded_temp)
                    
                    if hasattr(outs, 'predictive'): probs = outs.predictive
                    else: probs = outs
                    
                    vals, idxs = probs.max(dim=-1)
                    
                    all_msp_scores.append(vals.cpu())
                    all_predictions.append(idxs.cpu())
                    all_targets.append(target.cpu())

            # ------------------------------------------------------------------
            # 6. 处理结果并保存 CSV
            # ------------------------------------------------------------------
            all_msp_scores = torch.cat(all_msp_scores).numpy()
            all_predictions = torch.cat(all_predictions).numpy()
            all_targets = torch.cat(all_targets).numpy()
            
            # 构建文件名: dataset_16shots_1seed.csv
            csv_filename = f"{args.dataset}_{shot}shots_{seed}seed.csv"
            csv_path = os.path.join(output_dir, csv_filename)

            # 调用 CSV 保存函数
            save_reliability_to_csv(all_msp_scores, all_predictions, all_targets, csv_path, n_bins=10)

            # 清理显存
            del vbll_clip_model
            del list_lora_layers
            del clip_model
            torch.cuda.empty_cache()

    print("\n✅ All jobs completed.")

if __name__ == '__main__':
    main()