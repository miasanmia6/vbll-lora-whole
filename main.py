import sys
import torch
import numpy as np
import torchvision.transforms as transforms
import clip
from tqdm import tqdm
from datasets import build_dataset
from datasets.utils import build_data_loader

from utils import *
import utils 
from run_utils import *
from lora import run_lora, run_vbll_lora
from clip.model import VBLL_CLIP

# ==============================================================================
# 1. 严格过滤的 Logger：只保存最终结论和温度信息
# ==============================================================================
class ResultLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")
        
    def write(self, message):
        # 1. 屏幕上依然显示所有信息
        self.terminal.write(message)
        
        # 2. 文件中只写入您关心的“干净”结果
        # 定义保留规则：只有包含以下关键词的行才写入文件
        keywords_to_keep = [
            "Running Experiment",                # 实验标题
            "[Auto-Calibration] Found Best T",   # 温度校准结果
            "FINAL RESULTS",                     # 最终汇总标题
            "Accuracy:",                         # 汇总准确率 (配合 ± 使用)
            "ECE:",                              # 汇总 ECE
            "AECE:",                             # 汇总 AECE
            "========================"           # 分割线
        ]
        
        # 定义排除规则：如果包含以下内容，即使匹配了保留规则也不写入（双重保险）
        # 注意：中间结果通常包含 "****"，Debug 信息包含 "[Debug]"
        keywords_to_exclude = [
            "[Debug]", "Inspect", "noise_logdiag", "W_mean", "W_logdiag", # 参数打印
            "[UPDATED]",                                                  # 参数更新
            "****",                                                       # 单次运行结果 (如 **** ECE: ...)
            "Seed "                                                       # 排除 "Running Seed X" 这种过程提示
        ]

        # 逻辑：必须包含 Keep 中的任意一个，且不能包含 Exclude 中的任意一个
        if any(k in message for k in keywords_to_keep) and not any(e in message for e in keywords_to_exclude):
            self.log.write(message)
            self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# ==============================================================================
# 2. Grid Search 温度优化函数
# ==============================================================================
def optimize_temperature_grid_search(model, val_loader, device="cuda"):
    # 为了保持日志干净，这里不再打印 "Grid searching..." 等过程信息
    # print("\n[Auto-Calibration] Grid searching best T for lowest ECE on Validation Set...")
    model.eval()
    
    logits_samples_list = []
    labels_list = []
    logit_scale = model.clip_model.logit_scale.exp().item()
    N_SAMPLES = 10 
    
    with torch.no_grad():
        for images, target in val_loader:
            images = images.to(device)
            target = target.to(device)
            with torch.cuda.amp.autocast():
                image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            feat = (logit_scale * image_features).float()
            
            dist = model.vbll_layer.logit_predictive(feat)
            samples = dist.rsample(sample_shape=torch.Size([N_SAMPLES]))
            logits_samples_list.append(samples)
            labels_list.append(target)
            
    all_logits_samples = torch.cat(logits_samples_list, dim=1).cpu() 
    all_labels = torch.cat(labels_list).cpu().numpy()

    def calc_ece(probs_np, labels_np, n_bins=15):
        confidences = np.max(probs_np, axis=1)
        predictions = np.argmax(probs_np, axis=1)
        accuracies = (predictions == labels_np)
        ece = 0.0
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = np.mean(in_bin)
            if prop_in_bin > 0:
                acc_in_bin = np.mean(accuracies[in_bin])
                avg_conf_in_bin = np.mean(confidences[in_bin])
                ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
        return ece

    T_list = np.arange(0.1, 2.05, 0.05) 
    best_ece = float('inf')
    best_T = 1.0
    
    for T in T_list:
        scaled_logits = all_logits_samples / T
        probs = torch.softmax(scaled_logits, dim=-1).mean(dim=0).numpy()
        current_ece = calc_ece(probs, all_labels)
        if current_ece < best_ece:
            best_ece = current_ece
            best_T = T
            
    # 只输出这一行关键信息
    print(f"[Auto-Calibration] Found Best T: {best_T:.3f} with Val ECE: {best_ece:.4f}")
    return best_T

utils.optimize_temperature = optimize_temperature_grid_search

# ==============================================================================
# 3. Main 函数
# ==============================================================================
def main(dataset, shots=16, temperature=0.27, seed=1):

    args = get_arguments()
    args.seed = seed
    set_random_seed(args.seed)
    args.dataset = dataset
    args.shots = shots
    num_workers = 0
    
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()
    logit_scale = 100

    # print(f"Preparing dataset (Seed: {seed}).") # 注释掉，减少杂音
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
    
    if args.dataset == 'imagenet':
        val_loader_full = torch.utils.data.DataLoader(dataset.val, batch_size=256, num_workers=num_workers, shuffle=False, pin_memory=True)
    else:
        val_loader_full = build_data_loader(data_source=dataset.val, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=num_workers)

    val_shots_for_monitoring = min(4, shots)
    
    # 从 50-shot 的大池子 (dataset.val) 中，随机采样出 val_shots_for_monitoring 个样本
    val_small_data = dataset.generate_fewshot_dataset(dataset.val, num_shots=val_shots_for_monitoring, repeat=False)

    if args.dataset == 'imagenet':
        val_loader_small = torch.utils.data.DataLoader(val_small_data, batch_size=256, num_workers=num_workers, shuffle=False, pin_memory=True)
    else:
        val_loader_small = build_data_loader(data_source=val_small_data, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=num_workers)

    if args.dataset == 'imagenet':
        test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=num_workers, shuffle=False, pin_memory=True)
    else:
        test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=num_workers)
        
    train_loader = None
    if not args.eval_only:
        train_tranform = transforms.Compose([
            transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
        
        if args.dataset == 'imagenet':
            train_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=num_workers, shuffle=True, pin_memory=True)
        else:
            train_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=num_workers)

    vbll_clip_model = VBLL_CLIP(clip_model, regularization_weight=1./dataset.train_x.__len__(), num_classes=dataset.num_classes)
    
    acc, ece, aece = run_vbll_lora(
        args, 
        vbll_clip_model, 
        logit_scale, 
        dataset, 
        train_loader, 
        val_loader_small, 
        test_loader, 
        temperature=temperature,
        calibration_loader=val_loader_full
    )
    
    return acc, ece, aece

# ==============================================================================
# 4. 执行入口 (批量 Shot 遍历)
# ==============================================================================
if __name__ == '__main__':
    # 将输出重定向到自定义 Logger
    sys.stdout = ResultLogger("test_results_summary.txt")
    
    # 按照您的要求，遍历 1 到 32 shot
    shots_list = [1] # 请确认这是您要跑的 shot 数列表
    datasets = ['eurosat'] # 请确认这是您要跑的数据集
    temperatures = [0.27]
    seeds = [1, 2, 3] 
    
    for dataset, temperature in zip(datasets, temperatures):
        for shots in shots_list:
            
            acc_list = []
            ece_list = []
            aece_list = []
            
            print(f"\n>>>>>>>> Running Experiment: {dataset} | {shots} Shots | Seeds: {seeds} <<<<<<<<")
            
            for seed in seeds:
                try:
                    # 单次运行
                    acc, ece, aece = main(dataset, shots, temperature=temperature, seed=seed)
                    acc_list.append(acc)
                    ece_list.append(ece)
                    aece_list.append(aece)
                except Exception as e:
                    print(f"Error executing seed {seed}: {e}")
                    import traceback
                    traceback.print_exc()
            
            # 统计汇总
            if len(acc_list) > 0:
                acc_mean, acc_std = np.mean(acc_list), np.std(acc_list, ddof=1)
                ece_mean, ece_std = np.mean(ece_list), np.std(ece_list, ddof=1)
                aece_mean, aece_std = np.mean(aece_list), np.std(aece_list, ddof=1)
                
                # 输出整洁的最终块
                print(f"\n=======================================================")
                print(f" FINAL RESULTS for {dataset} ({shots}-shot) over {len(seeds)} seeds:")
                print(f" -------------------------------------------------------")
                print(f" Accuracy: {acc_mean:.2f} ± {acc_std:.2f}")
                print(f" ECE:      {ece_mean:.2f} ± {ece_std:.2f}")
                print(f" AECE:     {aece_mean:.2f} ± {aece_std:.2f}")
                print(f"=======================================================\n")