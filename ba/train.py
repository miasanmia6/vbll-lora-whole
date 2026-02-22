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

# 1. 导入训练函数
from lora import run_lora, run_vbll_lora
from clip.model import VBLL_CLIP

# 尝试导入 BayesAdapter 模块
try:
    from ba_model import BayesAdapter_CLIP
    from lora import run_ba 
except ImportError:
    print("Warning: BA_model or run_ba not found. 'ba' mode will fail.")

# 2. Logger (带过滤功能)
class ResultLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")
        
    def write(self, message):
        self.terminal.write(message)
        keywords_to_keep = [
            "Running Experiment", "FINAL RESULTS", "Accuracy:", "ECE:", "AECE:", 
            "========================", "Zero-shot", "Best Test Acc"
        ]
        keywords_to_exclude = ["[Debug]", "Inspect", "****", "Seed ", "Iter"]
        if any(k in message for k in keywords_to_keep) and not any(e in message for e in keywords_to_exclude):
            self.log.write(message)
            self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# 3. Main 函数
def main(dataset_name, shots=16, temperature=0.27, seed=1, model_type='vbll'):

    args = get_arguments()
    args.seed = seed
    set_random_seed(args.seed)
    args.dataset = dataset_name
    args.shots = shots
    num_workers = 4
    
    # 1. 加载 CLIP
    print(f"Loading CLIP: {args.backbone}")
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()
    logit_scale = 100

    # 2. 构建数据集
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
    
    # 3. 构建 Loader
    test_loader = build_data_loader(
        data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers
    )
    val_loader_full = build_data_loader(
        data_source=dataset.val, batch_size=256, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers
    )
    # Small Val Set (用于 VBLL 验证)
    val_small_data = dataset.generate_fewshot_dataset(dataset.val, num_shots=4, repeat=False)
    val_loader_small = build_data_loader(
        data_source=val_small_data, batch_size=256, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers
    )

    train_loader = None
    if not args.eval_only:
        # 训练增强 (用于 VBLL 的在线训练，BA 在 run_ba 内部自己定义增强)
        train_tranform = transforms.Compose([
            transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])
        train_loader = build_data_loader(
            data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=num_workers
        )

    # =========================================================
    # 🔥 Zero-shot 基准测试 (验证模板是否正确)
    # =========================================================
    print("\n-------------------------------------------------------")
    print(f"[Baseline] Running Zero-shot Evaluation on {dataset_name}...")
    from utils import clip_classifier
    zeroshot_weights = clip_classifier(dataset.classnames, dataset.template, clip_model)
    zeroshot_weights = zeroshot_weights.cuda()
    
    zs_logits_list = []
    zs_labels_list = []
    with torch.no_grad():
        for images, target in test_loader:
            images = images.cuda()
            target = target.cuda()
            image_features = clip_model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = 100. * image_features @ zeroshot_weights
            zs_logits_list.append(logits)
            zs_labels_list.append(target)
            
    zs_logits = torch.cat(zs_logits_list, dim=0)
    zs_labels = torch.cat(zs_labels_list, dim=0)
    zs_acc = cls_acc(zs_logits, zs_labels)
    print(f"**** Zero-shot Test Acc: {zs_acc:.2f}% ****")
    print("-------------------------------------------------------\n")

    # =========================================================
    # 4. 执行微调
    # =========================================================
    if model_type == 'vbll':
        print("\n[Method] Initializing VBLL + LoRA...")
        vbll_clip_model = VBLL_CLIP(clip_model, regularization_weight=1./dataset.train_x.__len__(), num_classes=dataset.num_classes)
        acc, ece, aece = run_vbll_lora(args, vbll_clip_model, logit_scale, dataset, train_loader, val_loader_small, test_loader, temperature=temperature, calibration_loader=val_loader_full)
        
    elif model_type == 'ba':
        print("\n[Method] Initializing BayesAdapter (Fixed Backbone)...")
        # 这里的 ba_clip_model 会在 run_ba 内部被 initialize_adapter 填充
        ba_clip_model = BayesAdapter_CLIP(clip_model, num_classes=dataset.num_classes)
        
        acc, ece, aece = run_ba(
            args, ba_clip_model, logit_scale, dataset, train_loader, val_loader_small, test_loader
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    return acc, ece, aece

# ==============================================================================
# 5. 入口
# ==============================================================================
if __name__ == '__main__':
    # >>>>> 配置区域 <<<<<
    CURRENT_MODEL_TYPE = 'ba'  # 'ba' 或 'vbll'
    # >>>>> 配置区域 <<<<<

    log_file_name = f"{CURRENT_MODEL_TYPE}_test_results_summary.txt"
    sys.stdout = ResultLogger(log_file_name)
    
    shots_list = [1] 
    datasets = ['oxford_flowers']
    temperatures = [0.27]
    seeds = [1,2,3] 
    
    for dataset_name, temperature in zip(datasets, temperatures):
        for shots in shots_list:
            acc_list, ece_list, aece_list = [], [], []
            print(f"\n>>>>>>>> Running {CURRENT_MODEL_TYPE.upper()}: {dataset_name} | {shots} Shots | Seeds: {seeds} <<<<<<<<")
            
            for seed in seeds:
                try:
                    acc, ece, aece = main(dataset_name, shots, temperature=temperature, seed=seed, model_type=CURRENT_MODEL_TYPE)
                    acc_list.append(acc)
                    ece_list.append(ece)
                    aece_list.append(aece)
                except Exception as e:
                    print(f"Error executing seed {seed}: {e}")
                    import traceback
                    traceback.print_exc()
            
            if len(acc_list) > 0:
                acc_mean, acc_std = np.mean(acc_list), np.std(acc_list, ddof=1)
                ece_mean, ece_std = np.mean(ece_list), np.std(ece_list, ddof=1)
                aece_mean, aece_std = np.mean(aece_list), np.std(aece_list, ddof=1)
                
                print(f"\n=======================================================")
                print(f" FINAL RESULTS for {dataset_name} ({shots}-shot) [{CURRENT_MODEL_TYPE}]")
                print(f" -------------------------------------------------------")
                print(f" Accuracy: {acc_mean:.2f} ± {acc_std:.2f}")
                print(f" ECE:      {ece_mean:.2f} ± {ece_std:.2f}")
                print(f" AECE:     {aece_mean:.2f} ± {aece_std:.2f}")
                print(f"=======================================================\n")
