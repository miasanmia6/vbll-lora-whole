import torch
import torch.nn.functional as F
import os
import argparse
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# 引入 Dassl
from dassl.utils import setup_logger, set_random_seed
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from dassl.data import DataManager

# 引入数据集和 Trainer
import datasets.cifar10
import datasets.oxford_flowers
import trainers.Bayesadapters

# =========================================================
# 1. 强制配置函数 (注入 CLIP 标准参数)
# =========================================================

def reset_cfg(cfg, args):
    if args.root: cfg.DATASET.ROOT = args.root
    if args.output_dir: cfg.OUTPUT_DIR = args.output_dir
    if args.seed: cfg.SEED = args.seed
    if args.trainer: cfg.TRAINER.NAME = args.trainer
    if args.backbone: cfg.MODEL.BACKBONE.NAME = args.backbone
    if args.shots: cfg.SHOT = args.shots
    if args.dataset_name: cfg.DATASET.NAME = args.dataset_name

def extend_cfg(cfg, flag, num_shots=1):
    from yacs.config import CfgNode as CN
    if flag == 'BayesADAPTER':
        cfg.TRAINER.BayesADAPTER = CN()
        cfg.TRAINER.BayesADAPTER.INIT = "GAUSSIAN_PER_CLASS"
        cfg.TRAINER.BayesADAPTER.CONSTRAINT = "kl"
        cfg.TRAINER.BayesADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.BayesADAPTER.PREC = "fp32" 
        cfg.DATASET.SUBSAMPLE_CLASSES = "all"
        cfg.DATASET.NUM_SHOTS = num_shots

def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg, flag=args.trainer, num_shots=args.shots)

    if args.dataset_config and os.path.exists(args.dataset_config):
        cfg.merge_from_file(args.dataset_config)

    reset_cfg(cfg, args)

    # 🛑 核心修复：强制注入 CLIP 标准归一化参数 🛑
    print(">> [Force Fix] Applying CLIP Standard Normalization...")
    cfg.INPUT.PIXEL_MEAN = [0.48145466, 0.4578275, 0.40821073]
    cfg.INPUT.PIXEL_STD  = [0.26862954, 0.26130258, 0.27577711]
    cfg.INPUT.INTERPOLATION = "bicubic"
    
    # 修复元组不可变导致的 append 错误
    trans_list = list(cfg.INPUT.TRANSFORMS)
    if "normalize" not in trans_list:
        trans_list.append("normalize")
    cfg.INPUT.TRANSFORMS = trans_list

    cfg.TEST.BATCH_SIZE = 100
    cfg.freeze()
    return cfg

# =========================================================
# 2. 采样与加载逻辑
# =========================================================

def smart_load_model(model, checkpoint_path):
    print(f">> Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    sd = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    
    model_state = model.state_dict()
    new_state_dict = {}
    for mk in model_state.keys():
        for ck in sd.keys():
            if mk.endswith(ck): # 模糊匹配处理前缀
                new_state_dict[mk] = sd[ck]
                break
    model.load_state_dict(new_state_dict, strict=False)
    return model

def get_msp_scores_bayesian(model, data_loader, device, n_samples=20):
    """贝叶斯采样推理 (BMA)"""
    model.eval()
    scores = []
    
    # 仅开启 Adapter 层的随机性 (Dropout/Noise)
    def enable_bayes_sampling(m):
        if 'Adapter' in m.__class__.__name__ or 'Bayes' in m.__class__.__name__:
            m.train()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inference"):
            img = batch['img'].to(device)
            # 1. 提取图像特征 (确保类型匹配)
            feat = model.image_encoder(img.type(model.dtype))
            feat = feat / feat.norm(dim=-1, keepdim=True)
            
            # 2. 蒙特卡洛采样循环
            prob_sum = None
            model.apply(enable_bayes_sampling)
            
            for _ in range(n_samples):
                logits = model.forward_features(feat)
                probs = F.softmax(logits, dim=-1)
                prob_sum = probs if prob_sum is None else prob_sum + probs
            
            # 3. 计算 MSP
            avg_probs = prob_sum / n_samples
            max_p, _ = avg_probs.max(dim=-1)
            scores.extend(max_p.cpu().numpy())
            
    return scores

# =========================================================
# 3. 数据集包装
# =========================================================

class ListDataset(Dataset):
    def __init__(self, data_source, transform=None):
        self.data_source = data_source
        self.transform = transform
    def __len__(self): return len(self.data_source)
    def __getitem__(self, idx):
        from PIL import Image
        item = self.data_source[idx]
        img = Image.open(item.impath).convert("RGB")
        if self.transform: img = self.transform(img)
        return {'img': img}

# =========================================================
# 4. 主程序
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/root/autodl-tmp/CLIP-LoRA-VBLL/data")
    parser.add_argument("--model-path", type=str, required=True, help="Full path to .pth.tar")
    parser.add_argument("--output-dir", type=str, default="output/ood_analysis")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dataset-name", type=str, default="CIFAR10_FewShot")
    parser.add_argument("--ood-dataset", type=str, default="OxfordFlowers")
    parser.add_argument("--trainer", type=str, default="BayesADAPTER")
    parser.add_argument("--dataset-config", type=str, default="configs/datasets/oxford_flowers.yaml")
    parser.add_argument("--backbone", type=str, default="ViT-B/16")
    args = parser.parse_args()

    # 1. 构建环境
    cfg = setup_cfg(args)
    trainer = build_trainer(cfg)
    model = trainer.model.float() # 强制全精度
    smart_load_model(model, args.model_path)
    model.cuda()

    # 2. ID 推理 (CIFAR10)
    print(f"\n>> [ID Task] Processing {args.dataset_name}")
    id_scores = get_msp_scores_bayesian(model, trainer.test_loader, trainer.device)
    
    # 保存 ID 结果
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "confidence_Base_In.txt"), 'w') as f:
        for s in id_scores: f.write(f"0, 0, {s:.8f}\n")

    # 3. OOD 推理 (OxfordFlowers)
    print(f">> Building Full OOD Dataset ({args.ood_dataset})...")
    
    cfg.defrost()
    cfg.DATASET.NAME = args.ood_dataset
    # 🛑 关键修正：强制设为 -1，禁止少样本采样
    cfg.DATASET.NUM_SHOTS = -1 
    # 确保加载所有类别
    cfg.DATASET.SUBSAMPLE_CLASSES = "all" 
    cfg.freeze()
    
    # 重新构建 DataManager，由于 SHOTS=-1，它会返回原始的 8189 张图
    dm = DataManager(cfg)
    
    # 现在的 dm.dataset.train_x, val, test 组合起来就是完整的 8189
    full_ood_list = dm.dataset.train_x + dm.dataset.val + dm.dataset.test
    
    print(f"   -> Successfully loaded ALL images.")
    print(f"   -> Total OOD Images: {len(full_ood_list)}") # 这里应该是 8189 了
    
    # 强制复用 ID 的 Transform 以确保归一化一致
    tfm = trainer.test_loader.dataset.transform
    ood_loader = DataLoader(ListDataset(full_ood_list, transform=tfm), 
                            batch_size=100, shuffle=False, num_workers=4)
    
    ood_scores = get_msp_scores_bayesian(model, ood_loader, trainer.device)

    # 保存 OOD 结果
    with open(os.path.join(args.output_dir, "confidence_Base_Out.txt"), 'w') as f:
        for s in ood_scores: f.write(f"0, 0, {s:.8f}\n")

    print(f"\n✅ 任务完成！结果已存入 {args.output_dir}")
    print(f"   ID MSP Mean:  {sum(id_scores)/len(id_scores):.4f}")
    print(f"   OOD MSP Mean: {sum(ood_scores)/len(ood_scores):.4f}")

if __name__ == "__main__":
    main()