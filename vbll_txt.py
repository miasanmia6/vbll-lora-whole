import torch
import torch.nn.functional as F
import os
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# 引入 Dassl 与项目组件
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from dassl.data import DataManager

import clip as clip_lib
from clip.model import VBLL_CLIP
from loralib.utils import apply_lora, load_lora
from run_utils import set_random_seed

# 必须导入数据集和训练器注册项
import datasets.cifar10
import datasets.oxford_flowers
import trainers.Bayesadapters 

# =========================================================
# 1. 配置区域
# =========================================================
class Config:
    def __init__(self):
        # --- 路径设置 ---
        self.root = "/root/autodl-tmp/CLIP-LoRA-VBLL/data"
        self.save_path = "/root/autodl-tmp/CLIP-LoRA-VBLL/output_checkpoints" # 只写根目录
        self.output_dir = "output/ood_analysis"
        self.dataset_config = None

        # --- 实验设置 ---
        # 🛑 注意：backbone 初始值设为标准名，以满足 CLIP 加载需求
        self.backbone = "ViT-B/16"     
        self.dataset = 'cifar10'       
        self.shots = 16
        self.seed = 1
        self.filename = 'lora_weights' 

        # --- LoRA 参数 ---
        self.r = 2
        self.alpha = 1
        self.params = ['q', 'k', 'v']
        self.dropout_rate = 0.25
        self.encoder = 'both'
        self.position = 'all'
        
        # --- 其他参数 ---
        self.dataset_name = "CIFAR10"
        self.ood_dataset = "OxfordFlowers"
        self.trainer = "BayesADAPTER" 
        self.n_samples = 20

# =========================================================
# 2. 环境构建函数
# =========================================================

def setup_cfg(args):
    cfg = get_cfg_default()
    
    # ✅ 1. 设置 trainer 名称（Dassl 框架必需）
    cfg.TRAINER.NAME = args.trainer  # "BayesADAPTER"
    
    # ✅ 2. 为 BayesADAPTER 注入必需的运行时参数（配置检查用）
    if args.trainer == "BayesADAPTER":
        from yacs.config import CfgNode as CN
        cfg.TRAINER.BayesADAPTER = CN()
        cfg.TRAINER.BayesADAPTER.INIT = "GAUSSIAN_PER_CLASS"
        cfg.TRAINER.BayesADAPTER.CONSTRAINT = "kl"
        cfg.TRAINER.BayesADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.BayesADAPTER.PREC = "fp32"
    
    # ✅ 3. 设置数据集参数（确保与第二段代码一致）
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.ROOT = args.root
    cfg.DATASET.NUM_SHOTS = args.shots
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # ✨ 加载全部类别
    
    # ✅ 4. 设置模型骨干网络（CLIP 加载必需）
    cfg.MODEL.BACKBONE.NAME = "ViT-B/16"  # ❗ 关键：防止 KeyError: ''
    
    # ✅ 5. CLIP 标准归一化等设置
    cfg.INPUT.PIXEL_MEAN = [0.48145466, 0.4578275, 0.40821073]
    cfg.INPUT.PIXEL_STD  = [0.26862954, 0.26130258, 0.27577711]
    cfg.INPUT.INTERPOLATION = "bicubic"
    
    # ✅ 6. 确保 normalize transform 存在
    trans_list = list(cfg.INPUT.TRANSFORMS)
    if "normalize" not in trans_list:
        trans_list.append("normalize")
    cfg.INPUT.TRANSFORMS = trans_list
    
    cfg.TEST.BATCH_SIZE = 100
    
    cfg.freeze()
    return cfg

# =========================================================
# 3. 采样推理逻辑
# =========================================================

def get_msp_scores_vbll(model, data_loader, device, n_samples=20, temp=1.0):
    model.eval()
    scores = []
    
    # 1. 动态获取模型精度
    try:
        model_dtype = next(model.parameters()).dtype
    except:
        model_dtype = torch.float32

    # 🛑 2. 核心修复：获取 CLIP 的 Logit Scale
    # VBLL 替换了最后一层，但特征缩放依然依赖 CLIP 的参数
    try:
        # 尝试从 clip_model 获取
        logit_scale = model.clip_model.logit_scale.exp().item()
    except:
        # 兜底：如果结构不同，尝试直接从 model 获取
        logit_scale = model.logit_scale.exp().item() if hasattr(model, 'logit_scale') else 100.0
    
    print(f">> [Scale Fix] Applied Logit Scale: {logit_scale:.2f}")

    def enable_vbll_stochastic(m):
        if 'VBLL' in m.__class__.__name__:
            m.train()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="VBLL Inference"):
            img = batch['img'].to(device)
            feat = model.encode_image(img.type(model_dtype))
            feat = feat / feat.norm(dim=-1, keepdim=True)
            
            # 🛑 3. 核心修复：放大特征数值
            # 必须在送入 VBLL 层之前乘上 scale，否则 logits 都在 -1~1 之间
            feat_scaled = feat * logit_scale
            
            prob_sum = None
            model.apply(enable_vbll_stochastic) 
            
            for _ in range(n_samples):
                # 使用放大后的特征
                out = model.vbll_layer(feat_scaled) 
                
                # --- 提取 Logits 逻辑 (保持之前的修复) ---
                if hasattr(out, 'predictive'):
                    val = out.predictive
                elif hasattr(out, 'logits'):
                    val = out.logits
                elif isinstance(out, (tuple, list)):
                    val = out[0]
                else:
                    val = out
                
                if hasattr(val, 'logits'):
                    raw_logits = val.logits
                elif isinstance(val, torch.Tensor):
                    raw_logits = val
                elif hasattr(val, 'probs'):
                    raw_logits = val.probs.log()
                else:
                    continue
                # -------------------------------------

                # 计算概率
                probs = F.softmax(raw_logits / temp, dim=-1)
                prob_sum = probs if prob_sum is None else prob_sum + probs
            
            if prob_sum is not None:
                avg_probs = prob_sum / n_samples
                max_p, _ = avg_probs.max(dim=-1)
                scores.extend(max_p.cpu().numpy())
            
    return scores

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
    args = Config()
    set_random_seed(args.seed)
    device = "cuda"

    # 1. 初始化环境
    cfg = setup_cfg(args)
    trainer = build_trainer(cfg) 
    id_loader = trainer.test_loader
    tfm = id_loader.dataset.transform

    # 2. 构建模型
    print("\n>> Initializing VBLL + LoRA Model...")
    base_clip, _ = clip_lib.load("ViT-B/16", device=device)
    model = VBLL_CLIP(base_clip, num_classes=10).cuda()
    
    # 🛑 关键修复 step 1: 确保 apply_lora 看到的是标准名 "ViT-B/16"
    args.backbone = "ViT-B/16" 
    print(f"   (Applying LoRA for backbone: {args.backbone})")
    lora_layers = apply_lora(args, model.clip_model)
    
    # 🛑 关键修复 step 2: 确保 load_lora 看到的是文件夹名 "vitb16"
    args.backbone = "vitb16" 
    print(f"   (Loading weights from folder: {args.backbone})")
    
    model.float() 
    
    # 加载权重
    print(f">> Loading weights based on root: {args.save_path}")
    try:
        temp = load_lora(args, lora_layers, vbll_layer=model.vbll_layer)
        if isinstance(temp, tuple): temp = temp[0]
        temp = float(temp)
        print(f"   -> Calibrated Temp: {temp:.4f}")
    except Exception as e:
        print(f"❌ Load Failed: {e}")
        # 打印完整尝试路径以便调试
        print(f"   (Attempted path structure: {args.save_path}/{args.backbone}/{args.dataset}/...)")
        return

    model.cuda()
    model.float()
    print(">> [Device Fix] Model moved to CUDA and cast to float32.")

    # 3. ID 评估
    print(f"\n>> [ID Task] Running {args.dataset_name}")
    id_scores = get_msp_scores_vbll(model, id_loader, device, n_samples=args.n_samples, temp=temp)
    
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "confidence_Our_In.txt"), 'w') as f:
        for s in id_scores: f.write(f"0, 0, {s:.8f}\n")

    # 4. OOD 评估
    print(f"\n>> [OOD Task] Preparing Full {args.ood_dataset}...")
    cfg.defrost()
    cfg.DATASET.NAME = args.ood_dataset
    cfg.DATASET.NUM_SHOTS = -1 
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # ✨ 新增：强制加载 OxfordFlowers 全部 102 类
    cfg.freeze()
    
    dm = DataManager(cfg)
    full_ood_list = dm.dataset.train_x + dm.dataset.val + dm.dataset.test
    print(f"✅ OOD Total Images: {len(full_ood_list)} (Expected: 8189)")  # 显式验证
    
    ood_loader = DataLoader(ListDataset(full_ood_list, transform=tfm), 
                            batch_size=100, shuffle=False, num_workers=4)
    
    print(f">> Running Inference on {len(full_ood_list)} OOD samples...")
    ood_scores = get_msp_scores_vbll(model, ood_loader, device, n_samples=args.n_samples, temp=temp)
    
    with open(os.path.join(args.output_dir, "confidence_Our_Out.txt"), 'w') as f:
        for s in ood_scores: f.write(f"0, 0, {s:.8f}\n")

    print(f"\n✅ All Done! Files saved in {args.output_dir}")

if __name__ == "__main__":
    main()