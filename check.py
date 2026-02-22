import torch
import clip
import numpy as np
from datasets import build_dataset
from run_utils import set_random_seed
from clip.model import VBLL_CLIP
from loralib.utils import apply_lora, load_lora
import os

class Config:
    def __init__(self):
        self.dataset = 'eurosat'
        self.shots = 16
        self.seeds = [1] # 只测一个种子就够了
        self.save_path = './output_checkpoints'
        self.filename = 'lora_weights'    
        self.backbone = 'ViT-B/16'
        self.root_path = ''
        self.params = ['q', 'k', 'v']
        self.r = 2
        self.alpha = 1
        self.eval_only = True
        self.encoder = 'both'
        self.position = 'all'
        self.dropout_rate = 0.25

def print_w_mean_stats(tag, vbll_model):
    """辅助函数：打印 W_mean 的统计信息"""
    if hasattr(vbll_model.vbll_layer, 'W_mean'):
        w = vbll_model.vbll_layer.W_mean.data
        print(f"[{tag}] W_mean Stats:")
        print(f"   Shape: {w.shape}")
        print(f"   Sum:   {w.sum().item():.4f}")
        print(f"   Mean:  {w.mean().item():.6f}")
        print(f"   Std:   {w.std().item():.6f}")
        print(f"   First 3 values: {w.view(-1)[:3].tolist()}")
        print("-" * 40)
    else:
        print(f"[{tag}] ERROR: No W_mean found!")

def main():
    args = Config()
    print("🚀 INVESTIGATION START: Why did Code A fail?")
    print("--------------------------------------------------")

    # 1. 准备环境
    clip_model, preprocess = clip.load(args.backbone)
    args.seed = 1
    set_random_seed(1)
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)

    # =========================================================================
    # 场景 1: 模拟 Code A (失败版) - 不做文本初始化
    # =========================================================================
    print("\n🔍 SCENARIO 1: Simulating Code A (No Text Init)")
    
    # (A) 随机初始化
    vbll_model_A = VBLL_CLIP(clip_model, regularization_weight=1e-4, num_classes=dataset.num_classes).cuda()
    print_w_mean_stats("Code A - Init (Random)", vbll_model_A)
    val_random = vbll_model_A.vbll_layer.W_mean.data.sum().item()

    # (B) 尝试加载
    list_lora_layers = apply_lora(args, vbll_model_A.clip_model)
    vbll_model_A = vbll_model_A.cuda() # 修复设备问题以便运行
    
    try:
        load_lora(args, list_lora_layers, vbll_layer=vbll_model_A.vbll_layer)
        print(">> load_lora executed.")
    except:
        print(">> load_lora failed/skipped.")

    print_w_mean_stats("Code A - After Load", vbll_model_A)
    val_after_load_A = vbll_model_A.vbll_layer.W_mean.data.sum().item()

    # 判定
    if val_random == val_after_load_A:
        print("❌ VERDICT: W_mean DID NOT CHANGE! Model is still using random weights.")
        print("   -> This explains the 69% accuracy (Random Head + Good LoRA).")
    else:
        print("✅ VERDICT: W_mean changed. Code A actually worked? (Unexpected based on your report)")

    # =========================================================================
    # 场景 2: 模拟 Code B (成功版) - 有文本初始化
    # =========================================================================
    print("\n\n🔍 SCENARIO 2: Simulating Code B (With Text Init)")
    
    # 重新加载纯净 CLIP
    clip_model_clean, _ = clip.load(args.backbone)
    vbll_model_B = VBLL_CLIP(clip_model_clean, regularization_weight=1e-4, num_classes=dataset.num_classes).cuda()
    
    # (A) 文本初始化
    with torch.no_grad():
        template = dataset.template[0]
        prompts = [template.format(c.replace('_', ' ')) for c in dataset.classnames]
        text_tokens = clip.tokenize(prompts).cuda()
        class_embeddings = vbll_model_B.encode_text(text_tokens)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
        if vbll_model_B.vbll_layer.W_mean.shape == class_embeddings.shape:
            vbll_model_B.vbll_layer.W_mean.data.copy_(class_embeddings)
        else:
            vbll_model_B.vbll_layer.W_mean.data.copy_(class_embeddings.t())
            
    print_w_mean_stats("Code B - Text Init (Zero-Shot)", vbll_model_B)
    val_text_init = vbll_model_B.vbll_layer.W_mean.data.sum().item()

    # (B) 加载
    list_lora_layers_B = apply_lora(args, vbll_model_B.clip_model)
    vbll_model_B = vbll_model_B.cuda()
    
    load_lora(args, list_lora_layers_B, vbll_layer=vbll_model_B.vbll_layer)
    
    print_w_mean_stats("Code B - After Load (Trained)", vbll_model_B)
    val_after_load_B = vbll_model_B.vbll_layer.W_mean.data.sum().item()

    # 判定
    if val_text_init == val_after_load_B:
        print("⚠️ VERDICT: W_mean is same as Zero-Shot.")
        print("   -> This means load_lora failed to load trained weights, but Text Init saved you (Acc ~90%).")
    else:
        print("✅ VERDICT: W_mean changed from Zero-Shot to Trained.")
        print("   -> This is the perfect state (Acc 92%).")

if __name__ == '__main__':
    main()