import argparse
import torch
import clip
import numpy as np
import random
import os
from torch.utils.data import DataLoader
from datasets import build_dataset
from datasets.utils import build_data_loader

# 引入我们在 ba_model.py 和 lora.py 定义的类和函数
# 确保这两文件在同一目录下
from ba_model import BayesAdapter_CLIP
from lora import test_ba  

# =========================================================
# 1. 随机种子设置函数 (直接内嵌)
# =========================================================
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =========================================================
# 2. 主测试流程
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default="data", help="数据集根目录")
    # 支持: oxford_flowers, oxford_pets, fgvc_aircraft, stanford_cars, caltech101, food101, sun397, dtd, eurosat, ucf101
    parser.add_argument("--dataset", type=str, default="oxford_flowers")
    parser.add_argument("--backbone", type=str, default="ViT-B/16")
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    print(f"\n>>>>>>>> Testing BA: {args.dataset} | {args.shots} Shots | Seed: {args.seed} <<<<<<<<")

    # 1. 设置随机种子
    set_random_seed(args.seed)
    
    # 2. 加载 CLIP
    print(f"Loading CLIP: {args.backbone}")
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()

    # 3. 构建数据集
    print(f"Building Dataset: {args.dataset}")
    # 注意：build_dataset 需要你的环境里 datasets/ 文件夹结构正确
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
    
    # 🛑 强制对齐 Prompt 模板 (必须与训练时完全一致，否则权重不匹配)
    if 'flowers' in args.dataset.lower():
        dataset.template = ["a photo of a {}, a type of flower."]
    elif 'pets' in args.dataset.lower():
        dataset.template = ["a photo of a {}, a type of pet."]
    elif 'aircraft' in args.dataset.lower():
        dataset.template = ["a photo of a {}, a type of aircraft."]
    elif 'food' in args.dataset.lower():
        dataset.template = ["a photo of a {}, a type of food."]

    # 4. 构建测试 Loader
    test_loader = build_data_loader(
        data_source=dataset.test, 
        batch_size=256, 
        is_train=False, 
        tfm=preprocess, 
        shuffle=False, 
        num_workers=4
    )

    # 5. 初始化 BayesAdapter 模型壳子
    print("Initializing Model Structure...")
    # 这里只是初始化一个空的壳子，权重会在 test_ba 里加载
    ba_clip_model = BayesAdapter_CLIP(clip_model, num_classes=dataset.num_classes)

    # 6. 调用 lora.py 中的测试函数
    # 只要 output/ 目录下有对应的 best_ba_model.pth，就能跑通
    try:
        acc, ece, aece = test_ba(args, ba_clip_model, dataset, test_loader)
        print(f"\n✅ Final Result: Acc={acc:.2f}%, ECE={ece:.4f}")
    except Exception as e:
        print(f"\n❌ Testing Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()