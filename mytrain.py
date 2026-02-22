import torch
import trainers
import trainers.Bayesadapters
import multiprocessing
# 假设在这里引入了必要的模块
from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
import datasets.cifar10
import datasets.oxford_flowers



from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import sys
sys.path.insert(0, "/root/autodl-tmp/CLIP-LoRA-VBLL/Dassl.pytorch")

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
torch.backends.cuda.matmul.allow_tf32 = False  # 防止隐式图构建



def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    for key, value in args.items():
        print(f"{key}: {value}")
    print("************")
    print("** Config **")
    print("************")
    print(cfg)

def reset_cfg(cfg, args):
    if args['root']:
        cfg.DATASET.ROOT = args['root']

    if args['output_dir']:
        cfg.OUTPUT_DIR = args['output_dir']

    if args['resume']:
        cfg.RESUME = args['resume']

    if args['seed']:
        cfg.SEED = args['seed']

    if args['source_domains']:
        cfg.DATASET.SOURCE_DOMAINS = args['source_domains']

    if args['target_domains']:
        cfg.DATASET.TARGET_DOMAINS = args['target_domains']

    if args['transforms']:
        cfg.INPUT.TRANSFORMS = args['transforms']

    if args['trainer']:
        cfg.TRAINER.NAME = args['trainer']

    if args['backbone']:
        cfg.MODEL.BACKBONE.NAME = args['backbone']

    if args['head']:
        cfg.MODEL.HEAD.NAME = args['head']

    if args['num_shots']:
        cfg.SHOT = args['num_shots']
        
    if args['dataset']:
        cfg.DATASET.NAME = args['dataset']


def extend_cfg(cfg, flag, num_shots=1):
    from yacs.config import CfgNode as CN
    if flag == 'ADAPTER':
        cfg.TRAINER.ADAPTER = CN()
        cfg.TRAINER.ADAPTER.INIT = "ZS"
        cfg.TRAINER.ADAPTER.CONSTRAINT = "l2"
        cfg.TRAINER.ADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.ADAPTER.PREC = "fp16"

        cfg.DATASET.SUBSAMPLE_CLASSES = "all"
        cfg.DATASET.NUM_SHOTS = num_shots
    if flag == 'BayesADAPTER':
        cfg.TRAINER.BayesADAPTER = CN()
        cfg.TRAINER.BayesADAPTER.INIT = "GAUSSIAN_PER_CLASS"
        cfg.TRAINER.BayesADAPTER.CONSTRAINT = "kl"
        cfg.TRAINER.BayesADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.BayesADAPTER.PREC = "fp16"

        cfg.DATASET.SUBSAMPLE_CLASSES = "all"
        cfg.DATASET.NUM_SHOTS = num_shots

    if flag == 'LaplaceBayesADAPTER':
        cfg.TRAINER.LaplaceBayesADAPTER = CN()
        cfg.TRAINER.LaplaceBayesADAPTER.INIT = "ZS"
        cfg.TRAINER.LaplaceBayesADAPTER.CONSTRAINT = "l2"
        cfg.TRAINER.LaplaceBayesADAPTER.ENHANCED_BASE = "none"
        cfg.TRAINER.LaplaceBayesADAPTER.PREC = "fp16"

        cfg.DATASET.SUBSAMPLE_CLASSES = "all"
        cfg.DATASET.NUM_SHOTS = num_shots


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg, flag=args['trainer'], num_shots=args['num_shots'])  # 修改这里

    if args['dataset_config_file']:
        cfg.merge_from_file(args['dataset_config_file'])

    if args['config_file']:
        cfg.merge_from_file(args['config_file'])

    reset_cfg(cfg, args)

    cfg.merge_from_list(args['opts'])
    if cfg.TRAINER.NAME=='ADAPTER':
        if "TipA" in cfg.TRAINER.ADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"
    if cfg.TRAINER.NAME=='BayesADAPTER':
        if "TipA" in cfg.TRAINER.BayesADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"
    if cfg.TRAINER.NAME=='LaplaceBayesADAPTER':
        if "TipA" in cfg.TRAINER.LaplaceBayesADAPTER.INIT:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "SequentialSampler"
        else:
            cfg.DATALOADER.TRAIN_X.SAMPLER = "RandomSampler"

    cfg.freeze()

    return cfg


def main(args):
    cfg = setup_cfg(args)
    print("\n" + "="*30)
    print(f"DEBUG: cfg.DATASET.NAME = {cfg.DATASET.NAME}")
    print(f"DEBUG: args['dataset']  = {args.get('dataset')}")
    print("="*30 + "\n")
    if cfg.SEED >= 0:
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    trainer = build_trainer(cfg)

    if not args.get('no_train', False):
        trainer.train()

    # 执行测试
    results = trainer.test()
    
    # --- 核心修正：处理返回值类型 ---
    if isinstance(results, dict):
        acc = results.get('accuracy', 0)
    else:
        # 如果返回的是 float，直接赋值给 acc
        acc = float(results) 

    # 从生成的 CSV 文件中提取 ECE 和 AECE
    import pandas as pd
    import re
    import os
    
    csv_path = os.path.join(cfg.OUTPUT_DIR, "confidence_coverage_stats.csv")
    ece, aece = 0.0, 0.0
    
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            # 获取最后一行 Summary 数据
            summary_text = df.iloc[-1]['mean_confidence']
            # 使用正则匹配数值
            ece_match = re.search(r'ECE=([0-9.]+)', summary_text)
            aece_match = re.search(r'AECE=([0-9.]+)', summary_text)
            if ece_match: ece = float(ece_match.group(1)) * 100 # 转换为百分比制
            if aece_match: aece = float(aece_match.group(1)) * 100
        except Exception as e:
            print(f"Warning: 从 CSV 提取 ECE 失败: {e}")
    
    return acc, ece, aece

if __name__ == "__main__":
    import numpy as np
    import os

    shots_list = [1]
    seeds = [1, 2, 3]
    dataset = "OxfordFlowers"

    for shot in shots_list:
        acc_results, ece_results, aece_results = [], [], []

        print(f"\n>>> 开始实验: {dataset} | {shot} Shots | Seeds: {seeds} <<<")

        for seed in seeds:
            # 确保这里的 Key 与 reset_cfg 里的 args['key'] 完全一致
            args = {
                'dataset': dataset,
                'root': "/root/autodl-tmp/CLIP-LoRA-VBLL/data",
                'num_shots': shot,
                'output_dir': f"output/{dataset}/Bayes/{shot}shots/{seed}seed",
                'resume': "",             # 👈 确保这个 Key 存在
                'seed': seed,
                'source_domains': [],
                'target_domains': [],
                'transforms': ["random_resized_crop", "random_flip", "normalize"],
                'config_file': "configs/trainers/SGD_lr1e-1_B256_ep300.yaml",
                'dataset_config_file': f"configs/datasets/oxford_flowers.yaml",
                'trainer': "BayesADAPTER",
                'backbone': "ViT-B/16",
                'head': "",
                'eval_only': False,
                'no_train': False,
                'model_dir': "",
                'load_epoch': None,
                'opts': [
                    'OPTIM.LR', '0.1', 
                    'OPTIM.MAX_EPOCH', '300'
                ]
            }

            try:
                # 运行实验
                acc, ece, aece = main(args)
                acc_results.append(acc)
                ece_results.append(ece)
                aece_results.append(aece)
                print(f"Seed {seed} 成功: Acc {acc:.2f}, ECE {ece:.2f}")
            except Exception as e:
                print(f"Seed {seed} 运行失败: {str(e)}")
                import traceback
                traceback.print_exc() # 打印具体错误堆栈

        # 打印汇总
        if acc_results:
            print(f"\n" + "="*50)
            print(f" FINAL SUMMARY: {dataset} | {shot}-Shot")
            print(f" Accuracy: {np.mean(acc_results):.2f} ± {np.std(acc_results, ddof=1):.2f}")
            print(f" ECE:      {np.mean(ece_results):.2f} ± {np.std(ece_results, ddof=1):.2f}")
            print(f" AECE:     {np.mean(aece_results):.2f} ± {np.std(aece_results, ddof=1):.2f}")
            print(f"=======================================================\n")