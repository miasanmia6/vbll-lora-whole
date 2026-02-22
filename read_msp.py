import torch
import os

# 配置
dataset = 'eurosat'
shots = 16
seeds = [1, 2, 3]

print(f"{'Seed':<5} | {'Mean MSP':<10} | {'Std Dev':<10} | {'Temperature':<10}")
print("-" * 50)

avg_msp_list = []

for seed in seeds:
    filename = f"msp_{dataset}_{shots}shot_seed{seed}.pt"
    
    if os.path.exists(filename):
        # 1. 加载文件
        data = torch.load(filename)
        
        # 2. 提取保存的数据
        msp_scores = data['msp_scores']  # 这是包含所有样本分数的 Tensor
        temp = data['temperature']
        
        # 3. 计算平均值
        mean_val = msp_scores.mean().item()
        std_val = msp_scores.std().item()
        
        avg_msp_list.append(mean_val)
        
        print(f"{seed:<5} | {mean_val:.4f}     | {std_val:.4f}     | {temp:.4f}")
    else:
        print(f"{seed:<5} | File not found")

print("-" * 50)
if len(avg_msp_list) > 0:
    final_avg = sum(avg_msp_list) / len(avg_msp_list)
    print(f"Final Average MSP across {len(avg_msp_list)} seeds: {final_avg:.4f}")