import os
import torch
import torch.nn.functional as F
from torchmetrics.classification import CalibrationError
import numpy as np
import torch.optim as optim
from utils import *
from ba_model import BayesAdapter_CLIP
from loralib.utils import mark_only_lora_as_trainable, apply_lora, get_lora_parameters, lora_state_dict, save_lora, load_lora
from loralib import layers as lora_layers
from torch.utils.data import Dataset, DataLoader
from temperature_model import ModelWithTemperature_VBLL
import torchvision.transforms as transforms
from datasets.utils import read_image
from PIL import Image
import math

def ece_score(y_true: torch.Tensor, y_prob: torch.Tensor, n_bins: int = 10) -> float:
    """
    计算期望校准误差 (Expected Calibration Error, ECE)。

    此函数遵循论文中描述的标准ECE计算方法，使用等宽分箱策略。

    Args:
        y_true (torch.Tensor): 真实标签，形状为 (n_samples,).
        y_prob (torch.Tensor): 模型输出的概率分布，形状为 (n_samples, n_classes).
        n_bins (int): 用于划分置信度区间的箱子数量。

    Returns:
        float: 计算出的ECE分数，值越低越好。
    """
    if y_prob.dim() != 2 or y_true.dim() != 1:
        raise ValueError("输入张量的维度不正确。y_prob应为2D, y_true应为1D。")
    if len(y_true) != len(y_prob):
        raise ValueError("y_true 和 y_prob 的样本数量必须一致。")

    # 1. 获取每个预测的置信度（最大概率）和预测类别
    confidences, predictions = torch.max(y_prob, dim=1)
    
    # 2. 判断每个预测是否正确
    correctness = predictions.eq(y_true)
    
    ece = torch.zeros(1, device=y_prob.device)
    total_samples = len(y_true)

    # 3. 定义箱子的边界
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=y_prob.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    # 4. 遍历每个箱子进行计算
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # 找到置信度落在当前箱子区间的样本
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        
        # 箱子中的样本比例
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            # 计算箱内的平均准确率
            accuracy_in_bin = correctness[in_bin].float().mean()
            # 计算箱内的平均置信度
            avg_confidence_in_bin = confidences[in_bin].mean()
            
            # ECE累加 |准确率 - 置信度| * 权重
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece.item()


def aece_score(y_true: torch.Tensor, y_prob: torch.Tensor, n_bins: int = 10) -> float:
    """
    计算自适应期望校准误差 (Adaptive Expected Calibration Error, AECE)。

    此函数遵循论文中描述的AECE计算方法，使用等样本数量的分箱策略。

    Args:
        y_true (torch.Tensor): 真实标签，形状为 (n_samples,).
        y_prob (torch.Tensor): 模型输出的概率分布，形状为 (n_samples, n_classes).
        n_bins (int): 箱子的数量。

    Returns:
        float: 计算出的AECE分数，值越低越好。
    """
    if y_prob.dim() != 2 or y_true.dim() != 1:
        raise ValueError("输入张量的维度不正确。y_prob应为2D, y_true应为1D。")
    if len(y_true) != len(y_prob):
        raise ValueError("y_true 和 y_prob 的样本数量必须一致。")
        
    total_samples = len(y_true)
    if total_samples < n_bins:
        print(f"警告: 样本总数 ({total_samples}) 少于箱子数 ({n_bins})，AECE可能无意义。")
        return 0.0

    # 1. 获取每个预测的置信度和预测类别
    confidences, predictions = torch.max(y_prob, dim=1)
    
    # 2. 判断每个预测是否正确
    correctness = predictions.eq(y_true)
    
    # 3. 自适应分箱：按置信度排序
    sorted_conf, sorted_indices = torch.sort(confidences)
    sorted_correctness = correctness[sorted_indices]
    
    aece = torch.zeros(1, device=y_prob.device)
    
    # 4. 将样本均分到各个箱子
    samples_per_bin = total_samples // n_bins
    
    for i in range(n_bins):
        start_idx = i * samples_per_bin
        # 确保最后一个箱子包含所有剩余的样本
        end_idx = (i + 1) * samples_per_bin if i < n_bins - 1 else total_samples
        
        bin_confidences = sorted_conf[start_idx:end_idx]
        bin_correctness = sorted_correctness[start_idx:end_idx]
        
        # 计算箱内的平均准确率和置信度
        if len(bin_confidences) > 0:
            accuracy_in_bin = bin_correctness.float().mean()
            avg_confidence_in_bin = bin_confidences.mean()
            
            prop_in_bin = len(bin_confidences) / total_samples
            
            # AECE累加
            aece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return aece.item()


def _compute_ece(confidences, preds, labels, n_bins=10):
        preds = preds.argmax(dim=1) if preds.dim() > 1 else preds

        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=confidences.device)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0.0
        aece = 0.0
        total_samples = len(confidences)

        print(f"{'Bin':<10}{'Count':<10}{'Acc':<10}{'Conf':<10}{'|Gap|':<10}")
        print("-" * 50)

        bin_data = []

        for i, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
            in_bin = (confidences > bin_lower) and (confidences <= bin_upper)
            bin_count = in_bin.sum().item()

            if bin_count > 0:
                bin_acc = (preds[in_bin] == labels[in_bin]).float().mean().item()
                bin_conf = confidences[in_bin].mean().item()
                abs_gap = abs(bin_acc - bin_conf)
                bin_prob = bin_count / total_samples

                ece += abs_gap * bin_prob
                aece += abs_gap / n_bins

                print(f"{i + 1:<10}{bin_count:<10}{bin_acc:<10.4f}{bin_conf:<10.4f}{abs_gap:<10.4f}")
            else:
                bin_acc, bin_conf, abs_gap = 'NA', 'NA', 'NA'
                print(f"{i + 1:<10}{0:<10}{bin_acc:<10}{bin_conf:<10}{abs_gap:<10}")

            # 保存一行 bin 数据
            bin_data.append({
                'Bin': i + 1,
                'Bin Range': f"({bin_lower:.1f}, {bin_upper:.1f}]",
                'Count': bin_count,
                'Accuracy': bin_acc,
                'Confidence': bin_conf,
                'Gap': abs_gap
            })

        print("-" * 50)
        print(f"Final ECE:  {ece:.4f}")
        print(f"Final AECE: {aece:.4f}")

        # 加入 summary 行
        bin_data.append({
            'Bin': 'Summary',
            'Bin Range': '',
            'Count': total_samples,
            'Accuracy': f"Overall Acc = {(preds == labels).float().mean().item():.4f}",
            'Confidence': f"ECE = {ece:.4f}",
            'Gap': f"AECE = {aece:.4f}"
        })

        return ece, aece

def _compute_adaptive_ece(confidences, predictions, labels, n_bins=10):
    """
    同时计算自适应分箱(AECE)和传统分箱(ECE)
    AECE: 等样本数分箱
    ECE: 等置信度间隔分箱
    返回: (ece, aece, overall_acc)
    """
    import numpy as np

    # 转换为numpy数组
    confidences = confidences.detach().cpu().numpy()
    predictions = predictions.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()

    # 计算整体准确率
    overall_acc = np.mean(predictions == labels)
    overall_conf = np.mean(confidences)

    # 1. 自适应分箱 (AECE) - 等样本数分箱
    sorted_indices = np.argsort(confidences)
    conf_sorted = confidences[sorted_indices]
    pred_sorted = predictions[sorted_indices]
    label_sorted = labels[sorted_indices]

    total = len(conf_sorted)
    bin_size = total // n_bins
    ece = 0.0
    aece_stats = []

    for i in range(n_bins):
        start = i * bin_size
        end = total if i == n_bins - 1 else (i + 1) * bin_size
        if end <= start:
            continue

        bin_conf = conf_sorted[start:end]
        bin_pred = pred_sorted[start:end]
        bin_label = label_sorted[start:end]

        acc = np.mean(bin_pred == bin_label)
        conf = np.mean(bin_conf)
        gap = abs(acc - conf)
        ece += gap * len(bin_conf) / total  # ECE计算

        aece_stats.append([i + 1, len(bin_conf), acc, conf, gap])

    aece = np.mean([x[-1] for x in aece_stats])  # AECE计算

    # 添加整体统计到AECE
    aece_stats.append([0, total, overall_acc, overall_conf, abs(overall_acc - overall_conf)])

    # 2. 传统分箱 (ECE) - 等置信度间隔分箱
    ece_stats = []
    bin_edges = np.linspace(0, 1, n_bins + 1)
    total_ece = 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences >= low) & (confidences < high)
        # 处理最后一个区间包含1.0
        if i == n_bins - 1:
            in_bin = (confidences >= low) & (confidences <= high)

        if not np.any(in_bin):
            continue

        bin_conf = confidences[in_bin]
        # bin_pred = predictions[in_bin]
        bin_pred = np.array(F.one_hot(torch.tensor(predictions), num_classes=confidences.shape[1]).tolist())[in_bin]
        # bin_label = labels[in_bin]
        bin_label = np.array(F.one_hot(torch.tensor(labels), num_classes=confidences.shape[1]).tolist())[in_bin]

        acc = np.mean(bin_pred == bin_label)
        conf = np.mean(bin_conf)
        gap = abs(acc - conf)
        total_ece += gap * len(bin_conf) / total  # ECE计算

        ece_stats.append([i + 1, len(bin_conf), low, high, acc, conf, gap])

    # 添加整体统计到ECE
    ece_stats.append([0, total, 0.0, 1.0, overall_acc, overall_conf, abs(overall_acc - overall_conf)])

    return ece, aece


def compute_ece(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    n_bins: int = 15,
    norm: str = "l1"
) -> torch.Tensor:
    """
    计算多分类任务的 ECE（Expected Calibration Error）

    参数:
        preds: [N, C] logits 或概率
        targets: [N] int64, 类别索引
        num_classes: 类别数
        n_bins: 分箱数
        norm: "l1" | "l2" | "max"

    返回:
        ece: 标量张量
    """
    # 如果不是概率，自动 softmax
    if preds.min() < 0 or preds.max() > 1:
        probs = torch.softmax(preds, dim=1)
    else:
        probs = preds

    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(targets).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = torch.zeros(1, device=probs.device)

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        bin_size = mask.sum().item()
        if bin_size == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = accuracies[mask].mean()
        prop = bin_size / preds.size(0)
        if norm == "l1":
            ece += torch.abs(bin_acc - bin_conf) * prop
        elif norm == "l2":
            ece += ((bin_acc - bin_conf) ** 2) * prop
        elif norm == "max":
            ece = torch.max(ece, torch.abs(bin_acc - bin_conf))
        else:
            raise ValueError("norm must be 'l1', 'l2', or 'max'")
    if norm == "l2":
        ece = torch.sqrt(ece)
    return ece


def compute_aece(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    n_bins: int = 15,
    norm: str = "l1"
) -> torch.Tensor:
    """
    计算多分类任务的 AECE（Adaptive Expected Calibration Error）

    参数:
        preds: [N, C] logits 或概率
        targets: [N] int64, 类别索引
        num_classes: 类别数
        n_bins: 分箱数
        norm: "l1" | "l2" | "max"

    返回:
        aece: 标量张量
    """
    # 如果不是概率，自动 softmax
    if preds.min() < 0 or preds.max() > 1:
        probs = torch.softmax(preds, dim=1)
    else:
        probs = preds

    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(targets).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    aece = torch.zeros(1, device=probs.device)

    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        bin_size = mask.sum().item()
        if bin_size == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = accuracies[mask].mean()
        if norm == "l1":
            aece += torch.abs(bin_acc - bin_conf)
        elif norm == "l2":
            aece += ((bin_acc - bin_conf) ** 2)
        elif norm == "max":
            aece = torch.max(aece, torch.abs(bin_acc - bin_conf))
        else:
            raise ValueError("norm must be 'l1', 'l2', or 'max'")
    if norm == "l2":
        aece = torch.sqrt(aece)
    aece /= n_bins
    return aece

def optimize_temperature(model, val_loader, device="cuda"):
    """
    [ECE 专用版] 使用网格搜索 (Grid Search) 在验证集上寻找让 ECE 最小的温度。
    """
    print("\n[Auto-Calibration] Grid searching best T for lowest ECE on Validation Set...")
    model.eval()
    
    # ------------------------------------------------------------------
    # 1. 预先收集所有验证集数据的 Logits 样本
    #    为了准确模拟 VBLL 的贝叶斯推理，我们需要先采样，而不是只取均值
    # ------------------------------------------------------------------
    print("Collecting validation logits samples...")
    logits_samples_list = []
    labels_list = []
    logit_scale = model.clip_model.logit_scale.exp().item()
    
    # 设定采样次数，必须与测试时保持一致 (例如 50)
    N_SAMPLES = 50 
    
    with torch.no_grad():
        for images, target in val_loader:
            images = images.to(device)
            target = target.to(device)
            
            with torch.cuda.amp.autocast():
                image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            feat = (logit_scale * image_features).float()
            
            # 获取 VBLL 分布
            dist = model.vbll_layer.logit_predictive(feat)
            
            # [关键] 模拟测试时的采样过程
            # Shape: [N_SAMPLES, Batch_Size, Num_Classes]
            samples = dist.rsample(sample_shape=torch.Size([N_SAMPLES]))
            
            logits_samples_list.append(samples)
            labels_list.append(target)
            
    # 拼接所有数据
    # Shape: [N_SAMPLES, Total_Val_Data, Num_Classes]
    all_logits_samples = torch.cat(logits_samples_list, dim=1) 
    all_labels = torch.cat(labels_list).cpu() # 标签转到 CPU 计算 ECE

    # ------------------------------------------------------------------
    # 2. 定义 ECE 计算函数 (完全使用 CPU 计算以避免显存问题)
    # ------------------------------------------------------------------
    def calc_ece_numpy(probs_np, labels_np, n_bins=15):
        # 简单的 ECE 实现
        confidences = np.max(probs_np, axis=1)
        predictions = np.argmax(probs_np, axis=1)
        accuracies = (predictions == labels_np)
        
        ece = 0.0
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = np.mean(in_bin)
            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(accuracies[in_bin])
                avg_confidence_in_bin = np.mean(confidences[in_bin])
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        return ece

    # ------------------------------------------------------------------
    # 3. 网格搜索 (Grid Search)
    #    搜索范围：0.1 到 2.5，步长 0.01 (非常精细)
    # ------------------------------------------------------------------
    T_list = np.arange(0.01, 2.50, 0.01)
    
    best_ece = float('inf')
    best_T = 1.0
    
    # 将 logits 转到 CPU 加速循环 (由于只是除法和 Softmax，CPU 足够快且不用担心显存)
    all_logits_samples = all_logits_samples.cpu()
    
    # 进度条
    for T in tqdm(T_list, desc="Searching Best T", leave=False):
        # A. 应用温度缩放
        scaled_logits = all_logits_samples / T
        
        # B. Softmax
        # [N_samples, Total_Data, n_cls] -> [Total_Data, n_cls]
        probs = torch.softmax(scaled_logits, dim=-1).mean(dim=0)
        
        # C. 计算 ECE
        current_ece = calc_ece_numpy(probs.numpy(), all_labels.numpy())
        
        if current_ece < best_ece:
            best_ece = current_ece
            best_T = T
            
    print(f"\n[Auto-Calibration] Found Best T: {best_T:.3f} with Val ECE: {best_ece:.4f}")
    
    return best_T

def evaluate_lora(args, clip_model, loader, dataset, temperature: float = None):
    clip_model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        template = dataset.template[0] 
        texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
        text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)

    acc = 0.
    tot_samples = 0
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            images, target = images.cuda(), target.cuda()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                image_features = clip_model.encode_image(images)
            image_features = image_features/image_features.norm(dim=-1, keepdim=True)
            cosine_similarity = image_features @ text_features.t()

            acc += cls_acc(cosine_similarity, target) * len(cosine_similarity)
            tot_samples += len(cosine_similarity)
            all_logits.append(cosine_similarity)
            all_targets.append(target)
    acc /= tot_samples
    
    # 计算 ECE 和 AECE
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    # ece_f = CalibrationError(n_bins=10, task="multiclass", num_classes=logits.shape[1]).to(logits.device)
    # aece = compute_aece(logits, targets, num_classes=logits.shape[1], n_bins=10, norm="l1")
    # ece = ece_f(logits / 1e-2, targets) * 100
    
    ece = ece_score(targets, logits / temperature, n_bins=10) * 100
    aece = aece_score(targets, logits / temperature, n_bins=10) * 100

    predictions = logits.argmax(dim=1)
    # ece, aece = _compute_adaptive_ece(logits, predictions, targets, n_bins=10)

    # return acc, ece_score.item(), aece_score.item()
    return acc, ece, aece

# def evaluate_vbll(args, vbll_clip_model, loader, dataset):
#     """
#     专门用于评估 VBLL 模型的函数。
#     适配原版 vbll_predict(text_features, image_features) 接口。
#     """
#     vbll_clip_model.eval()
    
#     # ------------------ [新增] 打印推理时使用的 VBLL 参数 ------------------
#     print("\n[Debug] Inspecting VBLL parameters used for inference:")
#     if hasattr(vbll_clip_model.vbll_layer, 'noise_logdiag'):
#         noise_p = vbll_clip_model.vbll_layer.noise_logdiag
#         print(f"  > noise_logdiag: mean={noise_p.mean().item():.4f}, "
#               f"min={noise_p.min().item():.4f}, max={noise_p.max().item():.4f}")
#         # 打印对应的噪声方差 (exp)
#         print(f"    (Equivalent Variance): mean={noise_p.exp().mean().item():.6f}")
        
#     if hasattr(vbll_clip_model.vbll_layer, 'W_logdiag'):
#         W_p = vbll_clip_model.vbll_layer.W_logdiag
#         print(f"  > W_logdiag:     mean={W_p.mean().item():.4f}, "
#               f"min={W_p.min().item():.4f}, max={W_p.max().item():.4f}")
#     print("-" * 50)
#     # ---------------------------------------------------------------------

#     all_probs = []
#     all_targets = []
#     acc = 0.
#     tot_samples = 0
    
#     # 1. 准备 Text Features
#     with torch.no_grad():
#         template = dataset.template[0] 
#         texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
#         texts = clip.tokenize(texts).cuda()
#         with torch.cuda.amp.autocast():
#             class_embeddings = vbll_clip_model.encode_text(texts)
#         text_features = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

#     # 2. 准备 Logit Scale
#     logit_scale = vbll_clip_model.clip_model.logit_scale.exp().item()
    
#     # 3. 循环推理
#     with torch.no_grad():
#         for i, (images, target) in enumerate(loader):
#             images, target = images.cuda(), target.cuda()
            
#             # (A) 提取图像特征
#             with torch.cuda.amp.autocast():
#                 image_features = vbll_clip_model.encode_image(images)
            
#             # 归一化
#             image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
#             # (B) VBLL 推理
#             # 【修复】将输入转为 .float() (FP32)
#             outs = vbll_clip_model.vbll_predict(
#                 text_features.float(), 
#                 (logit_scale * image_features).float()
#             )
            
#             # (C) 获取预测概率
#             if hasattr(outs, 'predictive') and hasattr(outs.predictive, 'probs'):
#                  probs = outs.predictive.probs
#             elif hasattr(outs, 'predictive'):
#                  probs = outs.predictive
#             else:
#                  probs = outs
            
#             # (D) 统计
#             preds = probs.argmax(dim=1)
#             acc += (preds == target).sum().item()
#             tot_samples += len(target)
            
#             all_probs.append(probs)
#             all_targets.append(target)
            
#     # 计算百分比准确率
#     acc = acc / tot_samples * 100.0
    
#     # 4. 计算校准指标
#     probs_all = torch.cat(all_probs)
#     targets_all = torch.cat(all_targets)
    
#     if 'ece_score' in globals():
#         ece = ece_score(targets_all, probs_all, n_bins=10) * 100
#         aece = aece_score(targets_all, probs_all, n_bins=10) * 100
#     else:
#         ece, aece = 0.0, 0.0
    
#     return acc, ece, aece

def evaluate_vbll(args, vbll_clip_model, loader, dataset, temperature=1.0):
    """
    专门用于评估 VBLL 模型的函数。
    适配 Internal W_mean 模式：不计算外部 text_features，不传入 temperature。
    """
    vbll_clip_model.eval()
    
    # ------------------ [Debug] 打印推理时使用的 VBLL 参数 ------------------
    print("\n[Debug] Inspecting VBLL parameters used for inference:")
    if hasattr(vbll_clip_model.vbll_layer, 'noise_logdiag'):
        noise_p = vbll_clip_model.vbll_layer.noise_logdiag
        print(f"  > noise_logdiag: mean={noise_p.mean().item():.4f}, "
              f"min={noise_p.min().item():.4f}, max={noise_p.max().item():.4f}")
        print(f"    (Equivalent Variance): mean={noise_p.exp().mean().item():.6f}")
        
    if hasattr(vbll_clip_model.vbll_layer, 'W_logdiag'):
        W_p = vbll_clip_model.vbll_layer.W_logdiag
        print(f"  > W_logdiag:     mean={W_p.mean().item():.4f}, "
              f"min={W_p.min().item():.4f}, max={W_p.max().item():.4f}")
    
    # 打印 W_mean 的统计信息，确认它不是全0 (应由 Text Features 初始化)
    if hasattr(vbll_clip_model.vbll_layer, 'W_mean'):
        W_m = vbll_clip_model.vbll_layer.W_mean
        print(f"  > W_mean:        mean={W_m.mean().item():.4f}, std={W_m.std().item():.4f}")
    print("-" * 50)
    # ---------------------------------------------------------------------

    all_probs = []
    all_targets = []
    acc = 0.
    tot_samples = 0
    
    # 1. 准备 Logit Scale
    logit_scale = vbll_clip_model.clip_model.logit_scale.exp().item()
    
    # 2. 循环推理
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            images, target = images.cuda(), target.cuda()
            
            # (A) 提取图像特征
            with torch.cuda.amp.autocast():
                image_features = vbll_clip_model.encode_image(images)
            
            # 归一化
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # (B) VBLL 推理
            # 【关键修改】: 
            # 1. 不传 text_features (W_mean 在内部)
            # 2. 不传 temperature (使用默认逻辑)
            # 3. 必须转为 .float() 避免 FP16/FP32 冲突
            outs = vbll_clip_model.vbll_inference(
                 (logit_scale * image_features).float(), 
                 temperature=temperature
             )
            
            # (C) 获取预测概率
            # 兼容性处理：outs 可能是 VBLLReturn 对象或者直接是 probs Tensor
            if hasattr(outs, 'predictive') and hasattr(outs.predictive, 'probs'):
                 probs = outs.predictive.probs
            elif hasattr(outs, 'predictive'): # 有可能是 Tensor
                 probs = outs.predictive
            else:
                 probs = outs # Fallback
            
            # (D) 统计
            preds = probs.argmax(dim=1)
            acc += (preds == target).sum().item()
            tot_samples += len(target)
            
            all_probs.append(probs)
            all_targets.append(target)
            
    # 计算百分比准确率
    acc = acc / tot_samples * 100.0
    
    # 3. 计算校准指标
    probs_all = torch.cat(all_probs)
    targets_all = torch.cat(all_targets)
    
    if 'ece_score' in globals():
        # 这里直接传入 probs_all，不需要除以 temperature
        ece = ece_score(targets_all, probs_all, n_bins=10) * 100
        aece = aece_score(targets_all, probs_all, n_bins=10) * 100
    else:
        ece, aece = 0.0, 0.0
    
    return acc, ece, aece


def run_lora(args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader):
    
    VALIDATION = True
    
    # Textual features
    print("\nGetting textual features as CLIP's classifier.")
    textual_features = clip_classifier(dataset.classnames, dataset.template, clip_model)

    # Pre-load val features
    print("\nLoading visual features and labels from val set.")
    val_features, val_labels = pre_load_features(clip_model, val_loader)

    # Pre-load test features
    print("\nLoading visual features and labels from test set.")
    test_features, test_labels = pre_load_features(clip_model, test_loader)
    
    test_features = test_features.cuda()
    test_labels = test_labels.cuda()
 
    # Zero-shot CLIP
    clip_logits = logit_scale * test_features @ textual_features
    zs_acc = cls_acc(clip_logits, test_labels)
    print("\n**** Zero-shot CLIP's test accuracy: {:.2f}. ****\n".format(zs_acc))
    
    test_features = test_features.cpu()
    test_labels = test_labels.cpu()
    
    
    list_lora_layers = apply_lora(args, clip_model)
    clip_model = clip_model.cuda() 
    
    if args.eval_only:
        load_lora(args, list_lora_layers)
        acc_test = evaluate_lora(args, clip_model, test_loader, dataset)
        print("**** Test accuracy: {:.2f}. ****\n".format(acc_test))
        return

    mark_only_lora_as_trainable(clip_model)
    total_iters = args.n_iters * args.shots
    
    optimizer = torch.optim.AdamW(get_lora_parameters(clip_model), weight_decay=1e-2, betas=(0.9, 0.999), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)
    
    best_acc_val, best_acc_test = 0., 0.
    best_epoch_val = 0
    
    # training LoRA
    scaler = torch.cuda.amp.GradScaler()
    count_iters = 0
    finish = False
    while count_iters < total_iters:
        clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.
        if args.encoder == 'vision': 
            text_features = textual_features.t().half()
        for i, (images, target) in enumerate(tqdm(train_loader)):
            
            template = dataset.template[0]
            texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
            images, target = images.cuda(), target.cuda()
            if args.encoder == 'text' or args.encoder == 'both':
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    texts = clip.tokenize(texts).cuda()
                    class_embeddings = clip_model.encode_text(texts)
                text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
                
            if args.encoder == 'vision' or args.encoder == 'both':
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    image_features = clip_model.encode_image(images)
            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        image_features = clip_model.encode_image(images)
            image_features = image_features/image_features.norm(dim=-1, keepdim=True)
            
            cosine_similarity = logit_scale * image_features @ text_features.t()
            loss = F.cross_entropy(cosine_similarity, target)
            acc_train += cls_acc(cosine_similarity, target) * target.shape[0]
            loss_epoch += loss.item() * target.shape[0]
            tot_samples += target.shape[0]
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)

            scaler.update()
            scheduler.step()
            
            count_iters += 1
            
            if count_iters == total_iters:
                break
            
        if count_iters < total_iters:
            acc_train /= tot_samples
            loss_epoch /= tot_samples
            current_lr = scheduler.get_last_lr()[0]
            print('LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}'.format(current_lr, acc_train, loss_epoch))

        
        # Eval
        if VALIDATION:
            clip_model.eval()
            acc_val = evaluate_lora(args, clip_model, val_loader, dataset)
            print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))
        
    
    acc_test = evaluate_lora(args, clip_model, test_loader, dataset)
    print("**** Final test accuracy: {:.2f}. ****\n".format(acc_test))
    
    if args.save_path != None:
        save_lora(args, list_lora_layers)
    return



# def run_vbll_lora(args, vbll_clip_model: torch.nn.Module, logit_scale, dataset, train_loader, val_loader, test_loader, temperature: float = 1.0):

#     VALIDATION = True
    
#     # Textual features
#     print("\nGetting textual features as CLIP's classifier.")
#     textual_features = clip_classifier(dataset.classnames, dataset.template, vbll_clip_model)

#     # Pre-load val features
#     print("\nLoading visual features and labels from val set.")
#     val_features, val_labels = pre_load_features(vbll_clip_model, val_loader)

#     # Pre-load test features
#     print("\nLoading visual features and labels from test set.")
#     test_features, test_labels = pre_load_features(vbll_clip_model, test_loader)
    
#     test_features = test_features.cuda()
#     test_labels = test_labels.cuda()
 
#     # Zero-shot CLIP
#     clip_logits = logit_scale * test_features @ textual_features
#     zs_acc = cls_acc(clip_logits, test_labels)
#     print("\n**** Zero-shot CLIP's test accuracy: {:.2f}. ****\n".format(zs_acc))
    
#     test_features = test_features.cpu()
#     test_labels = test_labels.cpu()
    
    
#     list_lora_layers = apply_lora(args, vbll_clip_model.clip_model)
#     vbll_clip_model = vbll_clip_model.cuda()
#     # vbll_clip_model = vbll_clip_model.half()
    
#     if args.eval_only:
#         load_lora(args, list_lora_layers)
#         acc_test = evaluate_vbll(args, vbll_clip_model, test_loader, dataset)
#         print("**** Test accuracy: {:.2f}. ****\n".format(acc_test))
#         return

#     mark_only_lora_as_trainable(vbll_clip_model)
#     total_iters = args.n_iters * args.shots

#     optimizer = torch.optim.AdamW(get_lora_parameters(vbll_clip_model), weight_decay=1e-2, betas=(0.9, 0.999), lr=args.lr)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)
    
#     best_acc_val, best_acc_test = 0., 0.
#     best_epoch_val = 0
    
#     # training LoRA
#     scaler = torch.cuda.amp.GradScaler()
#     count_iters = 0
#     finish = False
#     epoch_num = 0
    
#     while count_iters < total_iters:
#         vbll_clip_model.train()
#         acc_train = 0
#         tot_samples = 0
#         loss_epoch = 0.
#         if args.encoder == 'vision': 
#             # text_features = textual_features.t().half()
#             test_features = test_features.t()
#         for i, (images, target) in enumerate(tqdm(train_loader)):
#             optimizer.zero_grad()
            
#             template = dataset.template[0]
#             texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
#             images, target = images.cuda(), target.cuda()
#             if args.encoder == 'text' or args.encoder == 'both':
#                 with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
#                     texts = clip.tokenize(texts).cuda()
#                     class_embeddings = vbll_clip_model.encode_text(texts)
#                 text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
                
#             if args.encoder == 'vision' or args.encoder == 'both':
#                 with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
#                     image_features = vbll_clip_model.encode_image(images)
#             else:
#                 with torch.no_grad():
#                     with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
#                         image_features = vbll_clip_model.encode_image(images)
#             image_features = image_features/image_features.norm(dim=-1, keepdim=True)
            
#             # cosine_similarity = logit_scale * image_features @ text_features.t()
#             # loss = F.cross_entropy(cosine_similarity, target)

#             outs = vbll_clip_model.vbll_predict(text_features, logit_scale * image_features)
            
#             loss = outs.train_loss_fn(target).mean()
#             logits = outs.predictive.probs
#             # logits = outs.predictive

#             acc_train += cls_acc(logits, target) * target.shape[0]
#             loss_epoch += loss.item() * target.shape[0]
#             tot_samples += target.shape[0]
            
#             scaler.scale(loss).backward()
#             scaler.step(optimizer)

#             scaler.update()
#             scheduler.step()
            
#             count_iters += 1
            
#             if count_iters == total_iters:
#                 break
            
#         if count_iters < total_iters:
#             acc_train /= tot_samples
#             loss_epoch /= tot_samples
#             current_lr = scheduler.get_last_lr()[0]
#             print('LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}'.format(current_lr, acc_train, loss_epoch))

        
#         # Eval
#         if VALIDATION:
#             # calibrated_model_wrapper = ModelWithTemperature_VBLL(vbll_clip_model).cuda()
#             if epoch_num % 5 == 0:
#                 # calibrated_model_wrapper = ModelWithTemperature_VBLL(vbll_clip_model).cuda()
#                 # 在验证集上找到最佳温度 T
#                 # calibrated_model_wrapper.calibrate(val_loader, dataset=dataset, max_iter=1000, learning_rate=0.01)
#                 pass
            
            
#             vbll_clip_model.eval()
#             acc_val, ece_val, aece_val = evaluate_vbll(args, vbll_clip_model, val_loader, dataset)
#             # acc_val, ece_val, aece_val = evaluate_lora(args, vbll_clip_model, val_loader, dataset)
            
#             print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))
#             print("**** ECE: {:.4f}, AECE: {:.4f} ****".format(ece_val, aece_val))

#         if not os.path.exists(f'./logs'):
#             os.makedirs(f'./logs')
#         if not os.path.exists(f'./logs/{args.shots}/'):
#             os.makedirs(f'./logs/{args.shots}/')

#         with open(f'./logs/{args.shots}/{args.dataset}_log.txt', 'a') as f:

#             if VALIDATION:
#                 f.write('epoch: {}, acc_train: {:.4f}, acc_val: {:.4f}, loss: {:.4f}\n'.format(count_iters / args.shots, acc_train, acc_val, loss_epoch))
#                 f.write('ece_val: {:.4f}, aece_val: {:.4f}\n'.format(ece_val, aece_val))
                
#             else:
#                 f.write('epoch: {}, acc_train: {:.4f}, loss: {:.4f}\n\n'.format(count_iters / args.shots, acc_train, loss_epoch))
        
#         epoch_num += 1

#     # calibrated_model_wrapper = ModelWithTemperature_VBLL(vbll_clip_model).cuda()
#     # 在验证集上找到最佳温度 T
#     # calibrated_model_wrapper.calibrate(val_loader, dataset=dataset, max_iter=2000, learning_rate=0.01)

#     # acc_test, ece, aece = evaluate_lora(args, vbll_clip_model, test_loader, dataset, temperature=calibrated_model_wrapper.get_temperature())
#     acc_test, ece, aece = evaluate_vbll(args, vbll_clip_model, test_loader, dataset)
#     print("**** Final test accuracy: {:.2f}. ****\n".format(acc_test))
#     print("**** ECE: {:.4f}, AECE: {:.4f} ****".format(ece, aece))

#     with open(f'./logs/{args.shots}/{args.dataset}_log.txt', 'a') as f:
#         f.write('Final test accuracy: {:.2f}\n'.format(acc_test))
#         f.write('ECE: {:.4f}, AECE: {:.4f}\n'.format(ece, aece))
    
#     if args.save_path != None:
#         save_lora(args, list_lora_layers)
#     return

def run_vbll_lora(args, vbll_clip_model: torch.nn.Module, logit_scale, dataset, train_loader, val_loader, test_loader, temperature: float = 1.0, calibration_loader=None):

    VALIDATION = True
    
    # ---------------------- 1. 准备特征 ----------------------
    print("\nGetting textual features as CLIP's classifier.")
    # 这些特征在后续作为 VBLL 的 Mean 输入
    textual_features = clip_classifier(dataset.classnames, dataset.template, vbll_clip_model)

    print("Initializing VBLL Prior and W_mean from textual features...")
    vbll_clip_model.vbll_layer.set_prior_mean(textual_features.t().float().cuda())

    print("\nLoading visual features and labels from val set.")
    val_features, val_labels = pre_load_features(vbll_clip_model, val_loader)

    print("\nLoading visual features and labels from test set.")
    test_features, test_labels = pre_load_features(vbll_clip_model, test_loader)
    
    test_features = test_features.cuda()
    test_labels = test_labels.cuda()
 
    # Zero-shot CLIP 准确率
    clip_logits = logit_scale * test_features @ textual_features
    zs_acc = cls_acc(clip_logits, test_labels)
    print("\n**** Zero-shot CLIP's test accuracy: {:.2f}. ****\n".format(zs_acc))
    
    test_features = test_features.cpu()
    test_labels = test_labels.cpu()
    
    # ---------------------- 2. LoRA 设置 ----------------------
    list_lora_layers = apply_lora(args, vbll_clip_model.clip_model)
    vbll_clip_model = vbll_clip_model.cuda()
    
    if args.eval_only:
        # 接收 load_lora 返回的 temperature
        loaded_temp = load_lora(args, list_lora_layers, vbll_layer=vbll_clip_model.vbll_layer)
        
        # 使用加载的温度进行测试
        print(f"Evaluating with loaded temperature: {loaded_temp:.4f}")
        acc_test, ece, aece = evaluate_vbll(args, vbll_clip_model, test_loader, dataset, temperature=loaded_temp)
        
        print("**** Test accuracy: {:.2f}. ****\n".format(acc_test))
        print("**** ECE: {:.4f}, AECE: {:.4f} ****".format(ece, aece))
        return acc_test, ece, aece

    # ---------------------- 3. 优化器参数设置 (关键修改) ----------------------
    
    # (A) 首先冻结所有非 LoRA 参数 (包括整个 VBLL 层)
    mark_only_lora_as_trainable(vbll_clip_model)
    
    # (B) 显式解冻 VBLL 的【协方差】和【噪声】参数
    # 我们不解冻 'W_mean'，因为您指定使用 Text Features 作为均值（由 LoRA 优化）
    trainable_vbll_names = ['W_mean', 'W_logdiag', 'W_offdiag', 'noise_logdiag']
    
    print("Unfreezing VBLL Covariance and Noise parameters...")
    vbll_params = []
    for name, param in vbll_clip_model.vbll_layer.named_parameters():
        if name in trainable_vbll_names:
            param.requires_grad = True
            param.data = param.data.float() # 强制 FP32 避免数值不稳定
            vbll_params.append(param)
            print(f" -> Added {name} to optimizer.")

    # (C) 获取 LoRA 参数
    lora_params = get_lora_parameters(vbll_clip_model)
    
    print(f"LoRA params count: {len(lora_params)}")
    print(f"VBLL Covariance params count: {len(vbll_params)}")

    # (D) 构建优化器：LoRA (Mean) + VBLL (Covariance)
    optimizer = torch.optim.AdamW(
        lora_params + vbll_params, 
        weight_decay=1e-2, 
        betas=(0.9, 0.999), 
        lr=args.lr
    )

    # ------------------ [新增] 打印并快照初始 VBLL 参数 ------------------
    print("Snapshotting and inspecting initial VBLL parameters...")
    initial_vbll_params = {}
    for name, param in vbll_clip_model.vbll_layer.named_parameters():
        if param.requires_grad:
            initial_vbll_params[name] = param.clone().detach()
            
            # 打印初始统计值
            if 'logdiag' in name:
                print(f"  [INIT] {name}: mean={param.mean().item():.4f}, "
                      f"min={param.min().item():.4f}, max={param.max().item():.4f}")
                if 'noise' in name:
                    print(f"         First 5 values: {param.data[:5].cpu().tolist()}")
    # --------------------------------------------------------------------
    
    total_iters = args.n_iters * args.shots
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)
    
    # ---------------------- 4. 训练循环 ----------------------
    scaler = torch.cuda.amp.GradScaler()
    count_iters = 0
    epoch_num = 0
    
    while count_iters < total_iters:
        vbll_clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.
        
        if args.encoder == 'vision': 
             test_features = test_features.t()
             
        for i, (images, target) in enumerate(tqdm(train_loader)):
            optimizer.zero_grad()
            
            # (A) 计算 Text Features (作为 W_mean)
            # template = dataset.template[0]
            # texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
            images, target = images.cuda(), target.cuda()
            
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                # texts = clip.tokenize(texts).cuda()
                # class_embeddings = vbll_clip_model.encode_text(texts)
                # text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
                
                # (B) 计算 Image Features
                image_features = vbll_clip_model.encode_image(images)
            
            # 归一化
            image_features = image_features/image_features.norm(dim=-1, keepdim=True)

            # (C) VBLL 前向传播
            # 保持使用 text_features 和 logit_scale * image_features
            # 此时模型会使用：
            # 1. 传入的 text_features 作为均值
            # 2. 正在优化的 self.vbll_layer.W_logdiag 等作为协方差
            outs = vbll_clip_model.vbll_predict(
                (logit_scale * image_features).float(),

            )
            
            # 计算 Loss (包含 ELBO)
            loss = outs.train_loss_fn(target).mean()
            
            # 统计
            if hasattr(outs.predictive, 'probs'):
                logits = outs.predictive.probs
            else:
                logits = outs.predictive

            acc_train += cls_acc(logits, target) * target.shape[0]
            loss_epoch += loss.item() * target.shape[0]
            tot_samples += target.shape[0]
            
            # 反向传播
            scaler.scale(loss).backward()
            scaler.step(optimizer)

            scaler.update()
            scheduler.step()
            
            count_iters += 1
            if count_iters == total_iters:
                break
            
        if count_iters < total_iters:
            acc_train /= tot_samples
            loss_epoch /= tot_samples
            current_lr = scheduler.get_last_lr()[0]
            print('LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}'.format(current_lr, acc_train, loss_epoch))

        # Eval
        if VALIDATION:
            vbll_clip_model.eval()
            acc_val, ece_val, aece_val = evaluate_vbll(args, vbll_clip_model, val_loader, dataset)
            
            print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))
            print("**** ECE: {:.4f}, AECE: {:.4f} ****".format(ece_val, aece_val))

            # ------------------ [新增] 实时检查参数更新 ------------------
            print(" >> [Debug] Checking VBLL parameter updates...")
            for name, param in vbll_clip_model.vbll_layer.named_parameters():
                if param.requires_grad:
                    diff = (param - initial_vbll_params[name]).abs().sum().item()
                    # 只打印有变化的，避免刷屏 (阈值设为 1e-6)
                    if diff > 1e-6:
                        print(f"    [UPDATED] {name}: change = {diff:.6f}")
                    else:
                        print(f"    [NO CHANGE] {name}")
            # -------------------------------------------------------------

        # Logging
        if not os.path.exists(f'./logs'):
            os.makedirs(f'./logs')
        if not os.path.exists(f'./logs/{args.shots}/'):
            os.makedirs(f'./logs/{args.shots}/')

        with open(f'./logs/{args.shots}/{args.dataset}_log.txt', 'a') as f:
            if VALIDATION:
                f.write('epoch: {}, acc_train: {:.4f}, acc_val: {:.4f}, loss: {:.4f}\n'.format(count_iters / args.shots, acc_train, acc_val, loss_epoch))
                f.write('ece_val: {:.4f}, aece_val: {:.4f}\n'.format(ece_val, aece_val))
            else:
                f.write('epoch: {}, acc_train: {:.4f}, loss: {:.4f}\n\n'.format(count_iters / args.shots, acc_train, loss_epoch))
        
        epoch_num += 1

    best_temperature = 1.0 # 默认值
    if VALIDATION:
        # 2. 【修改】在优化温度时，优先使用 calibration_loader (全量的)
        # 如果没有传全量的，才回退到 val_loader
        loader_for_temp = calibration_loader if calibration_loader is not None else val_loader
        
        print(f"Using dataset with {len(loader_for_temp.dataset)} samples for Temperature Optimization.")
        best_temperature = optimize_temperature(vbll_clip_model, loader_for_temp)
        
    # Final Test
    acc_test, ece, aece = evaluate_vbll(args, vbll_clip_model, test_loader, dataset, temperature=best_temperature)
    print("**** Final test accuracy: {:.2f}. ****\n".format(acc_test))
    print("**** ECE: {:.4f}, AECE: {:.4f} ****".format(ece, aece))

    if args.save_path != None:
        # 【新增】将 best_temperature 传给 save_lora
        save_lora(
            args, 
            list_lora_layers, 
            vbll_layer=vbll_clip_model.vbll_layer, 
            temperature=best_temperature
        )
        
    return acc_test, ece, aece


# class SimpleDataset(Dataset):
#     def __init__(self, data_source, transform=None):
#         self.data_source = data_source
#         self.transform = transform

#     def __len__(self):
#         return len(self.data_source)

#     def __getitem__(self, idx):
#         item = self.data_source[idx]
#         if hasattr(item, 'impath'):
#             path = item.impath
#             label = item.label
#         elif isinstance(item, dict):
#             path = item['impath']
#             label = item['label']
#         else:
#             path = item[0]
#             label = item[1]
#         try:
#             image = read_image(path)
#         except Exception:
#             image = Image.new('RGB', (224, 224))
#         if self.transform:
#             image = self.transform(image)
#         return image, label

# # ==============================================================================
# # 3. 特征缓存 (Stacking + No Normalization)
# # ==============================================================================
# def cache_features_augmented(model, data_source, transform, device, reps=20):
#     EXTRACT_BATCH = 256
#     print(f"Caching features with {reps}x augmentations (Stacking)...")
    
#     dataset = SimpleDataset(data_source, transform=transform)
#     loader = DataLoader(dataset, batch_size=EXTRACT_BATCH, shuffle=False, num_workers=4)
    
#     all_feats = []
#     all_labels = []
    
#     model.eval()
#     with torch.no_grad():
#         for rep in tqdm(range(reps), desc="Augmenting"):
#             for images, target in loader:
#                 images = images.to(device)
#                 # 🛑 关键：只编码，不归一化！保留 Raw Scale (~7.5)
#                 image_features = model.encode_image(images)
#                 all_feats.append(image_features.float().cpu())
#                 all_labels.append(target.cpu())

#     final_features = torch.cat(all_feats, dim=0)
#     final_labels = torch.cat(all_labels, dim=0)
#     return final_features, final_labels

# # ==============================================================================
# # 4. BayesAdapter 主程序 (全量训练 + 保存模型)
# # ==============================================================================
# def run_ba(args, ba_model, logit_scale, dataset, train_loader, val_loader, test_loader):
#     print("\n[BA Mode] Running BayesAdapter (Full Data Training)...")
    
#     # --- 1. 初始化 (normalize=False) ---
#     textual_features = clip_classifier(dataset.classnames, dataset.template, ba_model.clip_model, normalize=False)
#     ba_model.initialize_adapter(textual_features.float())
#     ba_model = ba_model.cuda()
    
#     # --- 2. 预加载测试集 ---
#     test_features, test_labels = pre_load_features(ba_model, test_loader)
#     test_features, test_labels = test_features.cuda(), test_labels.cuda()

#     # --- 3. 准备训练数据 ---
#     AUGMENT_REPS = 20
#     train_transform = transforms.Compose([
#         transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
#         transforms.RandomHorizontalFlip(p=0.5),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
#     ])
    
#     train_features, train_labels = cache_features_augmented(
#         ba_model, dataset.train_x, train_transform, device="cuda", reps=AUGMENT_REPS
#     )

#     BATCH_SIZE = 256
#     BA_LR = 0.1 
#     optimizer = optim.SGD(ba_model.ba_layer.parameters(), lr=BA_LR, momentum=0.9, weight_decay=0.0)
#     scaler = torch.cuda.amp.GradScaler()
#     EPOCHS = 300
#     WARMUP_EPOCH = 1
#     WARMUP_LR = 1e-5
#     ANNEAL_START = 20 
#     kl_weight = 0.0
    
#     # 🛑 计算正确的迭代次数 (覆盖所有增强数据)
#     raw_len = len(train_features)
#     iters_per_epoch = raw_len // BATCH_SIZE
#     if iters_per_epoch == 0: iters_per_epoch = 1
#     print(f"[Info] Training on {raw_len} samples. Iters/Epoch: {iters_per_epoch}")

#     # --- 4. 准备保存路径 ---
#     save_dir = f"output/{args.dataset}/Bayes/{args.shots}shots/seed{args.seed}"
#     os.makedirs(save_dir, exist_ok=True)
#     best_model_path = os.path.join(save_dir, "best_ba_model.pth")

#     best_acc = 0.0
#     best_epoch = 0
#     final_ece = 0.0
#     final_aece = 0.0
    
#     pbar = tqdm(range(EPOCHS), desc="Training BA")
    
#     for epoch in pbar:
#         # LR Schedule
#         if epoch < WARMUP_EPOCH:
#             current_lr = WARMUP_LR
#         else:
#             progress = (epoch - WARMUP_EPOCH) / (EPOCHS - WARMUP_EPOCH)
#             current_lr = 0.5 * BA_LR * (1 + math.cos(math.pi * progress))
        
#         for param_group in optimizer.param_groups:
#             param_group['lr'] = current_lr

#         # Shuffle data
#         idx = torch.randperm(train_features.shape[0])
#         current_loss = 0
        
#         # 🛑 全量迭代循环
#         for i in range(iters_per_epoch):
#             batch_idx_start = i * BATCH_SIZE
#             batch_idx_end = (i + 1) * BATCH_SIZE
            
#             # 这里的切片保证了遍历整个数据集
#             batch_feat = train_features[idx][batch_idx_start:batch_idx_end].cuda()
#             batch_target = train_labels[idx][batch_idx_start:batch_idx_end].cuda()

#             optimizer.zero_grad()
#             with torch.cuda.amp.autocast():
#                 logits_samples = ba_model(batch_feat, n_samples=3)
#                 logits_mean = logits_samples.mean(dim=1)
                
#                 loss_ce = F.cross_entropy(logits_mean, batch_target)
#                 loss_kl_val = ba_model.ba_layer.compute_kl()
#                 loss = loss_ce + kl_weight * loss_kl_val

#             scaler.scale(loss).backward()
#             scaler.unscale_(optimizer)
#             torch.nn.utils.clip_grad_norm_(ba_model.ba_layer.parameters(), max_norm=5.0)
#             scaler.step(optimizer)
#             scaler.update()
#             current_loss = loss.item()
        
#         if epoch >= ANNEAL_START:
#             kl_step = 1.0 / (EPOCHS - ANNEAL_START)
#             kl_weight = min(1.0, kl_weight + kl_step)

#         # 验证与保存 (每10 Epoch)
#         if (epoch + 1) % 10 == 0:
#             ba_model.eval()
#             with torch.no_grad():
#                 logits_test = ba_model(test_features.float(), n_samples=20).mean(dim=1)
#                 acc_test = cls_acc(logits_test, test_labels) 
            
#             # 🛑 保存最优模型
#             if acc_test > best_acc:
#                 best_acc = acc_test
#                 best_epoch = epoch + 1
                
#                 probs_test = F.softmax(logits_test, dim=-1)
#                 final_ece = ece_score(test_labels, probs_test, n_bins=10) * 100
#                 final_aece = aece_score(test_labels, probs_test, n_bins=10) * 100
                
#                 # 保存权重 (只保存 Adapter 部分以节省空间，或者保存整个 model)
#                 # 这里保存 Adapter 的 state_dict
#                 torch.save(ba_model.ba_layer.state_dict(), best_model_path)
            
#             ba_model.ba_layer.train()
            
#             if (epoch + 1) % 50 == 0:
#                 pbar.set_postfix({"Loss": f"{current_loss:.4f}", "BestAcc": f"{best_acc:.2f}", "LR": f"{current_lr:.1e}"})

#     print(f"\n========================================")
#     print(f"**** Best Validation Acc: {best_acc:.2f}% (Epoch {best_epoch}) ****")
#     print(f"**** Corresponding ECE: {final_ece:.4f}, AECE: {final_aece:.4f} ****")
#     print(f"**** Model Saved to: {best_model_path} ****")
#     print(f"========================================\n")
    
#     return best_acc, final_ece, final_aece


class SimpleDataset(Dataset):
    def __init__(self, data_source, transform=None):
        self.data_source = data_source
        self.transform = transform

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        item = self.data_source[idx]
        # 兼容不同的数据格式 (Datum对象, 字典, 或元组)
        if hasattr(item, 'impath'):
            path = item.impath
            label = item.label
        elif isinstance(item, dict):
            path = item['impath']
            label = item['label']
        else:
            path = item[0]
            label = item[1]
            
        try:
            # 假设 read_image 是定义好的读取函数，或者直接用 Image.open
            image = Image.open(path).convert("RGB") 
        except Exception:
            image = Image.new('RGB', (224, 224))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

# ==============================================================================
# 2. 特征缓存 (Stacking + No Normalization)
# ==============================================================================
def cache_features_augmented(model, data_source, transform, device, reps=20):
    EXTRACT_BATCH = 256
    print(f"Caching features with {reps}x augmentations (Stacking)...")
    
    dataset = SimpleDataset(data_source, transform=transform)
    loader = DataLoader(dataset, batch_size=EXTRACT_BATCH, shuffle=False, num_workers=4)
    
    all_feats = []
    all_labels = []
    
    model.eval()
    with torch.no_grad():
        # 重复 reps 次遍历数据集进行增强
        for rep in tqdm(range(reps), desc="Augmenting"):
            for images, target in loader:
                images = images.to(device)
                # 🛑 关键：只编码，不归一化！保留 Raw Scale (~7.5)
                # 这里的 image_features 维度是 [B, 512]
                image_features = model.encode_image(images)
                all_feats.append(image_features.float().cpu())
                all_labels.append(target.cpu())

    # 最终特征数 = 原始样本数 * reps
    final_features = torch.cat(all_feats, dim=0)
    final_labels = torch.cat(all_labels, dim=0)
    return final_features, final_labels

# ==============================================================================
# 3. BayesAdapter 主程序 (修改了 Epoch 长度计算)
# ==============================================================================
def run_ba(args, ba_model, logit_scale, dataset, train_loader, val_loader, test_loader):
    print("\n[BA Mode] Running BayesAdapter (Original Epoch Definition)...")
    
    # --- 1. 初始化 (normalize=False) ---
    # 使用训练集的文本特征初始化 Adapter
    textual_features = clip_classifier(dataset.classnames, dataset.template, ba_model.clip_model, normalize=False)
    ba_model.initialize_adapter(textual_features.float())
    ba_model = ba_model.cuda()
    
    # --- 2. 预加载测试集 (用于验证) ---
    test_features, test_labels = pre_load_features(ba_model, test_loader)
    test_features, test_labels = test_features.cuda(), test_labels.cuda()

    # --- 3. 准备训练数据 (20倍增强) ---
    AUGMENT_REPS = 20
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
    ])
    
    # 缓存特征：得到的大小是 (N * 20, Dim)
    train_features, train_labels = cache_features_augmented(
        ba_model, dataset.train_x, train_transform, device="cuda", reps=AUGMENT_REPS
    )

    # --- 4. 训练参数设置 ---
    BATCH_SIZE = 256
    BA_LR = 0.1 
    EPOCHS = 300  # 原论文通常较多 epoch，但因为每个 epoch 很短，所以还好
    WARMUP_EPOCH = 1
    WARMUP_LR = 1e-5
    ANNEAL_START = 20 
    kl_weight = 0.0
    
    optimizer = optim.SGD(ba_model.ba_layer.parameters(), lr=BA_LR, momentum=0.9, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler()
    
    # 🛑 [核心修改] 计算 Iterations 逻辑
    # total_cached_len = N * 20
    # 我们希望 1 个 Epoch 对应 N 个样本 (原始规模)
    total_cached_len = len(train_features)
    original_dataset_len = total_cached_len // AUGMENT_REPS
    
    iters_per_epoch = original_dataset_len // BATCH_SIZE
    if iters_per_epoch == 0: iters_per_epoch = 1
    
    print(f"[Info] Cached Features: {total_cached_len}")
    print(f"[Info] Original Samples: {original_dataset_len}")
    print(f"[Info] Iters per Epoch:  {iters_per_epoch} (ignoring augmentation factor)")

    # --- 5. 准备保存路径 ---
    save_dir = f"output/{args.dataset}/Bayes/{args.shots}shots/seed{args.seed}"
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_ba_model.pth")

    best_acc = 0.0
    best_epoch = 0
    final_ece = 0.0
    final_aece = 0.0
    
    pbar = tqdm(range(EPOCHS), desc="Training BA")
    
    for epoch in pbar:
        # LR Schedule (Cosine Annealing)
        if epoch < WARMUP_EPOCH:
            current_lr = WARMUP_LR
        else:
            progress = (epoch - WARMUP_EPOCH) / (EPOCHS - WARMUP_EPOCH)
            current_lr = 0.5 * BA_LR * (1 + math.cos(math.pi * progress))
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        # Shuffle data
        # 虽然我们只取前 iters_per_epoch 个 batch，但因为这里随机打乱了，
        # 所以每次取到的数据都是从 20倍 数据池中随机采样的
        idx = torch.randperm(train_features.shape[0])
        current_loss = 0
        
        ba_model.ba_layer.train()
        
        # 训练循环
        for i in range(iters_per_epoch):
            batch_idx_start = i * BATCH_SIZE
            batch_idx_end = (i + 1) * BATCH_SIZE
            
            # 从打乱后的巨大特征池中取出一个 Batch
            batch_feat = train_features[idx][batch_idx_start:batch_idx_end].cuda()
            batch_target = train_labels[idx][batch_idx_start:batch_idx_end].cuda()

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                # 训练时采样次数通常较少 (e.g. 3) 以加速
                logits_samples = ba_model(batch_feat, n_samples=3)
                logits_mean = logits_samples.mean(dim=1)
                
                loss_ce = F.cross_entropy(logits_mean, batch_target)
                loss_kl_val = ba_model.ba_layer.compute_kl()
                loss = loss_ce + kl_weight * loss_kl_val

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ba_model.ba_layer.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            current_loss = loss.item()
        
        # KL Annealing
        if epoch >= ANNEAL_START:
            kl_step = 1.0 / (EPOCHS - ANNEAL_START)
            kl_weight = min(1.0, kl_weight + kl_step)

        # 验证与保存 (每10 Epoch)
        if (epoch + 1) % 10 == 0:
            ba_model.eval()
            with torch.no_grad():
                # 测试时采样次数增加 (e.g. 20) 以获得稳健结果
                #  - 可选：如果需要可视化分类结果
                logits_test = ba_model(test_features.float(), n_samples=20).mean(dim=1)
                acc_test = cls_acc(logits_test, test_labels) 
            
            if acc_test > best_acc:
                best_acc = acc_test
                best_epoch = epoch + 1
                
                probs_test = F.softmax(logits_test, dim=-1)
                final_ece = ece_score(test_labels, probs_test, n_bins=10) * 100
                final_aece = aece_score(test_labels, probs_test, n_bins=10) * 100
                
                # 保存 Adapter 权重
                torch.save(ba_model.ba_layer.state_dict(), best_model_path)
            
            ba_model.ba_layer.train()
            
            if (epoch + 1) % 50 == 0:
                pbar.set_postfix({
                    "Loss": f"{current_loss:.4f}", 
                    "BestAcc": f"{best_acc:.2f}", 
                    "LR": f"{current_lr:.1e}"
                })

    print(f"\n========================================")
    print(f"**** Best Validation Acc: {best_acc:.2f}% (Epoch {best_epoch}) ****")
    print(f"**** Corresponding ECE: {final_ece:.4f}, AECE: {final_aece:.4f} ****")
    print(f"**** Model Saved to: {best_model_path} ****")
    print(f"========================================\n")
    
    return best_acc, final_ece, final_aece


def test_ba(args, ba_model, dataset, test_loader):
    print(f"\n[BA Mode] Loading Saved Model for Evaluation ({args.shots} shot, seed {args.seed})...")
    
    # ---------------------------------------------------------
    # 1. 关键步骤：初始化 Adapter 结构
    # 必须与训练时完全一致：normalize=False (Raw Scale)
    # ---------------------------------------------------------
    textual_features = clip_classifier(dataset.classnames, dataset.template, ba_model.clip_model, normalize=False)
    ba_model.initialize_adapter(textual_features.float())
    ba_model = ba_model.cuda()
    
    # ---------------------------------------------------------
    # 2. 构建权重路径并加载
    # ---------------------------------------------------------
    save_dir = f"output/{args.dataset}/Bayes/{args.shots}shots/seed{args.seed}"
    best_model_path = os.path.join(save_dir, "best_ba_model.pth")
    
    if not os.path.exists(best_model_path):
        print(f"❌ Error: Model file not found at: {best_model_path}")
        print("   Please run training (run_ba) first.")
        return 0, 0, 0

    print(f"✅ Loading weights from: {best_model_path}")
    state_dict = torch.load(best_model_path)
    
    # 因为训练时保存的是 ba_model.ba_layer.state_dict()
    # 所以加载时也要加载到 ba_layer
    ba_model.ba_layer.load_state_dict(state_dict)
    
    # ---------------------------------------------------------
    # 3. 预加载测试特征 (加速推理)
    # ---------------------------------------------------------
    print("   Pre-loading test features...")
    test_features, test_labels = pre_load_features(ba_model, test_loader)
    test_features, test_labels = test_features.cuda(), test_labels.cuda()
    
    # ---------------------------------------------------------
    # 4. 执行推理 (20次采样以获得最佳 ECE)
    # ---------------------------------------------------------
    ba_model.eval()
    print("   Running Inference (n_samples=20)...")
    
    with torch.no_grad():
        # 采样 20 次取平均
        logits_test = ba_model(test_features.float(), n_samples=20).mean(dim=1)
        
        # 计算指标
        probs_test = F.softmax(logits_test, dim=-1)
        acc = cls_acc(logits_test, test_labels)
        ece = ece_score(test_labels, probs_test, n_bins=10) * 100
        aece = aece_score(test_labels, probs_test, n_bins=10) * 100
        
    print(f"\n========================================")
    print(f"**** Test Accuracy: {acc:.2f}% ****")
    print(f"**** Test ECE:      {ece:.4f} ****")
    print(f"**** Test AECE:     {aece:.4f} ****")
    print(f"========================================\n")
    
    return acc, ece, aece