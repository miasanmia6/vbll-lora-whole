import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import numpy as np
import clip
from torchmetrics.classification import CalibrationError

def compute_soft_ece(logits, labels, n_bins=15, device=None):
    """
    可微的软分箱 ECE：使用三角（linear）核软分配样本到 bin。
    logits: [N, C], labels: [N]
    返回: ece (标量张量，requires_grad=True 若 logits 与可训练参数有关)
    """
    device = logits.device if device is None else device
    probs = F.softmax(logits, dim=1)
    confidences, preds = probs.max(dim=1)            # confidences 可对 logits 传梯度
    accuracies = preds.eq(labels).float()

    N = logits.shape[0]
    bin_centers = torch.linspace(0.0, 1.0, n_bins, device=device)  # 符号中心
    width = 1.0 / n_bins

    # distances: [N, n_bins]
    d = torch.abs(confidences.unsqueeze(1) - bin_centers.unsqueeze(0))
    # triangular kernel weights in [0,1], 可微（piecewise linear）
    weights = torch.clamp(1.0 - d / width, min=0.0)

    prop = weights.sum(dim=0) / (N + 1e-12)                       # [n_bins]
    avg_conf = (weights * confidences.unsqueeze(1)).sum(dim=0) / (weights.sum(dim=0) + 1e-12)
    avg_acc = (weights * accuracies.unsqueeze(1)).sum(dim=0) / (weights.sum(dim=0) + 1e-12)

    gaps = torch.abs(avg_conf - avg_acc)                          # [n_bins]
    ece = (prop * gaps).sum()
    return ece

def compute_adaptive_ece(logits, labels, n_bins=15):
    """
    使用 PyTorch 计算 ECE 和 AECE，支持反向传播。
    
    参数:
        logits (torch.Tensor): 模型的原始输出 (未经过 softmax)，形状为 [N, num_classes]。
        labels (torch.Tensor): 真实标签，形状为 [N]。
        n_bins (int): 分箱数量。

    返回:
        ece (torch.Tensor): 期望校准误差 (可反向传播)。
        aece (torch.Tensor): 自适应期望校准误差 (可反向传播)。
    """
    # 确保 logits 和 labels 在同一设备上
    device = logits.device
    labels = labels.to(device)

    # 1. 计算置信度和预测类别
    probs = F.softmax(logits, dim=1)
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels)
    
    total_samples = len(labels)
    if total_samples == 0:
        return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

    # 2. 计算 ECE (等间隔分箱)
    ece = torch.tensor(0.0, device=device)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=device)
    
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        prop_in_bin = in_bin.float().mean() # 当前 bin 的样本比例
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    # 3. 计算 AECE (等样本数分箱)
    aece = torch.tensor(0.0, device=device)
    
    # 按置信度排序
    sorted_conf, sorted_indices = torch.sort(confidences)
    sorted_accs = accuracies[sorted_indices]
    
    # 计算每个 bin 的大小
    bin_size = total_samples // n_bins
    
    for i in range(n_bins):
        start_idx = i * bin_size
        # 最后一个 bin 包含所有剩余样本
        end_idx = (i + 1) * bin_size if i < n_bins - 1 else total_samples
        
        if start_idx < end_idx:
            bin_accuracies = sorted_accs[start_idx:end_idx]
            bin_confidences = sorted_conf[start_idx:end_idx]
            
            accuracy_in_bin = bin_accuracies.float().mean()
            avg_confidence_in_bin = bin_confidences.mean()
            
            # AECE 是所有 bin 的 gap 的简单平均值
            aece += torch.abs(avg_confidence_in_bin - accuracy_in_bin)
            
    aece /= n_bins

    return ece, aece

# def compute_adaptive_ece_with_backward(confidences, predictions, labels, n_bins=10):
#     """
#     同时计算自适应分箱(AECE)和传统分箱(ECE)
#     AECE: 等样本数分箱
#     ECE: 等置信度间隔分箱
#     返回: (ece, aece, overall_acc)
#     """
#     import numpy as np

#     # 转换为numpy数组
#     confidences = confidences.detach().cpu().numpy()
#     predictions = predictions.detach().cpu().numpy()
#     labels = labels.detach().cpu().numpy()

#     # 计算整体准确率
#     overall_acc = np.mean(predictions == labels)
#     overall_conf = np.mean(confidences)

#     # 1. 自适应分箱 (AECE) - 等样本数分箱
#     sorted_indices = np.argsort(confidences)
#     conf_sorted = confidences[sorted_indices]
#     pred_sorted = predictions[sorted_indices]
#     label_sorted = labels[sorted_indices]

#     total = len(conf_sorted)
#     bin_size = total // n_bins
#     ece = 0.0
#     aece_stats = []

#     for i in range(n_bins):
#         start = i * bin_size
#         end = total if i == n_bins - 1 else (i + 1) * bin_size
#         if end <= start:
#             continue

#         bin_conf = conf_sorted[start:end]
#         bin_pred = pred_sorted[start:end]
#         bin_label = label_sorted[start:end]

#         acc = np.mean(bin_pred == bin_label)
#         conf = np.mean(bin_conf)
#         gap = abs(acc - conf)
#         ece += gap * len(bin_conf) / total  # ECE计算

#         aece_stats.append([i + 1, len(bin_conf), acc, conf, gap])

#     aece = np.mean([x[-1] for x in aece_stats])  # AECE计算

#     # 添加整体统计到AECE
#     aece_stats.append([0, total, overall_acc, overall_conf, abs(overall_acc - overall_conf)])

#     # 2. 传统分箱 (ECE) - 等置信度间隔分箱
#     ece_stats = []
#     bin_edges = np.linspace(0, 1, n_bins + 1)
#     total_ece = 0.0

#     for i in range(n_bins):
#         low, high = bin_edges[i], bin_edges[i + 1]
#         in_bin = (confidences >= low) & (confidences < high)
#         # 处理最后一个区间包含1.0
#         if i == n_bins - 1:
#             in_bin = (confidences >= low) & (confidences <= high)

#         if not np.any(in_bin):
#             continue

#         bin_conf = confidences[in_bin]
#         # bin_pred = predictions[in_bin]
#         bin_pred = np.array(F.one_hot(torch.tensor(predictions), num_classes=confidences.shape[1])[in_bin].tolist())
#         # bin_label = labels[in_bin]
#         bin_label = np.array(F.one_hot(torch.tensor(labels), num_classes=confidences.shape[1])[in_bin].tolist())

#         acc = np.mean(bin_pred == bin_label)
#         conf = np.mean(bin_conf)
#         gap = abs(acc - conf)
#         total_ece += gap * len(bin_conf) / total  # ECE计算

#         ece_stats.append([i + 1, len(bin_conf), low, high, acc, conf, gap])

#     # 添加整体统计到ECE
#     ece_stats.append([0, total, 0.0, 1.0, overall_acc, overall_conf, abs(overall_acc - overall_conf)])

#     return ece, aece

# 定义温度缩放模型和校准函数
# ------------------------------------
class ModelWithTemperature(nn.Module):
    """
    一个包装器模型，它包含原始模型和一个可学习的温度参数 T。
    """
    def __init__(self, model: nn.Module):
        super(ModelWithTemperature, self).__init__()
        self.model = model
        # nn.Parameter 使其可以被 PyTorch 的优化器更新。
        self.temperature = nn.Parameter(torch.ones(1) * 0.8, requires_grad=True)

    def forward(self, x):
        """
        前向传播，首先获取原始模型的 logits，然后用温度进行缩放。
        """
        logits = self.model(x)
        return self.temperature_scale(logits)

    def temperature_scale(self, logits):
        """
        使用温度 T 对 logits 进行缩放。
        T 的值被限制在一个很小的正数以上，以防止除以零或负数。
        """
        self.temperature.data.clamp_(min=1e-6)
        # softmax_logits = F.softmax(logits / self.temperature, dim=-1)
        scaled_logits = logits / self.temperature
        # softmax_logits = F.softmax(softmax_logits, dim=-1)
        return scaled_logits

    def calibrate(self, val_loader, learning_rate=0.01, max_iter=100):
        """
        在验证集上校准温度 T。
        这个过程只优化温度参数 T，而原始模型的权重保持不变。
        """
        # 将原始模型设置为评估模式，冻结其参数
        self.model.eval()
        
        # 定义一个只优化温度参数的优化器
        optimizer = optim.LBFGS([self.temperature], lr=learning_rate, max_iter=max_iter)
        
        # 定义损失函数
        criterion = nn.CrossEntropyLoss()
        
        # 从验证集获取所有的 logits 和标签
        with torch.no_grad():
            all_logits = []
            all_labels = []
            for inputs, labels in val_loader:
                all_logits.append(self.model(inputs))
                all_labels.append(labels)
            all_logits = torch.cat(all_logits)
            all_labels = torch.cat(all_labels)

        def eval_loss():
            """
            LBFGS 优化器需要一个闭包函数来重新评估损失。
            """
            optimizer.zero_grad()
            # 计算缩放后的 logits 的损失
            loss = criterion(self.temperature_scale(all_logits), all_labels)
            loss.backward()
            return loss

        print(f"开始校准温度 T，初始 T = {self.temperature.item():.4f}")
        optimizer.step(eval_loss)
        print(f"校准完成，最佳温度 T = {self.temperature.item():.4f}")
        return self

class ModelWithTemperature_VBLL(ModelWithTemperature):
    # def calibrate(self, val_loader, learning_rate=0.1, max_iter=1000, dataset=None):
    #     """
    #     在验证集上校准温度 T。
    #     这个过程只优化温度参数 T，而原始模型的权重保持不变。
    #     """
    #     # 将原始模型设置为评估模式，冻结其参数
    #     self.model.eval()
        
    #     # 定义一个只优化温度参数的优化器
    #     optimizer = optim.LBFGS([self.temperature], lr=learning_rate, max_iter=max_iter)
        
    #     # 定义损失函数
    #     # criterion = nn.CrossEntropyLoss()
    #     criterion = compute_adaptive_ece
        
    #     all_logits = []
    #     all_labels = []
    #     with torch.no_grad():
    #         template = dataset.template[0]
    #         texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
    #         with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
    #             texts = clip.tokenize(texts).cuda()
    #             class_embeddings = self.model.encode_text(texts)
    #         text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
            
    #     with torch.no_grad():
    #         for i, (images, target) in enumerate(val_loader):
    #             images, target = images.cuda(), target.cuda()
    #             with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
    #                 image_features = self.model.encode_image(images)
    #             image_features = image_features/image_features.norm(dim=-1, keepdim=True)
    #             cosine_similarity = image_features @ text_features.t()
    #             all_logits.append(cosine_similarity)
    #             all_labels.append(target)
    #     all_logits = torch.cat(all_logits, dim=0).cuda()
    #     all_labels = torch.cat(all_labels, dim=0).cuda()
        
    #     def eval_loss():
    #         """
    #         LBFGS 优化器需要一个闭包函数来重新评估损失。
    #         """
    #         optimizer.zero_grad()
    #         # 计算缩放后的 logits 的损失
    #         # loss = criterion(self.temperature_scale(all_logits), all_labels)
            
    #         # loss.backward()
    #         # return loss
            
    #         # 使用ece作为损失函数
    #         # _, predictions = torch.max(self.temperature_scale(all_logits), 1)
            
    #         scaled_logits = self.temperature_scale(all_logits)
    #         ece_loss, aece_loss = criterion(scaled_logits, all_labels, n_bins=10)

    #         ece_loss.backward()
    #         return ece_loss
            

    #     print(f"开始校准温度 T，初始 T = {self.temperature.item():.4f}")
    #     optimizer.step(eval_loss)
    #     print(f"校准完成，最佳温度 T = {self.temperature.item():.4f}")
    #     return self
    
    def calibrate(self, val_loader, learning_rate=0.01, max_iter=200, dataset=None):
        """
        使用 Adam 优化器在验证集上校准温度 T。
        这个过程只优化温度参数 T，而原始模型的权重保持不变。
        """
        self.model.eval()
        
        # 使用 Adam 优化器，只优化温度参数
        optimizer = optim.Adam([self.temperature], lr=learning_rate)
        
        # criterion = compute_adaptive_ece
        
        
        # 预先计算所有 logits 和 labels，避免在循环中重复计算
        all_logits = []
        all_labels = []
        with torch.no_grad():
            template = dataset.template[0]
            texts = [template.format(classname.replace('_', ' ')) for classname in dataset.classnames]
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                texts = clip.tokenize(texts).cuda()
                class_embeddings = self.model.encode_text(texts)
            text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
            
            for i, (images, target) in enumerate(val_loader):
                images, target = images.cuda(), target.cuda()
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    image_features = self.model.encode_image(images)
                image_features = image_features/image_features.norm(dim=-1, keepdim=True)
                cosine_similarity = image_features @ text_features.t()
                all_logits.append(cosine_similarity)
                all_labels.append(target)
        
        all_logits = torch.cat(all_logits, dim=0).cuda()
        all_labels = torch.cat(all_labels, dim=0).cuda()

        criterion = compute_soft_ece
        print(f"开始校准温度 T，初始 T = {self.temperature.item():.4f}")

        for i in range(max_iter):
            optimizer.zero_grad()
            
            scaled_logits = self.temperature_scale(all_logits)
            
            # 使用 ECE 或 AECE 作为损失函数
            # ece_loss, aece_loss = criterion(scaled_logits, all_labels, n_bins=15)
            ece_loss = criterion(scaled_logits, all_labels, n_bins=10, device=all_logits.device)
            
            # 选择其中一个作为最终的损失值进行优化
            loss = ece_loss # 或者 loss = aece_loss
            
            loss.backward()
            optimizer.step()

            if (i + 1) % 50 == 0:
                print(f"迭代 {i+1}/{max_iter}, Loss: {loss.item():.6f}, T: {self.temperature.item():.4f}")

        print(f"校准完成，最佳温度 T = {self.temperature.item():.4f}")
        return self
        
    
    def encode_text(self, texts):
        return self.model.encode_text(texts)

    def encode_image(self, images):
        return self.model.encode_image(images)
    
    def get_temperature(self):
        return self.temperature.item()