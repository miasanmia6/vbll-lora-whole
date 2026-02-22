from tqdm import tqdm
import torch
import clip

def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = float(correct[: topk].reshape(-1).float().sum(0, keepdim=True).cpu().numpy())
    acc = 100 * acc / target.shape[0]
    
    return acc

# 原函数
def clip_classifier_vbll(classnames, template, clip_model):
    with torch.no_grad():
        clip_weights = []
        for classname in classnames:
            # Tokenize the prompts
            classname = classname.replace('_', ' ')
            texts = [t.format(classname) for t in template]
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            clip_weights.append(class_embedding)
        clip_weights = torch.stack(clip_weights, dim=1).cuda()
        
    return clip_weights

def clip_classifier(classnames, template, clip_model, normalize=True): # 👈 增加参数
    with torch.no_grad():
        clip_weights = []
        for classname in classnames:
            texts = [t.format(classname) for t in template]
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts) 
            
            # 🛑 关键修改：根据参数决定是否归一化
            if normalize:
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            
            class_embedding = class_embeddings.mean(dim=0)
            
            if normalize:
                class_embedding /= class_embedding.norm()
            
            clip_weights.append(class_embedding)
            
        clip_weights = torch.stack(clip_weights, dim=1).cuda()
    return clip_weights


def pre_load_features(clip_model, loader):
    features, labels = [], []
    with torch.no_grad():
        for i, (images, target) in enumerate(tqdm(loader)):
            images, target = images.cuda(), target.cuda()
            image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            features.append(image_features.cpu())
            labels.append(target.cpu())
        features, labels = torch.cat(features), torch.cat(labels)
    
    return features, labels

def optimize_temperature(model, val_loader):
    """
    在验证集上寻找最优的 Temperature 系数。
    """
    print("\n[Auto-Calibration] Optimizing temperature on validation set...")
    
    # 1. 收集验证集所有的 Logits 和 Labels
    model.eval()
    logits_list = []
    labels_list = []
    
    # 临时把温度设为 1.0 来获取原始 logits
    original_temp_param = None
    if hasattr(model.vbll_layer, 'log_temperature'):
        original_temp_param = model.vbll_layer.log_temperature.data.clone()
        model.vbll_layer.log_temperature.data.fill_(0.0) # exp(0)=1
    
    logit_scale = model.clip_model.logit_scale.exp().item()

    with torch.no_grad():
        for images, target in val_loader:
            images = images.cuda()
            target = target.cuda()
            
            # 获取图像特征
            with torch.cuda.amp.autocast():
                image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # 获取 VBLL 采样的 Logits (不进行 softmax，不进行 T 缩放)
            # 这里我们需要调用 VBLL 内部能返回 logits 的方法
            # 假设您有一个方法返回 raw logits，或者直接用 logit_predictive 采样
            # 为了简单，我们直接用 logit_predictive 采一次均值，或者采样多次
            
            # 注意：为了优化 T，我们需要的是缩放前的 Logits
            # 这里简化处理：取 10 次采样的平均 Logit 作为代表 (或者直接用 mean)
            raw_logits_dist = model.vbll_layer.logit_predictive((logit_scale * image_features).float())
            # 取分布的均值作为优化目标通常足够了，或者采样
            val_logits = raw_logits_dist.mean # [Batch, Classes]
            
            logits_list.append(val_logits)
            labels_list.append(target)

    logits = torch.cat(logits_list).cuda()
    labels = torch.cat(labels_list).cuda()

    # 2. 定义温度参数和优化器
    # 初始化 log_temperature
    log_temperature = torch.nn.Parameter(torch.zeros(1).cuda(), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.01, max_iter=50)
    
    # 3. 定义 NLL Loss 目标函数
    nll_criterion = torch.nn.CrossEntropyLoss()

    def eval_fn():
        optimizer.zero_grad()
        # 应用温度缩放: logits / exp(log_t)
        T = log_temperature.exp()
        loss = nll_criterion(logits / T, labels)
        loss.backward()
        return loss

    # 4. 开始优化
    optimizer.step(eval_fn)

    # 5. 获取结果
    optimal_T = log_temperature.exp().item()
    print(f"[Auto-Calibration] Optimal Temperature found: {optimal_T:.4f}")
    
    # 恢复或设置模型参数
    if hasattr(model.vbll_layer, 'log_temperature'):
        model.vbll_layer.log_temperature.data.fill_(np.log(optimal_T))
        print(f"[Auto-Calibration] Model parameter updated.")
    
    return optimal_T

