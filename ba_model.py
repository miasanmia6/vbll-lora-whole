import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# ==============================================================================
# 1. 文本编码器辅助函数
# ==============================================================================
class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

# ==============================================================================
# 2. AdapterMethod
# ==============================================================================
class AdapterMethod(nn.Module):
    def __init__(self, clip_model, base_text_features):
        super().__init__()
        self.device = clip_model.dtype
        self.logit_scale = clip_model.logit_scale
        
        self.initialization = "GAUSSIAN_PER_CLASS"
        self.apply_constraint = "KL"
        self.distance = "KL" 
        
        self.register_buffer("base_text_features", base_text_features)
        self.alpha_constraint = torch.zeros((base_text_features.shape[0])).to(self.device)
        self.base_text_features = base_text_features
        self.augmentations = True  
        self.epochs_aumentation = 20  
        self.kl_weight = 0 
        self.anneal_start_epoch = 20  
        self.total_epochs = 300  
        self.anneal_rate = 1.0 / (self.total_epochs - self.anneal_start_epoch)  

        self.init_gaussian_per_class()

    def init_gaussian_per_class(self):
        n_classes, feat_dim = self.base_text_features.shape
        self.variational_mu = nn.Parameter(self.base_text_features.clone())
        self.variational_log_sigma = nn.Parameter(torch.full((n_classes, feat_dim), math.log(0.01)))
        self.register_buffer("prior_mu", self.base_text_features.clone())
        self.register_buffer("prior_sigma", torch.full((n_classes, feat_dim), 0.01))

    def kl_divergence(self):
        posterior_sigma = torch.exp(self.variational_log_sigma) + 1e-8
        prior_sigma = self.prior_sigma.to(self.variational_mu.device) + 1e-8
        prior_mu = self.prior_mu.to(self.variational_mu.device)

        kl_per_dim = (
                (posterior_sigma ** 2 + (self.variational_mu - prior_mu) ** 2) / (2 * prior_sigma ** 2)
                - 0.5
                - torch.log(posterior_sigma) + torch.log(prior_sigma)
        )
        kl = kl_per_dim.sum()
        return torch.clamp(kl, max=1e4)

    def forward(self, n_samples=1):
        if "GAUSSIAN_PER_CLASS" in self.initialization:
            epsilon = torch.randn((n_samples, *self.variational_log_sigma.shape), device=self.variational_mu.device)
            sigma = torch.exp(self.variational_log_sigma)
            return self.variational_mu.unsqueeze(0) + epsilon * sigma.unsqueeze(0)
        else:
            return self.prototypes.unsqueeze(0).expand(n_samples, -1, -1)
            
    @property
    def ba_layer(self):
        return self
        
    def compute_kl(self):
        return self.kl_divergence()

# ==============================================================================
# 3. BayesAdapter_CLIP (修复 forward_bays 精度问题)
# ==============================================================================
class BayesAdapter_CLIP(nn.Module):
    def __init__(self, clip_model, num_classes):
        super().__init__()
        self.clip_model = clip_model
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype  
        self.num_classes = num_classes
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.adapter = None 

    def initialize_adapter(self, text_features):
        base_text_features = text_features.t() 
        self.adapter = AdapterMethod(self.clip_model, base_text_features)
        device = self.clip_model.visual.conv1.weight.device
        self.adapter.to(device)

    def encode_image(self, image):
        try:
            return self.image_encoder(image.type(self.dtype))
        except:
            return self.image_encoder(image.float())

    def forward(self, image, n_samples=1):
        if image.dim() == 4:
            image_features = self.encode_image(image)
        else:
            image_features = image
        return self.forward_bays(image_features, n_samples)

    def forward_bays(self, features, n_samples=3):
        prototypes = self.adapter(n_samples=n_samples) 

        image_features_norm = features / features.norm(dim=-1, keepdim=True)
        prototypes_norm = (prototypes / prototypes.norm(dim=-1, keepdim=True)).to(image_features_norm.device)
        
        # 🛑 [修复] 强制类型对齐：将图像特征转为 Prototypes 的类型 (Float32)
        # 这解决了 "expected scalar type Float but found Half" 错误
        image_features_norm = image_features_norm.to(dtype=prototypes_norm.dtype)

        logit_scale = self.logit_scale.exp().to(image_features_norm.device)
        # 确保 logit_scale 也是 Float32
        logit_scale = logit_scale.to(dtype=prototypes_norm.dtype)
        
        all_logits = torch.einsum('bd,scd->bsc', image_features_norm, prototypes_norm) * logit_scale
        return all_logits 
    
    @property
    def ba_layer(self):
        return self.adapter