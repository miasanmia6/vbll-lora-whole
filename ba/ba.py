import torch
import torch.nn as nn
import math

class BayesAdapterLayer(nn.Module):
    def __init__(self, base_text_features):
        super().__init__()
        # base_text_features 大小: [n_classes, feat_dim]
        self.register_buffer("prior_mu", base_text_features.clone())
        self.register_buffer("prior_sigma", torch.full_like(base_text_features, 0.01))
        
        # 变分参数 (可学习)
        self.variational_mu = nn.Parameter(base_text_features.clone())
        self.variational_log_sigma = nn.Parameter(torch.full_like(base_text_features, math.log(0.01)))

    def kl_divergence(self):
        """计算当前后验分布 q 与 CLIP 先验 p 之间的 KL 散度"""
        posterior_sigma = torch.exp(self.variational_log_sigma) + 1e-8
        prior_sigma = self.prior_sigma + 1e-8
        
        kl_per_dim = (
            (posterior_sigma**2 + (self.variational_mu - self.prior_mu)**2) / (2 * prior_sigma**2)
            - 0.5 - torch.log(posterior_sigma) + torch.log(prior_sigma)
        )
        return kl_per_dim.sum()

    def forward(self, n_samples=1):
        """重参数化采样"""
        sigma = torch.exp(self.variational_log_sigma)
        epsilon = torch.randn((n_samples, *self.variational_mu.shape), device=self.variational_mu.device)
        # 返回: [n_samples, n_classes, feat_dim]
        return self.variational_mu.unsqueeze(0) + epsilon * sigma.unsqueeze(0)