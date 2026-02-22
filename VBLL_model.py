import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from collections.abc import Callable
import abc
import warnings
from typing import Optional, Union

def ece_with_uncertainty(variance, logits, targets, n_bins=15, norm='l1'):
    """
    计算 ECE，支持不确定性（方差）、logits 和 targets 输入
    Args:
        variance: (N,) 预测方差张量
        logits: (N,) 或 (N, C) 预测 logits 张量
        targets: (N,) 真实标签张量（0/1）
        n_bins: 分箱数
        norm: 'l1' 或 'l2'，误差范数
    Returns:
        ece: 标量，Expected Calibration Error
    """
    # 计算概率
    if logits.dim() == 2:
        probs = torch.softmax(logits, dim=1)
        # confidences, predictions = probs.max(dim=1)
    else:
        probs = torch.sigmoid(logits)
        # confidences = probs
        predictions = (probs >= 0.5).long()

    targets = targets.long()
    # confidences = confidences.detach().cpu()
    confidences = 1. / variance.detach().cpu()
    confidences = (confidences - confidences.min()) / (confidences.max() - confidences.min() + 1e-8)
    predictions = predictions.detach().cpu()
    targets = targets.detach().cpu()
    variance = variance.detach().cpu()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)
    total = len(confidences)

    for i in range(n_bins):
        # 当前 bin 的区间
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        # 选出属于该 bin 的样本
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            # bin 内平均置信度
            avg_conf = confidences[in_bin].mean()
            # bin 内准确率
            avg_acc = (predictions[in_bin] == targets[in_bin]).float().mean()
            # bin 内平均方差（可选：用于分析或可视化）
            avg_var = variance[in_bin].mean()
            # 误差
            if norm == 'l2':
                error = (avg_conf - avg_acc) ** 2
            else:
                error = torch.abs(avg_conf - avg_acc)
            ece += prop_in_bin * error

    return ece.item()

# Credit to https://github.com/brentyi/fannypack/blob/2888aa5d969824ac1e1a528264674ece3f4703f9/fannypack/utils/_math.py
def cholesky_inverse(u: torch.Tensor, upper: bool = False) -> torch.Tensor:
    """Alternative to `torch.cholesky_inverse()`, with support for batch dimensions.

    Relevant issue tracker: https://github.com/pytorch/pytorch/issues/7500

    Args:
        u (torch.Tensor): Triangular Cholesky factor. Shape should be `(*, N, N)`.
        upper (bool, optional): Whether to consider the Cholesky factor as a lower or
            upper triangular matrix.

    Returns:
        torch.Tensor:
    """
    if u.dim() == 2 and not u.requires_grad:
        return torch.cholesky_inverse(u, upper=upper)
    return torch.cholesky_solve(torch.eye(u.size(-1)).expand(u.size()), u, upper=upper)

# Credit to https://github.com/brentyi/fannypack/blob/2888aa5d969824ac1e1a528264674ece3f4703f9/fannypack/utils/_math.py
def cholupdate(
    L: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[Union[torch.Tensor, float]] = None,
) -> torch.Tensor:
    """Batched rank-1 Cholesky update.

    Computes the Cholesky decomposition of `RR^T + weight * xx^T`.

    Args:
        L (torch.Tensor): Lower triangular Cholesky decomposition of a PSD matrix. Shape
            should be `(*, matrix_dim, matrix_dim)`.
        x (torch.Tensor): Rank-1 update vector. Shape should be `(*, matrix_dim)`.
        weight (torch.Tensor or float, optional): Set to -1 for "downdate". Shape must
            be broadcastable with `(*, matrix_dim)`.

    Returns:
        torch.Tensor: New L matrix. Same shape as L.
    """
    # Expected shapes: (*, dim, dim) and (*, dim)
    batch_dims = L.shape[:-2]
    matrix_dim = x.shape[-1]
    assert x.shape[:-1] == batch_dims
    assert matrix_dim == L.shape[-1] == L.shape[-2]

    # Flatten batch dimensions, and clone for tensors we need to mutate
    L = L.reshape((-1, matrix_dim, matrix_dim))
    x = x.reshape((-1, matrix_dim)).clone()
    L_out_cols = []

    sign: Union[float, torch.Tensor]
    if weight is None:
        sign = L.new_ones((1,))
    elif isinstance(weight, float):
        x = x * np.sqrt(np.abs(weight))
        sign = float(np.sign(weight))
    else:
        x = x * torch.sqrt(torch.abs(weight))
        sign = torch.sign(weight)

    # Cholesky update; mostly copied from Wikipedia:
    # https://en.wikipedia.org/wiki/Cholesky_decomposition
    for k in range(matrix_dim):
        r = torch.sqrt(L[:, k, k] ** 2 + sign * x[:, k] ** 2)
        c = (r / L[:, k, k])[:, None]
        s = (x[:, k] / L[:, k, k])[:, None]

        # We build output column-by-column to avoid in-place modification errors
        L_out_col = torch.zeros_like(L[:, :, k])
        L_out_col[:, k] = r
        L_out_col[:, k + 1 :] = (L[:, k + 1 :, k] + sign * s * x[:, k + 1 :]) / c
        L_out_cols.append(L_out_col)

        # We clone x at each iteration, also to avoid in-place modification errors
        x_next = x.clone()
        x_next[:, k + 1 :] = c * x[:, k + 1 :] - s * L_out_col[:, k + 1 :]
        x = x_next

    # Stack columns together
    L_out = torch.stack(L_out_cols, dim=2)

    # Unflatten batch dimensions and return
    return L_out.reshape(batch_dims + (matrix_dim, matrix_dim))

def tp(M):
    return M.transpose(-1,-2)

def sym(M):
    return (M + tp(M))/2.

class Normal(torch.distributions.Normal):
    def __init__(self, loc, chol):
        super(Normal, self).__init__(loc, chol)

    @property
    def mean(self):
        return self.loc

    @property
    def var(self):
        return self.scale ** 2

    @property
    def chol_covariance(self):
        return torch.diag_embed(self.scale)

    @property
    def covariance_diagonal(self):
        return self.var

    @property
    def covariance(self):
        return torch.diag_embed(self.var)

    @property
    def precision(self):
        return torch.diag_embed(1./self.var)

    @property
    def logdet_covariance(self):
        return 2 * torch.log(self.scale).sum(-1)

    @property
    def logdet_precision(self):
        return -2 * torch.log(self.scale).sum(-1)

    @property
    def trace_covariance(self):
        return self.var.sum(-1)

    @property
    def trace_precision(self):
        return (1./self.var).sum(-1)

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (self.var.unsqueeze(-1) * (b ** 2)).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = ((b ** 2)/self.var.unsqueeze(-1)).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def __add__(self, inp):
        if isinstance(inp, Normal):
            new_cov =  self.var + inp.var
            return Normal(self.mean + inp.mean, torch.sqrt(torch.clip(new_cov, min = 1e-12)))
        elif isinstance(inp, torch.Tensor):
            return Normal(self.mean + inp, self.scale)
        else:
            raise NotImplementedError('Distribution addition only implemented for diag covs')

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))
    
    def __mul__(self, inp):
        if isinstance(inp, torch.Tensor):
            return Normal(self.mean * inp, self.scale * (inp**2))
        else:
            raise NotImplementedError('Multiplication only implemented for tensors of same shape as mean')

    def squeeze(self, idx):
        return Normal(self.loc.squeeze(idx), self.scale.squeeze(idx))

class DenseNormal(torch.distributions.MultivariateNormal):
    def __init__(self, loc, cholesky):
        super(DenseNormal, self).__init__(loc, scale_tril=cholesky)

    @property
    def mean(self):
        return self.loc

    @property
    def chol_covariance(self):
        return self.scale_tril

    @property
    def covariance(self):
        return self.scale_tril @ tp(self.scale_tril)

    @property
    def inverse_covariance(self):
        warnings.warn("Direct matrix inverse for dense covariances is O(N^3), consider using eg inverse weighted inner product")
        return tp(torch.linalg.inv(self.scale_tril)) @ torch.linalg.inv(self.scale_tril)

    @property
    def logdet_covariance(self):
        return 2. * torch.diagonal(self.scale_tril, dim1=-2, dim2=-1).log().sum(-1)

    @property
    def trace_covariance(self):
        return (self.scale_tril**2).sum(-1).sum(-1) # compute as frob norm squared

    def covariance_weighted_inner_prod(self, b, reduce_dim=True, chunk_size=1000):
        assert b.shape[-1] == 1
        # prod = ((tp(self.scale_tril) @ b)**2).sum(-2)
        tp_prob = tp(self.scale_tril)
        prob = torch.einsum('...ij,...ik->...jk', tp_prob, b)
        prod = (prob**2).sum(-2)
        
        return prod.squeeze(-1) if reduce_dim else prod
    
        # """
        # 在调用时对 b 进行分块，避免一次性占用过多显存
        # """
        # assert b.shape[-1] == 1

        # results = []
        # for start in range(0, b.shape[0], chunk_size):
        #     end = start + chunk_size
        #     chunk = b[start:end]
        #     # 分块后再进行矩阵求解
        #     partial = torch.linalg.solve(self.scale_tril, chunk)
        #     # 累计结果
        #     results.append((partial ** 2).sum(-2))

        # prod = torch.cat(results, dim=0)
        # return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (torch.linalg.solve(self.scale_tril, b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return DenseNormal(self.loc.squeeze(idx), self.scale_tril.squeeze(idx))

class DenseNormalPrec(torch.distributions.MultivariateNormal):
    """A DenseNormal parameterized by the mean and the cholesky decomp of the precision matrix.

    This function also includes a recursive_update function which performs a recursive 
    linear regression update with effecient cholesky factor updates. 
    """
    def __init__(self, loc, cholesky, validate_args=False):
        prec = cholesky @ tp(cholesky)
        super(DenseNormalPrec, self).__init__(loc, precision_matrix=prec, validate_args=validate_args)
        self.tril = cholesky

    @property
    def mean(self):
        return self.loc

    @property
    def chol_covariance(self):
        raise NotImplementedError()

    @property
    def covariance(self):
        warnings.warn("Direct matrix inverse for dense covariances is O(N^3), consider using eg inverse weighted inner product")
        # TODO replace with cholesky_inverse
        return cholesky_inverse(self.tril)

    @property
    def inverse_covariance(self):
        return self.precision_matrix

    @property
    def logdet_covariance(self):
        return -2. * torch.diagonal(self.tril, dim1=-2, dim2=-1).log().sum(-1)

    @property
    def trace_covariance(self):
        return (torch.inverse(self.tril)**2).sum(-1).sum(-1) # compute as frob norm squared

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (torch.linalg.solve(self.tril, b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = ((tp(self.tril) @ b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return DenseNormalPrecision(self.loc.squeeze(idx), self.tril.squeeze(idx))

    def recursive_update(self, X, y, noise_cov):
        noise_cov = noise_cov.unsqueeze(-1)
        prec = self.inverse_covariance # out_dim * feat_dim * feat_dim
        chol = self.tril

        XTy =  (tp(y) @ X) / noise_cov # out_dim * feat_dim

        # recursively update cholesky
        for i in range(X.shape[0]):
            x = X[i].unsqueeze(-2) / torch.sqrt(noise_cov) # out_dim * feat_dim
            chol = cholupdate(chol, x)

        cov_update = (prec @ self.loc.unsqueeze(-1)) # out_dim * feat dim * 1
        cov_update += XTy.unsqueeze(-1) # out_dim * feat dim * 1
        new_loc = (cholesky_inverse(chol) @ cov_update).squeeze(-1) # out_dim * feat dim
        
        return chol, new_loc


class LowRankNormal(torch.distributions.LowRankMultivariateNormal):
    def __init__(self, loc, cov_factor, diag):
        super(LowRankNormal, self).__init__(loc, cov_factor=cov_factor, cov_diag=diag)

    @property
    def mean(self):
        return self.loc

    @property
    def chol_covariance(self):
        raise NotImplementedError()

    @property
    def covariance(self):
        return self.cov_factor @ tp(self.cov_factor) + torch.diag_embed(self.cov_diag)

    @property
    def inverse_covariance(self):
        # TODO(jamesharrison): implement via woodbury
        raise NotImplementedError()

    @property
    def logdet_covariance(self):
        # Apply Matrix determinant lemma
        term1 = torch.log(self.cov_diag).sum(-1)
        arg1 = tp(self.cov_factor) @ (self.cov_factor/self.cov_diag.unsqueeze(-1))
        term2 = torch.linalg.det(arg1 + torch.eye(arg1.shape[-1])).log()
        return term1 + term2

    @property
    def trace_covariance(self):
        # trace of sum is sum of traces
        trace_diag = self.cov_diag.sum(-1)
        trace_lowrank = (self.cov_factor ** 2).sum(-1).sum(-1)
        return trace_diag + trace_lowrank

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        diag_term = (self.cov_diag.unsqueeze(-1) * (b ** 2)).sum(-2)
        factor_term = ((tp(self.cov_factor) @ b) ** 2).sum(-2)
        prod = diag_term + factor_term
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        raise NotImplementedError()

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return LowRankNormal(self.loc.squeeze(idx), self.cov_factor.squeeze(idx), self.cov_diag.squeeze(idx))

cov_param_dict = {
    'dense': DenseNormal,
    'dense_precision': DenseNormalPrec,
    'diagonal': Normal,
    'lowrank': LowRankNormal
}

def get_parameterization(p):
  if p in cov_param_dict:
    return cov_param_dict[p]
  else:
    raise ValueError('Must specify a valid covariance parameterization.')

# def gaussian_kl(p, q_scale):
#     feat_dim = p.mean.shape[-1]
#     mse_term = (p.mean ** 2).sum(-1).sum(-1) / q_scale
#     trace_term = (p.trace_covariance / q_scale).sum(-1)
#     logdet_term = (feat_dim * np.log(q_scale) - p.logdet_covariance).sum(-1)

#     return 0.5*(mse_term + trace_term + logdet_term) # currently exclude constant

def gaussian_kl(p, prior_mean, prior_scale):
    """
    计算后验分布 p 与先验 N(prior_mean, prior_scale * I) 之间的KL散度
    """
    feat_dim = p.mean.shape[-1]
    # 修改 mse_term 以包含非零的先验均值
    mse_term = ((p.mean - prior_mean) ** 2).sum(-1).sum(-1) / prior_scale
    trace_term = (p.trace_covariance / prior_scale).sum(-1)
    logdet_term = (feat_dim * np.log(prior_scale) - p.logdet_covariance).sum(-1)

    return 0.5*(mse_term + trace_term + logdet_term) # currently exclude constant


@dataclass
class VBLLReturn():
    predictive: Normal | DenseNormal | torch.Tensor # Could return distribution or mean/cov
    train_loss_fn: Callable[[torch.Tensor], torch.Tensor]
    val_loss_fn: Callable[[torch.Tensor], torch.Tensor]
    ood_scores: None | Callable[[torch.Tensor], torch.Tensor] = None

class VBLL_Layer(nn.Module):
    def __init__(self,
                 in_features,
                 out_features,
                 regularization_weight,
                 parameterization='dense',
                 softmax_bound='jensen',
                 return_ood=True,
                 prior_scale=1.,
                 wishart_scale=0.1,
                 dof=1.,
                 cov_rank=3,
                 prior_mean=None
                 ):
        print(f"DEBUG: VBLL_Layer initialized with in_features={in_features}, out_features={out_features}")
        super().__init__()
        
        self.wishart_scale = wishart_scale
        self.dof = (dof + out_features + 1.)/2.
        # self.regularization_weight = regularization_weight
        self.regularization_weight = 1e-7 * regularization_weight # scale down to avoid numerical issues

        # define prior, currently fixing zero mean and arbitrarily scaled cov
        self.prior_scale = prior_scale * (2. / in_features) # kaiming init/width scaling
        if prior_mean is None:
            self.prior_mean = nn.Parameter(torch.zeros(out_features, in_features), requires_grad=False)
        else:
            self.prior_mean = nn.Parameter(prior_mean, requires_grad=False)
        # self.prior_scale = nn.Parameter(torch.ones(out_features) * prior_scale, requires_grad=False)

        # noise distribution
        self.noise_mean = nn.Parameter(torch.zeros(out_features), requires_grad = False)
        # self.noise_logdiag = nn.Parameter(torch.randn(out_features) - 1)
        self.noise_logdiag = nn.Parameter(torch.ones(out_features) * -10.0, requires_grad = True)

        # last layer distribution
        self.W_dist = get_parameterization(parameterization)
        # self.W_mean = nn.Parameter(torch.randn(out_features, in_features) * np.sqrt(2./in_features)) # kaiming init
        self.W_mean = nn.Parameter(torch.randn(out_features, in_features) * np.sqrt(2./in_features))

        # self.W_logdiag = nn.Parameter(1e-4 * torch.randn(out_features, in_features) - np.log(in_features)) # make output dim invariant
        self.W_logdiag = nn.Parameter(torch.ones(out_features, in_features) * -10.0, requires_grad = True)
        self.W_offdiag = nn.Parameter(1e-4 * torch.randn(out_features, in_features, in_features)/in_features)
        
        self.softmax_bound = self.jensen_bound
        # self.softmax_bound = self.cross_entropy_bound
        self.return_ood = return_ood

    def set_prior_mean(self, text_features):
        """
        设置先验均值 (Prior)，并同时用它初始化 W_mean (Posterior)。
        这样模型是从 Zero-Shot 的状态开始微调的 (Warm Start)。
        """
        # 1. 确保设备一致
        if text_features.device != self.prior_mean.device:
            text_features = text_features.to(self.prior_mean.device)
            
        # 2. 设置 Prior Mean (固定值，作为正则化锚点)
        # 注意：先验通常是不更新的 (requires_grad=False)
        self.prior_mean.data.copy_(text_features)
        
        # 3. 【关键修改】同时设置 W_mean (可学习参数)
        # 确保 W_mean 的值也变成文本特征，而不是初始的随机噪声
        if self.W_mean.data.shape != text_features.shape:
             print(f"[VBLL] Warning: Resizing W_mean from {self.W_mean.shape} to {text_features.shape}")
             # 如果形状不对（比如还没转置），这里做个保护
             self.W_mean.data = text_features.clone()
        else:
             self.W_mean.data.copy_(text_features)
        
        print(f"[VBLL] Successfully initialized Prior and W_mean from text features.")
    
    # def set_mean(self, W_mean):
    #     """Set the mean of the W distribution."""
    #     if W_mean.shape != self.W_mean.shape:
    #         raise ValueError(f"Expected W_mean shape {self.W_mean.shape}, got {W_mean.shape}")
    #     self.W_mean.data = W_mean
    
    # def W(self, W_mean):
    #     cov_diag = torch.exp(self.W_logdiag)
    #     if self.W_dist == Normal:
    #         cov = self.W_dist(W_mean, cov_diag)
    #     elif self.W_dist == DenseNormal:
    #         tril = torch.tril(self.W_offdiag, diagonal=-1) + torch.diag_embed(cov_diag)
    #         cov = self.W_dist(W_mean, tril)
    #     elif self.W_dist == LowRankNormal:
    #         cov = self.W_dist(W_mean, self.W_offdiag, cov_diag)

    #     return cov

    def W(self):
        cov_diag = torch.exp(self.W_logdiag)
        if self.W_dist == Normal:
            cov = self.W_dist(self.W_mean, cov_diag)
        elif self.W_dist == DenseNormal:
            tril = torch.tril(self.W_offdiag, diagonal=-1) + torch.diag_embed(cov_diag)
            cov = self.W_dist(self.W_mean, tril)
        elif self.W_dist == LowRankNormal:
            cov = self.W_dist(self.W_mean, self.W_offdiag, cov_diag)

        return cov

    def noise(self):
        return Normal(self.noise_mean, torch.exp(self.noise_logdiag))

    # ----- bounds

    def adaptive_bound(self, x, y):
        # TODO(jamesharrison)
        raise NotImplementedError('Adaptive bound not currently implemented')
    
    # def cross_entropy_bound(self, W_mean, x, y):
    #     pred = self.logit_predictive(W_mean, x)
    #     logits = pred.loc
    #     CE_bound = F.cross_entropy(logits, y, reduction='none')
    #     return CE_bound

    # def jensen_bound(self, x, y):
    #     pred = self.logit_predictive(W_mean, x)
    #     linear_term = pred.mean[torch.arange(x.shape[0]), y]
    #     pre_lse_term = pred.mean + 0.5 * pred.covariance_diagonal
    #     lse_term = torch.logsumexp(pre_lse_term, dim=-1)
    #     return linear_term - lse_term

    # def montecarlo_bound(self, W_mean, x, y, n_samples=10):
    #     sampled_log_sm = F.log_softmax(self.logit_predictive(W_mean, x).rsample(sample_shape=torch.Size([n_samples])), dim=-1)
    #     mean_over_samples = torch.mean(sampled_log_sm, dim=0)
    #     return mean_over_samples[torch.arange(x.shape[0]), y]

    def cross_entropy_bound(self, x, y):
        pred = self.logit_predictive(x)
        logits = pred.loc
        CE_bound = F.cross_entropy(logits, y, reduction='none')
        return CE_bound

    def jensen_bound(self, x, y):
        pred = self.logit_predictive(x)
        linear_term = pred.mean[torch.arange(x.shape[0]), y]
        pre_lse_term = pred.mean + 0.5 * pred.covariance_diagonal
        lse_term = torch.logsumexp(pre_lse_term, dim=-1)
        return linear_term - lse_term

    def montecarlo_bound(self, W_mean, x, y, n_samples=10):
        sampled_log_sm = F.log_softmax(self.logit_predictive(W_mean, x).rsample(sample_shape=torch.Size([n_samples])), dim=-1)
        mean_over_samples = torch.mean(sampled_log_sm, dim=0)
        return mean_over_samples[torch.arange(x.shape[0]), y]

    # ----- forward and core ops

    # def forward(self, W_mean, x):
    #     # TODO(jamesharrison): add assert on shape of x input
    #     out = VBLLReturn(torch.distributions.Categorical(probs = self.predictive(W_mean, x)),
    #                       self._get_train_loss_fn(W_mean, x),
    #                       self._get_val_loss_fn(W_mean, x))
    #     # out = VBLLReturn(self.predictive(W_mean, x),
    #     #                  self._get_train_loss_fn(W_mean, x),
    #     #                  self._get_val_loss_fn(W_mean, x))

    #     if self.return_ood:
    #         out.ood_scores = self.max_predictive(W_mean, x)
    #     return out

    # def logit_predictive(self, W_mean, x):
    #     # calculate cosine similarity between W_mean and x
    #     # 取 Normal 分布的 mean 进行归一化
    #     # W = self.W(W_mean / (torch.norm(W_mean, dim=-1, keepdim=True) + 1e-8))
    #     # x_norm = x / (torch.norm(x, dim=-1, keepdim=True) + 1e-8)
    #     # cosine_sim_logits = (W @ x_norm[..., None]).squeeze(-1)
    #     # return cosine_sim_logits

    #     cosine_sim_logits = self.W(W_mean) @ x.unsqueeze(-1)  # W_mean: (out_features, in_features), x: (batch_size, in_features)
    #     return cosine_sim_logits.squeeze(-1) + self.noise()  # (batch_size, out_features)

    def forward(self,x):
        # TODO(jamesharrison): add assert on shape of x input
        out = VBLLReturn(torch.distributions.Categorical(probs = self.predictive(x)),
                          self._get_train_loss_fn(x),
                          self._get_val_loss_fn(x))
        # out = VBLLReturn(self.predictive(W_mean, x),
        #                  self._get_train_loss_fn(W_mean, x),
        #                  self._get_val_loss_fn(W_mean, x))

        if self.return_ood:
            out.ood_scores = self.max_predictive(x)
        return out

    def logit_predictive(self,x):
        # calculate cosine similarity between W_mean and x
        # 取 Normal 分布的 mean 进行归一化
        # W = self.W(W_mean / (torch.norm(W_mean, dim=-1, keepdim=True) + 1e-8))
        # x_norm = x / (torch.norm(x, dim=-1, keepdim=True) + 1e-8)
        # cosine_sim_logits = (W @ x_norm[..., None]).squeeze(-1)
        # return cosine_sim_logits
        x = x.to(self.W_mean.dtype)
        cosine_sim_logits = self.W() @ x.unsqueeze(-1)  # W_mean: (out_features, in_features), x: (batch_size, in_features)
        return cosine_sim_logits.squeeze(-1) + self.noise()  # (batch_size, out_features)
    # def predictive(self, W_mean, x, n_samples = 10):
    #     softmax_samples = F.softmax(self.logit_predictive(W_mean, x).rsample(sample_shape=torch.Size([n_samples])), dim=-1)
    #     return torch.clip(torch.mean(softmax_samples, dim=0),min=0.,max=1.)

    # def predictive(self, W_mean, x, n_samples=70, temperature=1.0): # <--- 新增参数
    #     # 1. 采样得到 Logits (包含不确定性)
    #     logits_samples = self.logit_predictive(W_mean, x).rsample(sample_shape=torch.Size([n_samples]))
        
    #     # 2. 应用温度缩放 (Logits / T)
    #     # 注意：这里是对采样后的 logits 进行缩放
    #     scaled_logits = logits_samples / temperature
        
    #     # 3. Softmax
    #     softmax_samples = F.softmax(scaled_logits, dim=-1)
        
    #     # 4. 求均值
    #     return torch.clip(torch.mean(softmax_samples, dim=0), min=0., max=1.)

        # softmax_samples = F.softmax(self.logit_predictive(W_mean, x), dim=-1)
        # return torch.clip(softmax_samples, min=0., max=1.)

    def predictive(self, x, n_samples=50, temperature=1.0): # <--- 新增参数
        # 1. 采样得到 Logits (包含不确定性)
        logits_samples = self.logit_predictive(x).rsample(sample_shape=torch.Size([n_samples]))
        
        # 2. 应用温度缩放 (Logits / T)
        # 注意：这里是对采样后的 logits 进行缩放
        scaled_logits = logits_samples / temperature
        
        # 3. Softmax
        softmax_samples = F.softmax(scaled_logits, dim=-1)
        
        # 4. 求均值
        return torch.clip(torch.mean(softmax_samples, dim=0), min=0., max=1.)

    # def _get_train_loss_fn(self, W_mean, x):

    #     def loss_fn(y):
    #         noise = self.noise()

    #         kl_term = gaussian_kl(self.W(W_mean), self.prior_mean, self.prior_scale).mean()
    #         # update prior mean and scale
    #         # self.prior_mean.data = W_mean.mean(dim=0)
    #         self.prior_scale = W_mean.var(dim=0).mean().item()


    #         # wishart_term = (self.dof * noise.logdet_precision - 0.5 * self.wishart_scale * noise.trace_precision)
    #         wishart_term = (self.dof * noise.logdet_precision - 0.5 * self.wishart_scale * noise.trace_precision)

    #         # jensen bound
    #         total_elbo = self.softmax_bound(W_mean, x, y)
    #         # total_elbo = torch.mean(self.softmax_bound(x, y))
    #         # total_elbo = self.softmax_bound(loss_W_mean, x, y)
    #         # total_elbo += self.regularization_weight * (wishart_term - kl_term) * 1e-7
            
    #         # ce_bound
    #         # total_elbo = -self.softmax_bound(W_mean, x, y)

    #         lower_bound_regularization_weight = torch.abs((wishart_term - kl_term) / (-self.softmax_bound(W_mean, x, y) + 1e-6)).mean()
    #         total_elbo += (wishart_term - kl_term) / lower_bound_regularization_weight
            
    #         if torch.any(torch.isnan(total_elbo)) or torch.any(torch.isinf(total_elbo)):
    #             warnings.warn("NaN or Inf detected in total_elbo")

    #         return -total_elbo

    #     return loss_fn

    # def _get_val_loss_fn(self, W_mean, x):
    #     def loss_fn(y):
    #         return -torch.mean(torch.log(self.predictive(W_mean, x)[torch.arange(x.shape[0]), y]))

    #     return loss_fn

    # # ----- OOD metrics

    # def max_predictive(self, W_mean, x):
    #     return torch.max(self.predictive(W_mean, x), dim=-1)[0]

    def _get_train_loss_fn(self,x):

        def loss_fn(y):
            noise = self.noise()

            kl_term = gaussian_kl(self.W(), self.prior_mean, self.prior_scale).mean()


            # wishart_term = (self.dof * noise.logdet_precision - 0.5 * self.wishart_scale * noise.trace_precision)
            wishart_term = (self.dof * noise.logdet_precision - 0.5 * self.wishart_scale * noise.trace_precision)

            # jensen bound
            total_elbo = self.softmax_bound(x, y)
            # total_elbo = torch.mean(self.softmax_bound(x, y))
            # total_elbo = self.softmax_bound(loss_W_mean, x, y)
            # total_elbo += self.regularization_weight * (wishart_term - kl_term) * 1e-7
            
            # ce_bound
            # total_elbo = -self.softmax_bound(W_mean, x, y)

            lower_bound_regularization_weight = torch.abs((wishart_term - kl_term) / (-self.softmax_bound(x, y) + 1e-6)).mean()
            total_elbo += (wishart_term - kl_term) / lower_bound_regularization_weight
            
            if torch.any(torch.isnan(total_elbo)) or torch.any(torch.isinf(total_elbo)):
                warnings.warn("NaN or Inf detected in total_elbo")

            return -total_elbo

        return loss_fn

    def _get_val_loss_fn(self, x):
        def loss_fn(y):
            return -torch.mean(torch.log(self.predictive(x)[torch.arange(x.shape[0]), y]))

        return loss_fn

    # ----- OOD metrics

    def max_predictive(self,x):
        return torch.max(self.predictive(x), dim=-1)[0]

class VBLL_Classification_MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_features, num_hidden_layers,
                 regularization_weight,
                 parameterization='dense',
                 softmax_bound='jensen',
                 return_ood=False,
                 prior_scale=1.,
                 wishart_scale=1.,
                 dof=1.,
                 cov_rank=3):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.num_hidden_layers = num_hidden_layers
        
        self.layers = nn.ModuleDict(
            {
                'input': nn.Linear(in_features, hidden_features),
                'hidden': nn.ModuleList(
                    [
                        nn.Linear(hidden_features, hidden_features)
                        for _ in range(num_hidden_layers)
                    ]
                ),
                'output': VBLL_Layer(
                    in_features=hidden_features,
                    out_features=out_features,
                    regularization_weight=regularization_weight,
                    parameterization=parameterization,
                    softmax_bound=softmax_bound,
                    return_ood=return_ood,
                    prior_scale=prior_scale,
                    wishart_scale=wishart_scale,
                    dof=dof,
                    cov_rank=cov_rank
                )
            }
        )
    
    def forward(self, x):
        x = F.elu(self.layers['input'](x))
        for layer in self.layers['hidden']:
            x = F.elu(layer(x))
        x = self.layers['output'](x)
        
        return x