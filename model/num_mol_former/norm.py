import torch
from torch import nn

class RMSNorm(nn.Module):
  def __init__(self, features, eps=1e-8):
    super().__init__()
    self.gamma = nn.Parameter(torch.ones(features))
    self.eps = eps

  def forward(self, x: torch.Tensor):
    rms = (x ** 2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(rms + self.eps) * self.gamma

class LayerNorm(nn.Module):
  def __init__(self, features, eps=1e-8):
    super().__init__()
    self.gamma = nn.Parameter(torch.ones(features))
    self.beta = nn.Parameter(torch.zeros(features))
    self.eps = eps

  def forward(self, x: torch.Tensor):
    dim = -1 if self.gamma.dim() == 1 else (-1, -2)
    """
    generally speaking, -1 is (b, l, d)'s d and (-1, -2) is (b, l, d)'s l and d
    we often use -1 
    """
    mean = x.mean(dim, keepdim=True)
    var = x.var(dim, keepdim=True, unbiased=False)
    return self.gamma * (x - mean) * torch.rsqrt(var + self.eps) + self.beta
