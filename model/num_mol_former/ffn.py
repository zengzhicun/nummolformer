import torch
from torch import nn
import torch.nn.functional as F

class FFN(nn.Module):
    """llama ffn
    """
    def __init__(self, d, d_ff, dropout = 0.1, *args, **kwargs):
        super().__init__()
        self.up_proj = nn.Linear(d, d_ff)
        self.gate_proj = nn.Linear(d, d_ff)
        self.down_proj = nn.Linear(d_ff, d)
        self.dropout = nn.Dropout(dropout)
        self.act_fn = nn.functional.silu

    def forward(self, x):
        return self.down_proj(self.dropout(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))
    
    
class SwiGLU(nn.Module):
    """
    SwiGLU Activation based Feed-Forward Network
    Paper: https://arxiv.org/abs/2002.05202
    """
    def __init__(self, d: int, d_ff: int, dropout: float):
        super().__init__()
        d_ff = d_ff or 4 * d
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input tensor of shape (batch_size, seq_len, dim)
        Returns:
            output tensor of shape (batch_size, seq_len, dim)
        """
        gate = F.silu(self.w1(x)) 
        value = self.w3(x)
        activated = gate * value
        
        return self.dropout(self.w2(activated))
