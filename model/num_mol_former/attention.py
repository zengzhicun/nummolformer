from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


TENSOR = torch.Tensor


def clones(module, n):
    return nn.ModuleList([deepcopy(module) for _ in range(n)])

def plot_attention(weights):
    """
    @param weights: (l, l)
    """
    import matplotlib.pyplot as plt
    plt.imshow(weights, cmap='viridis', aspect='auto')
    plt.colorbar(label='Attention Score')
    plt.title('Attention Heatmap')
    plt.xlabel('Tokens')
    plt.ylabel('Tokens')
    plt.show()


class RotaryMultiDotProductionAttention(nn.Module):
    """
    RoPE Multi Head Dot Production Attention

    > the rotary pos is from the absolute pos, and dynamic gen in the process of forward
    > the absolute pos is the sinusoidal pos, and it has a biggest length
    see https://github.com/ZhuiyiTechnology/roformer
    """
    def __init__(self, n, d, max_len = 512, *args, **kwargs):
        super().__init__()
        assert d % n == 0, "hidden_dim must be divisible by n"
        self.hidden_dim = d
        self.n = n
        self.weight = None

        self.projs = clones(nn.Linear(d, d), 4)
        self.dropout = nn.Dropout(p = 0.1)

        # 512 suppose the length of the sentence is less than 512
        # which is the biggest length for the pos encode
        self.sinusoidal_pos_embed_matrix = self.get_sinusoidal_pos_embed(max_len, d // n)
        if not hasattr(self, 'sinusoidal_pos_embed_matrix'):
            self.register_buffer('sinusoidal_pos_embed_matrix', self.sinusoidal_pos_embed_matrix)


    def get_sinusoidal_pos_embed(self, seq_len, dim):
        """
        @return: (1, n, seq_len, dim)
        """
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        pos = torch.arange(seq_len, dtype = torch.float)
        sinusoid_inp = torch.einsum("i,j->ij", pos, inv_freq)

        sinusoid_pos = torch.stack([sinusoid_inp.sin(), sinusoid_inp.cos()], dim = -1).reshape(seq_len, -1)
        sinusoid_pos = sinusoid_pos.unsqueeze(0).unsqueeze(0)

        return sinusoid_pos.repeat(1, self.n, 1, 1)


    def apply_RoPE(self, x, pos_id = 0):
        seq_len = x.shape[2]
        pos_emb = self.sinusoidal_pos_embed_matrix[:, :, pos_id: pos_id+seq_len, :]
        pos_emb = pos_emb.to(x.device)

        cos_pos = pos_emb[..., 1::2].repeat_interleave(2, dim = -1)
        sin_pos = pos_emb[..., ::2].repeat_interleave(2, dim = -1)

        x2 = torch.stack([-x[..., 1::2], x[..., ::2]], dim = -1)
        x2 = x2.reshape(x.shape) 

        x = x * cos_pos + x2 * sin_pos
        return x


    def forward(self, q, k, v, mask, past_key_value = None):
        if past_key_value is not None:
            past_key, past_value = past_key_value
            pos_id = past_key.size(2)

            q_proj = self.projs[0](q)
            k_proj = self.projs[1](k)
            v_proj = self.projs[2](v)

            qw = self.transpose2multi(q_proj)
            current_kw = self.transpose2multi(k_proj)
            current_vw = self.transpose2multi(v_proj)

            qw = self.apply_RoPE(qw, pos_id)
            current_kw = self.apply_RoPE(current_kw, pos_id)

            kw = torch.cat([past_key, current_kw], dim=2)
            vw = torch.cat([past_value, current_vw], dim=2)
        else:
            q_proj, k_proj, v_proj = [proj(x) for proj, x in zip(self.projs[:3], [q, k, v])]

            qw, kw, vw = [self.transpose2multi(x) for x in [q_proj, k_proj, v_proj]]

            qw = self.apply_RoPE(qw)
            kw = self.apply_RoPE(kw)

        qk = torch.einsum('bnlh,bnph->bnlp', qw, kw)
        qk = qk / np.sqrt(self.hidden_dim)
        qk_masked = self.mask_softmax_dropout(qk, mask = mask)
        self.weight = qk_masked

        qkv = self.transpose2single(torch.einsum('bnlp,bnph->bnlh', qk_masked, vw))

        return self.projs[-1](self.dropout(qkv)), (kw, vw)


    def mask_softmax_dropout(self, qk, mask):
        """
        Args:
            qk: (b, n, l, l)  -- q(b, n, l, d) * k(b, n, l, d).T -> (b, n, l, l)
            mask: (b, l) Boolean
        """
        if mask is None:
            return self.dropout(F.softmax(qk, dim = -1))
        elif mask.dim() == 2:
            mask = mask.unsqueeze(1).unsqueeze(1)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if qk.dtype == torch.float16:
            qk_masked = torch.masked_fill(qk, mask.bool(), value = -1e+4)
        else:
            qk_masked = torch.masked_fill(qk, mask.bool(), value = -1e+8)
        attention_weight = F.softmax(qk_masked, dim = -1)

        return self.dropout(attention_weight)

    def transpose2multi(self, uname: TENSOR):
        b = uname.shape[0]
        _ = uname.reshape(b, -1, self.n, self.hidden_dim // self.n)
        _ = _.transpose(1, 2)
        return _

    def transpose2single(self, uname: TENSOR):
        b = uname.shape[0]
        uname = uname.transpose(1, 2)
        return uname.reshape(b, -1, self.hidden_dim)
