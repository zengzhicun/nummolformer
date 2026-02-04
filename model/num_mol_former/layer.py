from torch import nn
from . import NumericEmbed, SwiGLU, RotaryMultiDotProductionAttention, RMSNorm, FFN, LayerNorm

class NumMolFormerLayer(nn.Module):
    def __init__(self, d, n, d_ff, dropout) -> None:
        super().__init__()
        
        # self.embed = NumericEmbed(vocab_n, d, n_amplitudes)
        self.attention = RotaryMultiDotProductionAttention(
            n, d, max_len = 512
        )
        self.ffn = SwiGLU(
            d, d_ff, dropout
        )
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, word_embed, embed, mask, past_key_value=None, past_key_value_2 = None):
        f1, past_key_value_1 = self.attention(embed, embed, embed, mask, past_key_value)
        f1_word, past_key_value_2 = self.attention(word_embed, word_embed, word_embed, mask, past_key_value_2)
        f1 = f1 - f1_word
        f1 = self.dropout1(f1)
        x1 = self.norm1(f1 + embed)
        f2 = self.ffn(x1)
        f2 = self.dropout2(f2)
        embed = self.norm2(f2 + x1)
        return word_embed, embed, past_key_value_1, past_key_value_2

class NumMolFormerNoAttentionLayer(nn.Module):
    def __init__(self, d, n, d_ff, dropout) -> None:
        super().__init__()
        # self.embed = NumericEmbed(vocab_n, d, n_amplitudes)
        self.attention = RotaryMultiDotProductionAttention(
            n, d, max_len=512
        )
        self.ffn = SwiGLU(
            d, d_ff, dropout
        )
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, word_embed, embed, mask, past_key_value=None):
        f, past_key_value = self.attention(embed, embed, embed, mask, past_key_value)
        f = self.dropout1(f)
        x = self.norm1(f + embed)
        f2 = self.ffn(x)
        f2 = self.dropout2(f2)
        embed = self.norm2(f2 + x)
        return word_embed, embed, past_key_value



class NumMolFormerLayerAGO(nn.Module):
    def __init__(self, d, n, d_ff, dropout) -> None:
        super().__init__()

        self.attention = RotaryMultiDotProductionAttention(
            n, d, max_len=512
        )
        self.ffn = FFN(
            d, d_ff, dropout
        )
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, word_embed, embed, mask, past_key_value=None, past_key_value_2=None):
        f1, past_key_value_1 = self.attention(embed, embed, embed, mask, past_key_value)
        f1_word, past_key_value_2 = self.attention(word_embed, word_embed, word_embed, mask, past_key_value_2)
        f1 = f1 - f1_word
        f1 = self.dropout(f1)
        x1 = self.norm1(f1 + embed)
        f2 = self.ffn(x1)
        f2 = self.dropout(f2)
        embed = self.norm2(f2 + x1)
        return word_embed, embed, past_key_value_1, past_key_value_2
