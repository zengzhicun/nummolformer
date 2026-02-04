import torch
from torch import nn

class NumericEmbed(nn.Module):
    def __init__(self, vocab_n, d, n_amplitudes):
        super().__init__()

        self.d_model = d
        self.word_embed = nn.Embedding(vocab_n, d)
        self.sign_embed = nn.Embedding(3, d)
        self.numeric_embed_q = nn.Embedding(n_amplitudes, d)
        self.numeric_embed_r = nn.Embedding(n_amplitudes, d)
        self.lambada = nn.Parameter(torch.tensor(1.0))
        self.magnitude_bucket_q = nn.Sequential(
            nn.Linear(1, d),
            nn.GELU(),
            nn.Linear(d, n_amplitudes)
        )
        self.magnitude_bucket_r = nn.Sequential(
            nn.Linear(1, d),
            nn.GELU(),
            nn.Linear(d, n_amplitudes)
        )

    def forward(self, input_ids, input_numerics):
        word_embed = self.word_embed(input_ids) + input_numerics.unsqueeze(-1)
        sign = torch.sign(input_numerics).long() + 1
        sign_embed = self.sign_embed(sign)

        abs_num = input_numerics.abs().unsqueeze(-1)
        mag_q = self.magnitude_bucket_q(abs_num)
        mag_q_prob = torch.softmax(mag_q, dim=-1)
        mag_r = self.magnitude_bucket_r(abs_num)
        mag_r_prob = torch.softmax(mag_r, dim=-1)

        embed_q = torch.matmul(mag_q_prob, self.numeric_embed_q.weight)
        embed_r = self.lambada * torch.matmul(mag_r_prob, self.numeric_embed_r.weight)
        embed_num = embed_q + embed_r
        embed = word_embed + sign_embed + embed_num

        return word_embed, embed


class CommonNumericEmbed(nn.Module):
    def __init__(self, vocab_n, d, n_amplitudes):
        super().__init__()

        self.d_model = d
        self.word_embed = nn.Embedding(vocab_n, d)

    def forward(self, input_ids, input_numerics):
        word_embed = self.word_embed(input_ids) + input_numerics.unsqueeze(-1)
        embed = self.word_embed(input_ids) + input_numerics.unsqueeze(-1)

        return word_embed, embed
