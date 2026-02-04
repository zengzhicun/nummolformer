import torch
from torch import nn
from transformers import AutoTokenizer
from wall_e import registry, BaseModel, timeit

from model.num_mol_former import *
from model.sample import stochastic_sample_with_decode


@registry.register_model("NumMolFormer")
class NumMolFormer(BaseModel):
    def __init__(self, *, d, n_amplitudes, n, d_ff, dropout, num_layers,
                 num_beams, temperature, early_stopping, max_length, **kwargs):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            "./tokenizer/group27",
            use_fast=True
        )
        self.eos_idx = self.tokenizer.eos_token_id
        vocab_n = len(self.tokenizer)

        self.embed_nn = NumericEmbed(
            vocab_n=vocab_n,
            d=d,
            n_amplitudes=n_amplitudes
        )
        self.layers = nn.ModuleList([
            NumMolFormerLayerAGO(
                d=d,
                n=n,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(features=d)
        self.lm_head = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.SiLU(),
            RMSNorm(d_ff),
            nn.Linear(d_ff, vocab_n)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.SiLU(),
            RMSNorm(d_ff),
            nn.Linear(d_ff, 1)
        )
        self.num_beams = num_beams
        self.temperature = temperature
        self.early_stopping = early_stopping
        self.max_length = max_length

    def forward(self, input_ids, input_numerics, attention_mask=None,
                past_key_values=None, past_key_values_2=None, *args, **kwargs) -> dict:

        word_embed, embed = self.embed_nn(input_ids, input_numerics)

        if past_key_values is None:
            past_key_values = [None] * len(self.layers)
        if past_key_values_2 is None:
            past_key_values_2 = [None] * len(self.layers)
        new_past_key_values = []
        new_past_key_values_2 = []

        for i, layer in enumerate(self.layers):
            word_embed, embed, past_key_value_1, past_key_value_2 = layer(
                word_embed, embed, attention_mask, past_key_values[i], past_key_values_2[i]
            )
            new_past_key_values.append(past_key_value_1)
            new_past_key_values_2.append(past_key_value_2)

        embed = self.norm(embed)
        logits_ids = self.lm_head(embed)
        pred_numerics = self.reg_head(embed)

        return dict(logits_ids=logits_ids, pred_numerics=pred_numerics,
                    hidden_states=embed,
                    past_key_values=new_past_key_values,
                    past_key_values_2=new_past_key_values_2)

    def train_step(self, data_batch) -> dict:
        model_outputs = self.forward(
            input_ids=data_batch["input_ids"],
            input_numerics=data_batch["input_numerics"],
            attention_mask=data_batch["attention_mask"],
        )
        logits_ids = model_outputs["logits_ids"]
        pred_numerics = model_outputs["pred_numerics"]
        label_ids = data_batch["label_ids"]
        label_numerics = data_batch["label_numerics"]

        train_outputs = self.compute_loss(logits_ids, pred_numerics, label_ids, label_numerics)
        outputs = model_outputs | train_outputs

        return outputs

    def valid_step(self, data_batch) -> dict:
        outputs = self.train_step(data_batch)
        return outputs

    @torch.no_grad()
    @timeit()
    def test_step(self, data_batch) -> dict:
        outputs = stochastic_sample_with_decode(
            model=self,
            input_ids=data_batch["input_ids"],
            input_numerics=data_batch["input_numerics"],
            attention_mask=data_batch["attention_mask"],
            pocket_embed=None,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            eos_token_idx=self.eos_idx,
            temperature=self.temperature,
            num_beams=self.num_beams,
            early_stopping=self.early_stopping,
        )
        return outputs

    def compute_loss(self, logits_ids, pred_numerics, label_ids, label_numerics) -> dict:
        metric_lm = nn.CrossEntropyLoss()
        metric_reg = nn.MSELoss()

        loss_lm = metric_lm(logits_ids.reshape(-1, logits_ids.shape[-1]), label_ids.reshape(-1))
        loss_reg = metric_reg(pred_numerics.reshape(-1), label_numerics.reshape(-1))
        loss = loss_lm + loss_reg
        return dict(loss=loss, loss_lm=loss_lm, loss_reg=loss_reg)
