import esm
import os
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from wall_e import freeze_network, registry, BaseModel

from model.num_mol_former import *
from model.num_mol_former.attention import RotaryMultiDotProductionAttention
from model.sample import stochastic_sample_with_decode

# from generate import stochastic_sample_with_decode

class Fusion(nn.Module):
    def __init__(self, d, n, dropout):
        super().__init__()
        self.attention = RotaryMultiDotProductionAttention(
            d=d,
            n=n,
            dropout=dropout
        )
        self.norm = RMSNorm(d)

    def forward(self, mol_embed, pocket_embed, attention_mask):
        fused_embed, _ = self.attention(
            mol_embed,
            pocket_embed,
            pocket_embed,
            mask = None
        )
        fused_embed = self.norm(fused_embed + mol_embed)
        return fused_embed


def ems2_run(esm2, batch_converter, alphabet, pocket):
    pocket = [(f"{i}", pocket[i]) for i in range(len(pocket))]
    batch_labels, batch_strs, batch_tokens = batch_converter(pocket)
    batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

    with torch.no_grad():
        results = esm2(batch_tokens.cuda(), repr_layers=[33], return_contacts=True)
    token_representations = results["representations"][33]

    # sequence_representations = []
    # for i, tokens_len in enumerate(batch_lens):
    #     sequence_representations.append(token_representations[i, 1: tokens_len - 1].mean(0))

    # return sequence_representations
    return token_representations



@registry.register_model('NumMolDecoderSFT')
class NumMolDecoderSFT(BaseModel):
    def __init__(
        self,
        vocab_n,
        num_layers: int,
        d: int,
        n: int,
        d_ff: int,
        n_amplitudes: int,
        dropout: float,
        num_beams,
        temperature,
        early_stopping,
        max_length,
        *args,
        **kwargs
    ):
        """
        @param max_len: for sinusoidal pos encode
        """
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
        self.fusion = Fusion(
            d=d,
            n=n,
            dropout=dropout
        )
        self.pocket_linear = nn.Sequential(
            nn.Linear(1280, d),
            nn.ReLU(),
            RMSNorm(d)
        )
        self.num_beams = num_beams
        self.temperature = temperature
        self.early_stopping = early_stopping
        self.max_length = max_length

        os.environ["TORCH_HOME"] = "/public/home/zengzhicun/user/zzc/"
        esm2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        freeze_network(esm2)
        self.esm2 = esm2.cuda()
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()
        self.esm2.eval()
        print("load esm2_t33_650M_UR50D 完毕")

    def forward(self, input_ids, input_numerics, pocket_embed = None, attention_mask = None,
                past_key_values=None, past_key_values_2=None, *args, **kwargs
        ):
        """
        @attention_mask: (batch_size, max_len) 1 for meaning; 0 for no meaning ;
                                               in fact it is padding_mask
        """
        pocket_embed = self.pocket_linear(pocket_embed)
        word_embed, embed = self.embed_nn(input_ids, input_numerics)
        embed = self.fusion(embed, pocket_embed, attention_mask)
        word_embed = self.fusion(word_embed, pocket_embed, attention_mask)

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
                    past_key_values=new_past_key_values,
                    past_key_values_2=new_past_key_values_2)
        # if ground_ids is None and ground_numerics is None:
        #     loss_lm = float('-inf')
        #     loss_reg = float('-inf')
        #     loss = float('-inf')
        # else:
        #     loss_lm, loss_reg = self.compute_loss(pred_ids, pred_numerics, ground_ids, ground_numerics)
        #     loss = loss_lm + loss_reg
        #
        # return dict(logit = logit, loss = loss, loss_lm = loss_lm, loss_reg = loss_reg,
        #             pred_ids = pred_ids, pred_numerics = pred_numerics,
        #             ground_ids = ground_ids, ground_numerics = ground_numerics,
        #             past_key_values = past_key_values, past_key_values_2 = past_key_values_2)


    def train_step(self, data):
        pocket_embed = ems2_run(
            self.esm2, self.batch_converter, self.alphabet, data["pocket"]
        )
        data["pocket_embed"] = pocket_embed
        model_outputs = self.forward(**data)

        logits_ids = model_outputs["logits_ids"]
        pred_numerics = model_outputs["pred_numerics"]
        ground_ids = data["ground_ids"]
        ground_numerics = data["ground_numerics"]

        train_outputs = self.compute_loss(logits_ids, pred_numerics, ground_ids, ground_numerics)
        outputs = model_outputs | train_outputs

        return outputs


    def valid_step(self, data):
        pass


    def test_step(self, batch):
        pocket_embed = ems2_run(
            self.esm2, self.batch_converter, self.alphabet, batch["pocket"]
        )
        batch["pocket_embed"] = pocket_embed
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "./tokenizer/group27",
            use_fast=True
        )
        eos_idx = tokenizer.eos_token_id

        model_output = stochastic_sample_with_decode(
            model = self,
            input_ids = batch["input_ids"],
            input_numerics = batch["input_numerics"],
            pocket_embed = batch["pocket_embed"],
            attention_mask = batch["attention_mask"],
            tokenizer = self.tokenizer,
            eos_token_id = self.eos_idx,
            num_beams = self.num_beams,
            max_length = self.max_length,
            temperature= self.temperature
        )
        return model_output
        #
        #
        #     self.generate(
        #     input_ids=batch["input_ids"],
        #     input_numerics=batch["input_numerics"],
        #     pocket_embed = batch["pocket_embed"],
        #     attention_mask=batch["attention_mask"],
        #     tokenizer = tokenizer,
        #     eos_token_id = eos_idx,
        #     max_length=registry.get("cfg.model.max_len"),
        #     num_beams=registry.get("cfg.model.num_beams"),
        #     temperature=registry.get("cfg.model.temperature"),
        # )
        #
        # return model_output


    def compute_loss(self, pred_ids, pred_numerics, ground_ids, ground_numerics):
        # 0是pad
        metric_lm = nn.CrossEntropyLoss()
        metric_reg = nn.MSELoss()

        loss_lm = metric_lm(pred_ids.reshape(-1, pred_ids.shape[-1]), ground_ids.reshape(-1))
        loss_reg = metric_reg(pred_numerics.reshape(-1), ground_numerics.reshape(-1))
        loss = loss_lm + loss_reg
        return dict(loss=loss, loss_lm=loss_lm, loss_reg=loss_reg)


    # @torch.no_grad()
    # def generate(self, input_ids, input_numerics, pocket_embed, attention_mask,
    #              tokenizer, eos_token_id, num_beams=5, max_length=384):
    #     # 返回的是smiles, tkns, generated_numerics, generated_ids
    #     return stochastic_sample_with_decode(
    #         model = self,
    #         input_ids = input_ids,
    #         input_numerics = input_numerics,
    #         pocket_embed = pocket_embed,
    #         attention_mask = attention_mask,
    #         tokenizer = tokenizer,
    #         eos_token_id = eos_token_id,
    #         # num_beams = num_beams,
    #         max_length = max_length,
    #         temperature= 0.0
    #     )
