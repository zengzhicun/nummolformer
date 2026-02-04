import sys
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer
from wall_e import (Runner, load_cfg, Evaluator, registry, BaseMapDataset,
                   BaseMetric, DumpResults, BaseModel,
                   now)
from model.SFT import NumMolDecoderSFT


import os



cfg = load_cfg("pocket_sft.yaml")
dataset = BaseMapDataset(
    data_source='./dataset/pocket_ligand/100k'
)

data_loader_args = {
    "batch_size": cfg.training.batch_size,
    "num_workers": 8,
    "pin_memory": True,
    "prefetch_factor": 8,
}
tokenizer = AutoTokenizer.from_pretrained(
    "./tokenizer/group27",
    use_fast=True

)

pad_idx = tokenizer.pad_token_id
num_idx = [
    tokenizer.convert_tokens_to_ids("[NUM]"),
    tokenizer.convert_tokens_to_ids("<s>"),
]
eos_idx = tokenizer.eos_token_id
causal_mask = ~torch.tril(torch.ones(512, 512)).bool().unsqueeze(0)


def pad_sequence_left(sequences, batch_first=True, padding_value=0):
    reversed_sequences = [seq.flip(0) for seq in sequences]
    padded = pad_sequence(
        reversed_sequences,
        batch_first=batch_first,
        padding_value=padding_value
    )
    return padded.flip(1)


# def extend_attention_mask(attention_mask):
#     # 获取原始维度
#     batch_size, seq_len, _ = attention_mask.shape
#     new_seq_len = seq_len + 1
#
#     # 创建新mask，初始化为0
#     new_mask = torch.zeros(
#         (batch_size, new_seq_len, new_seq_len),
#         dtype=attention_mask.dtype,
#         device=attention_mask.device
#     )
#
#     # 将原mask复制到右下部分（从第1行、第1列开始）
#     new_mask[:, 1:, 1:] = attention_mask
#
#     # 设置新token的行和列为1（允许双向关注）
#     new_mask[:, 0, :] = 1  # 新token可以关注所有位置
#     new_mask[:, :, 0] = 1  # 所有位置可以关注新token
#
#     return new_mask


def collect_fn_train(batch):
    counts = [item["counts"] for item in batch]
    # counts = [min_max_normalize(item["counts"]) for item in batch]
    input_ids = [item["input_ids"] for item in batch]
    pocket = [item["pocket"] for item in batch]
    input_ids = pad_sequence_left(input_ids, batch_first=True, padding_value=pad_idx)
    attention_mask = input_ids.eq(pad_idx)

    numerics = torch.zeros_like(input_ids, dtype=torch.float)
    num_mask = torch.isin(input_ids, torch.tensor(num_idx))
    batch_indices, seq_indices = torch.where(num_mask)
    # try:
    #     counts_flat = torch.cat(counts)
    # except Exception:
    #     print("counts_flat error")
    #     None
    counts_flat = torch.cat(counts)
    numerics[batch_indices, seq_indices] = counts_flat.to(torch.float)
    numerics = torch.where(~attention_mask.bool(), numerics, -1.0)

    # numerics = torch.where(attention_mask.bool(), numerics, -1.0)

    seq_len = attention_mask.shape[1]
    combined_mask = causal_mask[: , : seq_len, : seq_len] | attention_mask.unsqueeze(1)
    # combined_mask = extend_attention_mask(combined_mask[ : , : -1, : -1])

    ans = {
        "input_ids": input_ids[ : , : -1],
        "ground_ids": input_ids[ : , 1 : ],
        "input_numerics": numerics[ : , : -1],
        "ground_numerics": numerics[ : , 1 : ],
        # "attention_mask": combined_mask,
        "attention_mask": combined_mask[ : , : -1, : -1],
        "pad_mask": attention_mask,
        "pocket": pocket
    }

    return ans


def collect_fn_test(batch):
    counts = [item["counts"] for item in batch]
    pocket = [item["pocket"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]
    smiles = [item["smiles"] for item in batch]
    pocket_pdb_path = [item["pocket_pdb_path"] for item in batch]

    input_ids = pad_sequence_left(input_ids, batch_first=True, padding_value=pad_idx)

    attention_mask = input_ids.eq(pad_idx)

    numerics = torch.zeros_like(input_ids, dtype=torch.float)
    num_mask = torch.isin(input_ids, torch.tensor(num_idx))
    batch_indices, seq_indices = torch.where(num_mask)
    counts_flat = torch.cat(counts)
    numerics[batch_indices, seq_indices] = counts_flat.to(torch.float)
    numerics = torch.where(~attention_mask.bool(), numerics, -1.0)

    ans = {
        "input_ids": input_ids,
        "input_numerics": numerics,
        "attention_mask": attention_mask,
        "pad_mask": attention_mask,
        "smiles": smiles,
        "counts": counts,
        "pocket": pocket,
        "pocket_pdb_path": pocket_pdb_path,
    }

    return ans


train_dataloader = dataset.get_batch_loader(
    split="train",
    shuffle = True,
    collate_fn = collect_fn_train,
    **data_loader_args
)
test_dataloader = dataset.get_subset("test", 100).get_batch_loader(
    shuffle = False,
    collate_fn = collect_fn_test,
    **data_loader_args
)

model_cfg = {"vocab_n": len(tokenizer)} | dict(cfg.model)
model = BaseModel.from_cfg(model_cfg)


class InputIdsMetric(BaseMetric):
    def process(self, data_batch: dict, data_samples: dict) -> None:
        pred_ids = data_samples.get("pred_ids")
        ground_ids = data_batch.get("ground_ids")

        if isinstance(pred_ids, torch.Tensor):
            pred_ids = pred_ids.detach().cpu()
        if isinstance(ground_ids, torch.Tensor):
            ground_ids = ground_ids.detach().cpu()

        self.results.append((pred_ids, ground_ids))


    def compute_metrics(self, results: list) -> dict:
        all_preds = [r[0] for r in results]
        all_gts = [r[1] for r in results]

        correct = 0
        total = 0
        for pred, gt in zip(all_preds, all_gts):
            correct += torch.eq(pred.argmax(-1), gt).sum().item()
            total += gt.numel()

        accuracy = correct / total if total > 0 else 0.0

        return {"accuracy": accuracy}


class DumpValidResults(DumpResults):
    def process(self, data_batch: Any, predictions: dict) -> None:
        """Transfer tensors in predictions to CPU."""
        pred_ids = predictions["pred_ids"]
        input_ids = data_batch["input_ids"]
        input_numerics = data_batch["input_numerics"]
        self.results.extend(
            [
                {
                    "pred_ids": self.to_cpu(pred_ids),
                    "input_ids": self.to_cpu(input_ids),
                    "input_numerics": self.to_cpu(input_numerics),
                }
            ]
        )


class DumpTestResults(DumpResults):
    def process(self, data_batch: Any, predictions: dict) -> None:
        """Transfer tensors in predictions to CPU."""
        # samples = predictions["samples"]
        input_ids = data_batch["input_ids"]
        input_numerics = data_batch["input_numerics"]
        smiles = data_batch["smiles"]
        counts = data_batch["counts"]
        smiles_pred = predictions["smiles"]

        self.results.extend(
            [
                {
                    "tkns": self.to_cpu(predictions["tkns"]),
                    "smiles_pred": self.to_cpu(smiles_pred),
                    "input_ids": self.to_cpu(input_ids),
                    "input_numerics": self.to_cpu(input_numerics),
                    "smiles": self.to_cpu(smiles),
                    "counts": self.to_cpu(counts),
                }
            ]
        )


""" Metric """
from metric.all import ValidityMetric, NoveltyMetric, UniquenessMetric, ObeyLipinskiMetric, CountsMetric, DockScoreMetric
run_time = now()
valid_evaluator = Evaluator([InputIdsMetric(), DumpValidResults(f"./assert/example/{run_time}/valid.pkl")])
test_evaluator = Evaluator([ValidityMetric(), NoveltyMetric(), UniquenessMetric(),
                            ObeyLipinskiMetric(), CountsMetric(), DockScoreMetric(),
                            DumpTestResults(f"./assert/example/{run_time}/test.pkl")])

runner = Runner(
    model = model,
    train_data_loader = train_dataloader,
    valid_data_loader = None,
    test_data_loader = test_dataloader,
    valid_evaluator = valid_evaluator,
    test_evaluator = test_evaluator,
    epochs = cfg.training.epochs,
    cfg = cfg
)
runner.train()
