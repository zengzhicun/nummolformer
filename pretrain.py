import pickle

import os

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer
from wall_e import (Runner, load_cfg, Evaluator, registry, BaseMapDataset,
                   BaseMetric, DumpResults, BaseModel,
                   now)

# from model.NumFormerDecoder import NumMolDecoder
from model.nummolformer import NumMolFormer


cfg = load_cfg("pretrain.yaml")

# 18M
dataset = BaseMapDataset(
    data_source = "dataset/frag_27/18m/"
)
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

causal_mask = ~torch.tril(torch.ones(cfg.model.max_length, cfg.model.max_length)).bool().unsqueeze(0)


def pad_sequence_left(sequences, batch_first=True, padding_value=0):
    reversed_sequences = [seq.flip(0) for seq in sequences]
    padded = pad_sequence(
        reversed_sequences,
        batch_first=batch_first,
        padding_value=padding_value
    )
    return padded.flip(1)


def collect_fn_train(batch):
    counts = [item["counts"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]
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

    seq_len = attention_mask.shape[1]
    combined_mask = causal_mask[: , : seq_len, : seq_len] | attention_mask.unsqueeze(1)

    ans = {
        "input_ids": input_ids[ : , : -1],
        "label_ids": input_ids[ : , 1 : ],
        "input_numerics": numerics[ : , : -1],
        "label_numerics": numerics[ : , 1 : ],
        "attention_mask": combined_mask[ : , : -1, : -1],
    }

    return ans


def collect_fn_test(batch):
    counts = [item["counts"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]
    smiles = [item["smiles"] for item in batch]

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
        "smiles": smiles,
        "counts": counts
    }

    return ans


data_loader_args = {
    "batch_size": cfg.training.batch_size,
    "num_workers": 8,
    "pin_memory": True,
    "prefetch_factor": 8,
}
train_dataloader = dataset.get_batch_loader(
    split="train",
    shuffle = False,
    collate_fn = collect_fn_train,
    **data_loader_args
)
valid_dataloader = dataset.get_subset("valid", 512).get_batch_loader(
    shuffle = False,
    collate_fn = collect_fn_train,
    **data_loader_args
)
test_dataloader = dataset.get_subset("test", 2048).get_batch_loader(
    shuffle = False,
    collate_fn = collect_fn_test,
    batch_size = 24
)

model_cfg = {"vocab_n": len(tokenizer)} | dict(cfg.model)
model = BaseModel.from_cfg(model_cfg)


class InputIdsMetric(BaseMetric):
    def process(self, data_batch: dict, data_samples: dict) -> None:
        pred_ids = data_samples.get("logits_ids")
        ground_ids = data_batch.get("label_ids")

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
        pred_ids = predictions["logits_ids"]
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


from metric.all import ValidityMetric, NoveltyMetric, UniquenessMetric, ObeyLipinskiMetric, CountsMetric, QEDMetric, SAMetric, AllRightMetric, CanRightMetric
run_time = now()
valid_evaluator = Evaluator([InputIdsMetric(), DumpValidResults(f"./assert/example/{run_time}/valid.pkl")])
test_evaluator = Evaluator([ValidityMetric(), NoveltyMetric(), UniquenessMetric(),
                            ObeyLipinskiMetric(), CountsMetric(),QEDMetric(), SAMetric(),AllRightMetric(), CanRightMetric(),
                            DumpTestResults(f"./test.pkl")])

runner = Runner(
    model = model,
    train_data_loader = train_dataloader,
    valid_data_loader = valid_dataloader,
    test_data_loader = test_dataloader,
    valid_evaluator = valid_evaluator,
    test_evaluator = test_evaluator,
    epochs = cfg.training.epochs,
    cfg = cfg
)
print(runner.train())
