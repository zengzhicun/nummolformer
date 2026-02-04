import copy
from typing import Any
import torch
import rdkit
from rdkit import Chem
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer
from wall_e import (Runner, load_cfg, Evaluator, registry, BaseMapDataset,
                   BaseMetric, DumpResults, BaseModel,
                   now)
from model.SFT import NumMolDecoderSFT
from model.sample import stochastic_sample_with_decode

# from model import NumFormerDecoder
# from generate import stochastic_sample_with_decode

import os

from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from dock import get_scores
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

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
        "pocket_pdb_path": pocket_pdb_path
    }

    return ans


def collect_fn_frag18m(batch):
    """
    collate_fn for large 18M fragment dataset without pocket information.
    Only builds the inputs needed by the generative model:
    `input_ids`, `input_numerics`, `attention_mask`.
    """
    counts = [item["counts"] for item in batch]
    input_ids = [item["input_ids"] for item in batch]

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
    }
    return ans


def likelihood(model, pocket_embed, seqs, numbers):
    nll_loss = nn.NLLLoss(reduction="none")
    ce_loss = nn.CrossEntropyLoss()
    seqs = seqs.cuda()
    numbers = numbers.cuda()
    outputs = model(seqs[:, :-1], numbers[:, :-1], pocket_embed = pocket_embed)
    log_probs = outputs["logits_ids"].log_softmax(dim=2)

    loss = ce_loss(log_probs.reshape(-1, log_probs.shape[-1]), seqs[:, 1:].reshape(-1))
    return loss


def memory_update(memory, smiles, scores, seqs, nums):
    seqs_list = [seqs[i] for i in range(len(smiles))]
    nums_list = [nums[i] for i in range(len(smiles))]
    main_scores = [score[0] for score in scores]
    docking_scores = [score[1] for score in scores]
    qed_scores = [score[2] for score in scores]
    sa_scores = [score[3] for score in scores]

    for i in range(len(smiles)):
        new_data = pd.DataFrame({"smiles": smiles[i], "scores": main_scores[i],
                                 "docking_scores": docking_scores[i], "qed_scores": qed_scores[i],
                                 "sa_scores": sa_scores[i],
                                 "seqs": [seqs_list[i]], "numbers": [nums_list[i]]})
        memory = pd.concat([memory, new_data], ignore_index=True, sort=False)

    memory = memory.drop_duplicates(subset=["smiles"])
    memory = memory.sort_values('scores', ascending=False)
    memory = memory.reset_index(drop=True)
    if len(memory) > memory_size:
        memory = memory.head(memory_size)

    if replay > 0:
        s = min(len(memory), replay)
        experience = memory.head(5 * replay).sample(s)
        experience = experience.reset_index(drop=True)
        smiles += list(experience["smiles"])
        main_scores += list(experience["scores"])
        for index in experience.index:
            seqs = torch.cat((seqs, torch.tensor(experience.loc[index, "seqs"], dtype=torch.long).view(1, -1).cuda()),
                             dim=0)
            nums = torch.cat(
                (nums, torch.tensor(experience.loc[index, "numbers"], dtype=torch.float).view(1, -1).cuda()), dim=0)

    return memory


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

def filter_smiles(smiles_list, predicted_seqs):
    valid_smiles = []
    valid_seqs = []
    for i in range(len(smiles_list)):
        smiles = smiles_list[i]
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                valid_smiles.append(smiles)
                valid_seqs.append(predicted_seqs[i])
        except Exception as e:
            print(f"Error processing SMILES {smiles}: {e}")

    validity = len(valid_smiles) / len(smiles_list)
    print(validity)
    return valid_smiles, valid_seqs

def filter_smiles_by_scores(smiles, scores, baseline, seqs, nums):
    filtered_smiles = []
    filtered_scores = []

    filtered_seqs = []
    filtered_nums = []
    for i in range(len(smiles)):
        if scores[i][0] > (baseline * 0.9):
            filtered_smiles.append(smiles[i])
            filtered_scores.append(scores[i])
            filtered_seqs.append(seqs[i])
            nums_should = nums[i, :]
            non_numerics_nums = torch.zeros((len(seqs[i]) - len(nums_should), ))
            nums_true = torch.concat((nums_should, non_numerics_nums.cuda()), dim = 0)
            filtered_nums.append(nums_true.cpu().numpy())

    return filtered_smiles, filtered_scores, filtered_seqs, filtered_nums


if __name__ == "__main__":
    memory_size = 100
    replay = 0
    sigma = 100
    n_steps = 1000
    batch_size = 32
    # 探索概率：以该概率从 18M 数据集中随机采样分子作为输入
    explore_prob = 0.1

    import esm
    from wall_e import freeze_network

    os.environ["TORCH_HOME"] = "/root/private_data/user/zzc/"
    esm2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    freeze_network(esm2)
    esm2 = esm2.cuda()
    alphabet = alphabet
    batch_converter = alphabet.get_batch_converter()
    esm2.eval()

    cfg = load_cfg("rl_finetune.yaml")

    dataset = BaseMapDataset(
        data_source="dataset/pocket_ligand/100k/"
    )
    test_dataloader = dataset.get_batch_loader(
        split='test',
        shuffle=False,
        collate_fn=collect_fn_test,
        batch_size=1,
        num_workers=8,
        pin_memory=True
    )

    # 大规模 18M 结构库，用于随机探索
    frag18m_dataset = BaseMapDataset(
        data_source="dataset/frag_27/18m/"
    )
    frag18m_dataloader = frag18m_dataset.get_batch_loader(
        split="train",
        shuffle=True,
        collate_fn=collect_fn_frag18m,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True
    )
    frag18m_iter = iter(frag18m_dataloader)


    time_flag = now()
    for i, data in enumerate(test_dataloader):
        smiles_label = data["smiles"]

        model_cfg = {"vocab_n": len(tokenizer)} | dict(cfg.model)
        model = BaseModel.from_cfg(model_cfg)
        from omegaconf import OmegaConf

        # checkpoint = OmegaConf.select(cfg, 'model.checkpoint', default=None)
        # print(checkpoint)
        # model.load_checkpoint(checkpoint)

        prior = model
        agent = copy.deepcopy(model)

        writer = SummaryWriter(f"tensorboard/{now()}")
        writer.add_text("configs", str(cfg))

        for param in prior.parameters():
            param.requires_grad = False
        prior.eval()

        optimizer = optim.AdamW(agent.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        agent.eval()

        pocket = data['pocket'][0]

        input_ids = data['input_ids'].cuda()
        input_numerics = data['input_numerics'].cuda()
        attention_mask = data['attention_mask'].cuda()
        prot_file = os.path.join('./dataset/pocket_ligand/pdbqt', data['pocket_pdb_path'][0] + 'qt')
        receptor_name = data['pocket_pdb_path'][0].split('/')[0]

        pocket_embed = ems2_run(
            esm2, batch_converter, alphabet, [pocket]
        )

        # 基于已知活性分子的基础输入（利用口袋-配体数据集）
        input_ids = input_ids.expand(batch_size, -1)
        input_numerics = input_numerics.expand(batch_size, -1)
        attention_mask = attention_mask.expand(batch_size, -1)
        base_input_ids = input_ids
        base_input_numerics = input_numerics
        base_attention_mask = attention_mask
        raw_pocket_embed = pocket_embed
        print(input_ids.shape)
        memory = pd.DataFrame(
            columns=["smiles", "scores", "docking_scores", "qed_scores", "sa_scores", "seqs", "numbers"]
        )
        receptor_dir = f"./docking/{time_flag}/{receptor_name}"
        os.makedirs(receptor_dir, exist_ok=True)
        print(f"{prot_file=}, {receptor_name=}, {receptor_dir=}")

        scores = get_scores(
            smiles_label,
            receptor_file=prot_file,
            receptor_dir=f'{receptor_dir}',
            n_process=1
        )
        print(scores)
        baseline_score = scores[0][0]


        for step in tqdm(range(n_steps)):
            # 按概率从 18M 数据集中随机采样分子作为输入，实现探索
            use_explore = np.random.rand() < explore_prob
            if use_explore:
                frag_batch = next(frag18m_iter)

                cur_input_ids = frag_batch["input_ids"].cuda()
                cur_input_numerics = frag_batch["input_numerics"].cuda()
                cur_attention_mask = frag_batch["attention_mask"].cuda()
                pocket_embed_step = raw_pocket_embed.expand(cur_input_ids.shape[0], -1, -1)
            else:
                cur_input_ids = base_input_ids
                cur_input_numerics = base_input_numerics
                cur_attention_mask = base_attention_mask
                pocket_embed_step = raw_pocket_embed.expand(batch_size, -1, -1)

            outputs = stochastic_sample_with_decode(
                model=agent,
                input_ids=cur_input_ids,
                input_numerics=cur_input_numerics,
                pocket_embed=pocket_embed_step,
                attention_mask=cur_attention_mask,
                tokenizer = tokenizer,
                eos_token_id = eos_idx,
                max_length=384,
                temperature=2.2,
                num_beams=5
            )
            pred_smiles = outputs["smiles"]
            predicted_seqs = outputs["better_ids"]

            pred_smiles, predicted_seqs = filter_smiles(pred_smiles, predicted_seqs)
            print(pred_smiles)

            if len(pred_smiles) > 0:
                scores = get_scores(
                    pred_smiles,
                    receptor_file=prot_file,
                    receptor_dir=f'{receptor_dir}' + f'/{step}',
                    n_process=4
                )
            else:
                scores = []

            dock_scores = [score[1] for score in scores]
            print(dock_scores)
            main_scores = [score[0] for score in scores]
            print(main_scores)
            writer.add_scalar('Mean score ' + str(receptor_name), np.mean(main_scores), step)

            pred_smiles, scores, predicted_seqs, predicted_numbers = filter_smiles_by_scores(
                pred_smiles,
                scores,
                baseline_score,
                predicted_seqs,
                cur_input_numerics
            )

            memory = memory_update(memory, pred_smiles, scores, predicted_seqs, predicted_numbers)
            if len(memory) > 0:
                print(len(memory))

            thed = 32
            if len(memory) >= thed and memory['scores'].iloc[0] > 0.6 and memory['scores'].iloc[thed-1] > 0.4:
                top_experience = memory.head(thed)

                x = [torch.tensor(seq, dtype=torch.long) for seq in top_experience["seqs"]]
                y = [torch.tensor(num, dtype=torch.float) for num in top_experience["numbers"]]
                exp_seqs = pad_sequence_left(x, batch_first=True, padding_value=pad_idx)
                exp_nums = pad_sequence_left(y, batch_first=True, padding_value=-1.0)

                pocket_embed_for_update = raw_pocket_embed.expand(exp_seqs.shape[0], -1, -1)
                prior_likelihood = likelihood(prior, pocket_embed_for_update,
                                              exp_seqs, exp_nums)

                agent_likelihood = likelihood(agent, pocket_embed_for_update,
                                              exp_seqs, exp_nums)

                main_scores = [score for score in top_experience["scores"]]
                main_scores = torch.tensor(np.array(main_scores)).cuda()
                loss = torch.pow(sigma * main_scores - (prior_likelihood - agent_likelihood), 2)
                loss = loss.mean()
                print(f"Step {step}, Loss: {loss.item()}, Main Score: {np.mean(main_scores.cpu().numpy())}")

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            writer.add_scalar('top-100', np.mean(np.array(memory['scores'][:100])), step)
            if step % 10 == 0:
                memory.to_csv(f'{receptor_dir}' + f"/step{step}.csv")
            if len(memory) > 100:
                if memory.loc[60, 'scores'] > 0.64 or (step >= 120 and memory.loc[100, 'scores'] > 0.56):
                    break
            torch.cuda.empty_cache()

        memory.to_csv(receptor_dir + f"/final.csv")
