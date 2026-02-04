import torch
from torch.nn import functional as F

@torch.no_grad()
def stochastic_sample_with_decode(
        model,
        input_ids,
        input_numerics,
        pocket_embed,
        attention_mask,
        tokenizer,
        max_length=256,
        eos_token_id=None,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        early_stopping=True,
        **kwargs
):
    outputs = stochastic_beam_search(
        model=model,
        input_ids=input_ids,
        input_numerics=input_numerics,
        pocket_embed = pocket_embed,
        attention_mask=attention_mask,
        vocab_size = len(tokenizer),
        max_length=max_length,
        eos_token_id=eos_token_id,
        num_beams = 3,
        temperature=temperature,
        early_stopping=early_stopping,
        **kwargs
    )

    generated_ids = outputs['generated_ids']
    generated_numerics = outputs['generated_numerics']

    outputs = generate_decode(generated_ids, tokenizer)
    outputs['generated_numerics'] = generated_numerics
    outputs['generated_ids'] = generated_ids

    return outputs


def generate_decode(generated_ids, tokenizer):
    smiles = []
    for i in range(generated_ids.size(0)):
        ids = generated_ids[i]
        smiles_ids_list, smiles_ids_index = extract_between_a_and_b(
            ids.tolist(),
            tokenizer.convert_tokens_to_ids("[SMILES]"),
            tokenizer.convert_tokens_to_ids("[/SMILES]")
        )
        smiles_i = tokenizer.decode(smiles_ids_list)

        smiles.append(smiles_i)

    return dict(smiles = smiles, tkns = tokenizer.batch_decode(generated_ids.tolist()))


def extract_between_a_and_b(lst, a, b):
    try:
        start_index = lst.index(a)
    except ValueError:
        return [], (0, 0)

    remaining = lst[start_index + 1:]
    try:
        offset = remaining.index(b)
        end_index = start_index + 1 + offset
        return lst[start_index + 1 : end_index], (start_index + 1, end_index)
    except ValueError:
        return [], (0, 0)


def stochastic_beam_search(
        model,
        input_ids,
        input_numerics,
        attention_mask,
        vocab_size,
        pocket_embed = None,
        max_length=512,
        eos_token_id=None,
        num_beams=2,
        early_stopping=True,
        temperature=1,
):
    batch_size = input_ids.size(0)
    seq_len = input_ids.size(1)
    device = input_ids.device

    input_ids = input_ids.repeat_interleave(num_beams, dim=0)
    input_numerics = input_numerics.repeat_interleave(num_beams, dim=0)
    attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)
    if pocket_embed is not None:
        pocket_embed = pocket_embed.repeat_interleave(num_beams, dim=0)

    beam_scores = torch.zeros((batch_size * num_beams,), dtype=torch.float, device=device)
    generated = input_ids
    done = torch.zeros((batch_size * num_beams,), dtype=torch.bool, device=device)

    for step in range(max_length - seq_len):
        current_len = generated.size(1)
        print(current_len)

        outputs = model.forward(
            input_ids=generated,
            input_numerics=input_numerics[:, :current_len],
            attention_mask=attention_mask[:, :current_len],
            pocket_embed = pocket_embed,
        )
        next_logits = outputs['pred_ids'][:, -1, :]

        if eos_token_id is not None:
            next_logits[done, :] = -float('inf')
            next_logits[done, eos_token_id] = 0

        u = torch.rand_like(next_logits).clamp(min=1e-10, max=1.0)
        gumbel_noise = -torch.log(-torch.log(u))
        perturbed_logits = next_logits + temperature * gumbel_noise


        log_probs = F.log_softmax(perturbed_logits, dim=-1)

        candidate_scores = beam_scores.unsqueeze(1) + log_probs
        candidate_scores = candidate_scores.view(batch_size, num_beams * vocab_size)

        top_scores, top_indices = torch.topk(candidate_scores, num_beams, dim=1)
        beam_indices = top_indices // vocab_size
        token_indices = top_indices % vocab_size

        beam_scores = top_scores.view(-1)
        generated = generated.view(batch_size, num_beams, -1)
        generated = generated.gather(
            1,
            beam_indices.unsqueeze(-1).expand(-1, -1, generated.size(-1))
        )
        generated = generated.view(batch_size * num_beams, -1)
        generated = torch.cat([generated, token_indices.view(-1, 1)], dim=1)

        new_numerics = torch.zeros_like(token_indices.view(-1, 1))
        input_numerics = torch.cat([input_numerics, new_numerics], dim=1)
        new_attention = torch.ones_like(token_indices.view(-1, 1))
        attention_mask = torch.cat([attention_mask, new_attention], dim=1)

        if eos_token_id is not None:
            eos_hit = token_indices.view(-1) == eos_token_id
        done = done | eos_hit
        if early_stopping and done.all():
            break

    beam_scores = beam_scores.view(batch_size, num_beams)
    _, best_indices = beam_scores.max(dim=1)
    best_sequences = generated.view(batch_size, num_beams, -1)[
        torch.arange(batch_size, device=device), best_indices
    ]
    return dict(
        generated_ids=best_sequences,
        generated_numerics=input_numerics
    )
