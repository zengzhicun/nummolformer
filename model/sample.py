import torch
from torch.nn import functional as F


@torch.no_grad()
def stochastic_sample_with_decode(
        model,
        input_ids,
        input_numerics,
        attention_mask,
        pocket_embed,
        tokenizer,
        max_length,
        eos_token_id=None,

        temperature=1.0,
        num_beams=3,
        early_stopping=True,
        **kwargs
) -> dict:

    print(num_beams)
    outputs = stochastic_beam_search(
        model=model,
        input_ids=input_ids,
        input_numerics=input_numerics,
        pocket_embed = pocket_embed,
        attention_mask=attention_mask,
        vocab_size = len(tokenizer),
        max_length=max_length,
        eos_token_id=eos_token_id,
        num_beams = num_beams,
        temperature=temperature,
        early_stopping=early_stopping,
        **kwargs
    )

    generated_ids = outputs['generated_ids']
    generated_numerics = outputs['generated_numerics']

    outputs_decoded = generate_decode(generated_ids, tokenizer)
    outputs_decoded['generated_numerics'] = generated_numerics
    outputs_decoded['generated_ids'] = generated_ids

    outputs = {**outputs, **outputs_decoded}
    print(outputs.keys())

    return outputs


def gather_beam_states(states, beam_indices, batch_size, num_beams):

    gather_indices = (
        beam_indices + (torch.arange(batch_size, device=beam_indices.device) * num_beams).unsqueeze(1)
    ).view(-1) 

    new_states = []
    for layer_state in states:
        new_layer_state = tuple(
            x.index_select(0, gather_indices)
            for x in layer_state
        )
        new_states.append(new_layer_state)
    return new_states


def stochastic_beam_search(
        model,
        input_ids,
        input_numerics,
        attention_mask,
        vocab_size,
        pocket_embed,
        max_length,
        eos_token_id,
        num_beams,
        early_stopping,
        temperature,
        *args,
        **kwargs
):
    batch_size = input_ids.size(0)
    seq_len = input_ids.size(1)
    device = input_ids.device


    input_ids = input_ids.repeat_interleave(num_beams, dim=0)
    input_numerics = input_numerics.repeat_interleave(num_beams, dim=0)
    attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)


    beam_scores = torch.zeros((batch_size * num_beams,), dtype=torch.float, device=device)
    generated_ids = input_ids
    done = torch.zeros((batch_size * num_beams,), dtype=torch.bool, device=device)
    if pocket_embed is not None:
        pocket_embed = pocket_embed.repeat_interleave(num_beams, dim=0)


    past_key_values = None
    past_key_values_2 = None

    for step in range(max_length - seq_len):
        current_len = generated_ids.size(1)
        # print(current_len)
        # cur_input_ids = generated_ids
        # cur_input_numerics = input_numerics[:, :current_len]
        # cur_attention_mask = attention_mask[:, :current_len]


        if past_key_values is None:

            cur_input_ids = generated_ids
            cur_input_numerics = input_numerics[:, :current_len]
            cur_attention_mask = attention_mask[:, :current_len]
        else:

            cur_input_ids = generated_ids[:, -1:]
            cur_input_numerics = input_numerics[:, -1:]
            cur_attention_mask = attention_mask

        try:
            outputs = model.forward(
                input_ids=cur_input_ids,
                input_numerics=cur_input_numerics,
                attention_mask=cur_attention_mask,
                pocket_embed = pocket_embed,
                past_key_values = past_key_values,
                past_key_values_2 = past_key_values_2
            )
        except Exception as e:
            None
        next_logits = outputs['logits_ids'][:, -1, :]
        next_past_key_values = outputs['past_key_values']
        next_past_key_values_2 = outputs['past_key_values_2']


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
        generated_ids = generated_ids.view(batch_size, num_beams, -1)
        generated_ids = generated_ids.gather(
            1,
            beam_indices.unsqueeze(-1).expand(-1, -1, generated_ids.size(-1))
        )
        generated_ids = generated_ids.view(batch_size * num_beams, -1)
        generated_ids = torch.cat([generated_ids, token_indices.view(-1, 1)], dim=1)

        if past_key_values is not None:
            next_past_key_values = gather_beam_states(next_past_key_values, beam_indices, batch_size, num_beams)
        if past_key_values_2 is not None:
            next_past_key_values_2 = gather_beam_states(next_past_key_values_2, beam_indices, batch_size, num_beams)
        past_key_values = next_past_key_values
        past_key_values_2 = next_past_key_values_2

        new_numerics = torch.zeros_like(token_indices.view(-1, 1))
        input_numerics = torch.cat([input_numerics, new_numerics], dim=1)
        new_attention = torch.zeros_like(token_indices.view(-1, 1))
        attention_mask = torch.cat([attention_mask, new_attention], dim=1)

        if eos_token_id is not None:
            eos_hit = token_indices.view(-1) == eos_token_id
            done = done | eos_hit
            if early_stopping and done.all():
                break

    beam_scores = beam_scores.view(batch_size, num_beams)
    _, best_indices = beam_scores.max(dim=1)
    best_sequences = generated_ids.view(batch_size, num_beams, -1)[
        torch.arange(batch_size, device=device), best_indices
    ]
    return dict(
        model_outputs = outputs,
        generated_ids=best_sequences,
        generated_numerics=input_numerics
    )

def generate_decode(generated_ids, tokenizer):
    smiles = []
    unique_ids_list = []
    for i in range(generated_ids.size(0)):
        ids = generated_ids[i]
        smiles_ids_list, smiles_ids_index = extract_between_a_and_b(
            ids.tolist(),
            tokenizer.convert_tokens_to_ids("[SMILES]"),
            tokenizer.convert_tokens_to_ids("[/SMILES]")
        )
        unique_i = ids.tolist()[: smiles_ids_index[1]+1]
        smiles_i = tokenizer.decode(smiles_ids_list)

        unique_ids_list.append(unique_i)
        smiles.append(smiles_i)

    return dict(better_ids = unique_ids_list, smiles = smiles, tkns = tokenizer.batch_decode(generated_ids.tolist()))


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


def greedy_search(
        model,
        input_ids,
        input_numerics,
        attention_mask,
        pocket_embed,
        max_length,
        eos_token_id,
        early_stopping,
        **kwargs
):
    batch_size = input_ids.size(0)
    seq_len = input_ids.size(1)
    device = input_ids.device

    generated_ids = input_ids
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    past_key_values = None
    past_key_values_2 = None

    input_numerics_current = input_numerics
    attention_mask_current = attention_mask

    for step in range(max_length - seq_len):
        # Prepare input for this step
        if past_key_values is None:
            # First step: use entire input sequence
            cur_input_ids = generated_ids
            cur_input_numerics = input_numerics_current
            cur_attention_mask = attention_mask_current
        else:
            # Subsequent steps: use only last token
            cur_input_ids = generated_ids[:, -1:]
            cur_input_numerics = input_numerics_current[:, -1:]
            cur_attention_mask = attention_mask_current

        # cur_input_ids = generated_ids
        # cur_input_numerics = input_numerics_current
        # cur_attention_mask = attention_mask_current
        
        outputs = model.forward(
            input_ids=cur_input_ids,
            input_numerics=cur_input_numerics,
            attention_mask=cur_attention_mask,
            pocket_embed=pocket_embed,
            past_key_values=past_key_values,
            past_key_values_2=past_key_values_2
        )

        next_logits = outputs['logits_ids'][:, -1, :]

        past_key_values = outputs.get('past_key_values', None)
        past_key_values_2 = outputs.get('past_key_values_2', None)


        if eos_token_id is not None:

            next_logits[done, :] = -float('inf')
            next_logits[done, eos_token_id] = 0


        next_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)

        generated_ids = torch.cat([generated_ids, next_tokens], dim=-1)

        new_numerics = torch.zeros(batch_size, 1,
                                   device=device, dtype=input_numerics.dtype)
        input_numerics_current = torch.cat([input_numerics_current, new_numerics], dim=1)

        new_attention = torch.zeros(batch_size, 1, device=device, dtype=attention_mask.dtype)
        attention_mask_current = torch.cat([attention_mask_current, new_attention], dim=1)

        if eos_token_id is not None:
            eos_hit = next_tokens.view(-1) == eos_token_id
            done = done | eos_hit
            if early_stopping and done.all():
                break

    return dict(
        generated_ids=generated_ids,
        generated_numerics=input_numerics_current
    )
