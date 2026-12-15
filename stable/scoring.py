import torch

def exact_answer_id(tokenizer, answer):
    ids = tokenizer.encode(answer, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected exactly one token for {answer!r}, got {ids}")
    return int(ids[0])

def score_fields(logits, position, yes_id, no_id):
    # Keep the production float32 log-softmax arithmetic, including rounding.
    logp = torch.log_softmax(logits[0, position].float(), dim=-1)
    yes, no = logp[yes_id], logp[no_id]
    margin = yes - no
    return {"vqa_score": float(yes.exp()), "raw_p_yes": float(yes.exp()),
            "yesno_score": float(torch.sigmoid(margin)),
            "yesno_log_odds": float(margin), "logp_yes": float(yes), "logp_no": float(no)}
