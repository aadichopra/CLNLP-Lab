import torch

def translate_text(sentence: str, model, src_tok, tgt_tok, max_len: int = 50, device="cpu"):
    model.eval()
    src_ids = src_tok.encode(sentence, add_special_tokens=True)
    src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
    sos_id, eos_id = tgt_tok.vocab["<sos>"], tgt_tok.vocab["<eos>"]
    tgt_ids = [sos_id]
    with torch.no_grad():
        for _ in range(max_len):
            tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=device)
            logits = model(src_t, tgt_t)
            next_tok = int(logits[0, -1].argmax().item())
            tgt_ids.append(next_tok)
            if next_tok == eos_id:
                break
    return tgt_tok.decode(tgt_ids)
