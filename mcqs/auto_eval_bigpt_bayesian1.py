import ujson as json
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Automatically run MCQA evaluation")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the input JSONL data file")
    parser.add_argument("--out_path", type=str, required=True, help="Path to the output JSONL file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", 
                        help="Device to run the model on (cuda/cpu)")
    return parser.parse_args()

def reverse_words(s: str) -> str:
    return " ".join(s.split()[::-1])

@torch.inference_mode()
def average_logp(prompt: str, resp: str, tok, model) -> float:
    """
    log p(resp | prompt) / |resp|
    """
    pr_ids  = tok.encode(prompt, add_special_tokens=False)
    rsp_ids = tok.encode(resp,   add_special_tokens=False)

    ids = torch.tensor([pr_ids + rsp_ids], device=model.device)
    logits = model(ids).logits
    log_soft = torch.log_softmax(logits[:, :-1, :], -1)

    start = len(pr_ids) - 1
    tgt   = torch.tensor(rsp_ids, device=model.device)
    lp    = log_soft[0, start : start + len(rsp_ids), :].gather(1, tgt[:, None])
    return lp.sum().item() / len(rsp_ids)

def average_logp_bayesian1(prompt: str, resp: str, tok, model) -> float:
    """
    Efficient version: computes (log p(resp | prompt) + log p(prompt) - log p(resp)) / |resp+prompt|
    """
    with torch.no_grad():
        # Encode prompt and response
        pr_ids = tok.encode(prompt, add_special_tokens=False)
        rsp_ids = tok.encode(resp, add_special_tokens=False)
        input_ids = torch.tensor([pr_ids + rsp_ids], device=model.device)
        
        # Model forward once
        logits = model(input_ids).logits
        
        # log probabilities
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)  # (batch_size=1, seq_len-1, vocab_size)
        
        # Prepare target ids (next-token targets)
        targets = torch.tensor(pr_ids + rsp_ids, device=model.device)[1:]  # shift left
        
        # Gather log probs
        gathered_log_probs = log_probs.squeeze(0).gather(1, targets.unsqueeze(-1)).squeeze(-1)  # (seq_len-1,)
        
        # Now split:
        len_pr = len(pr_ids)
        len_rsp = len(rsp_ids)

        # Calculate each part:
        lp_prompt = gathered_log_probs[:len_pr-1].sum()      # p(prompt)
        lp_resp_given_prompt = gathered_log_probs[len_pr-1 : len_pr-1+len_rsp].sum()  # p(resp | prompt)

        rsp_ids_tensor = torch.tensor([rsp_ids], device=model.device)
        logits_resp = model(rsp_ids_tensor).logits
        log_probs_resp = torch.log_softmax(logits_resp[:, :-1, :], dim=-1)
        targets_resp = torch.tensor(rsp_ids[1:], device=model.device)
        lp_resp = log_probs_resp.squeeze(0).gather(1, targets_resp.unsqueeze(-1)).squeeze(-1).sum()

    # Final score
    score = (lp_resp_given_prompt + lp_prompt - lp_resp) / len(input_ids[0])
    return score.item()


def judge(pred_idx, ans_idx):
    return pred_idx == ans_idx

def collect_choices(ex):
    keys = [k for k in ex if k.startswith("choice")]
    keys.sort(key=lambda k: int(k[6:]))
    return [ex[k].strip() for k in keys]

def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)

    print(f"Loading model from {args.model_path}...")
    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = (
        AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
        .to(args.device)
        .eval()
    )

    fwd_ok = bwd_ok = cmb_ok = tot = 0

    with Path(args.data_path).open() as f_in, Path(args.out_path).open("w") as f_out:
        for line in tqdm(f_in, desc="Processing samples"):
            ex       = json.loads(line)
            q        = ex["question"].strip()
            ans      = int(ex["answer"])
            choices  = collect_choices(ex)
            num_c    = len(choices)

            # ---------- forward ----------
            fwd_scores = [average_logp(q, c, tok, model) for c in choices]
            fwd_pred   = fwd_scores.index(max(fwd_scores)) + 1

            # ---------- backward ----------
            bwd_scores = [
                average_logp_bayesian1(reverse_words(c), reverse_words(q), tok, model)
                for c in choices
            ]
            bwd_pred = bwd_scores.index(max(bwd_scores)) + 1

            # ---------- combined ----------
            cmb_scores = [fwd_scores[i] + bwd_scores[i] for i in range(num_c)]
            cmb_pred   = cmb_scores.index(max(cmb_scores)) + 1

            fwd_ok += judge(fwd_pred, ans)
            bwd_ok += judge(bwd_pred, ans)
            cmb_ok += judge(cmb_pred, ans)
            tot    += 1

            json.dump(
                {
                    "answer": ans,
                    **{f"forward_input{i}": f"{q} {c}"           for i, c in enumerate(choices, 1)},
                    **{f"forward_input{i}_score": s              for i, s in enumerate(fwd_scores, 1)},
                    "forward_prediction_max":       fwd_pred,
                    "forward_prediction_judgement": judge(fwd_pred, ans),

                    **{f"backward_input{i}": reverse_words(f"{q} {c}") for i, c in enumerate(choices, 1)},
                    **{f"backward_input{i}_score": s             for i, s in enumerate(bwd_scores, 1)},
                    "backward_prediction_max":      bwd_pred,
                    "backward_prediction_judgement": judge(bwd_pred, ans),

                    **{f"combined_input{i}_score": s             for i, s in enumerate(cmb_scores, 1)},
                    "combined_prediction_max":      cmb_pred,
                    "combined_prediction_judgement": judge(cmb_pred, ans),
                },
                f_out,
            )
            f_out.write("\n")

    print("\nEvaluation completed!")
    print(f"Total samples       : {tot}")
    print(f"Forward  accuracy   : {fwd_ok / tot:.2%}")
    print(f"Backward accuracy   : {bwd_ok / tot:.2%}")
    print(f"Combined accuracy   : {cmb_ok / tot:.2%}")

if __name__ == "__main__":
    main()
