# quick_eval.py — mini ewaluacja BASE vs FT z BGE-rerankerem
import json, argparse, textwrap, torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM
from FlagEmbedding import FlagReranker

def load_llm(path, peft):
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    if peft:
        model = AutoPeftModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype=torch.float16, quantization_config=bnb)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype=torch.float16, quantization_config=bnb)
    model.config.use_cache = True
    model.eval()
    return tok, model

@torch.no_grad()
def answer(tok, model, q, max_new_tokens=240):
    prompt = f"### Polecenie:\n{q}\n\n### Odpowiedź:"
    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)

def to_scalar(x):
    # BGE może zwrócić float, listę lub np.ndarray
    if isinstance(x, (list, tuple)) and len(x) > 0:
        x = x[0]
    if isinstance(x, np.ndarray):
        x = x.item() if x.size == 1 else x[0].item()
    return float(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_file", default="eval.jsonl")
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--ft_model", required=True)
    args = ap.parse_args()

    reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    tok0, m0 = load_llm(args.base_model, peft=False)
    tok1, m1 = load_llm(args.ft_model, peft=True)

    rows = [json.loads(l) for l in open(args.eval_file, encoding="utf-8")]
    qs = [r["q"] for r in rows]
    golds = [r["gold"] for r in rows]

    # odpowiedzi batchowo (dla prostoty nadal pętla, ale możesz zrównoleglić)
    base_pred, ft_pred = [], []
    for q in qs:
        base_pred.append(answer(tok0, m0, q))
        ft_pred.append(answer(tok1, m1, q))

    # scoring — batchowo dla szybkości
    base_pairs = list(zip(base_pred, golds))
    ft_pairs   = list(zip(ft_pred, golds))

    base_scores = reranker.compute_score(base_pairs, normalize=True)
    ft_scores   = reranker.compute_score(ft_pairs, normalize=True)

    # ujednolicenie do list[float]
    base_scores = [to_scalar(s) for s in (base_scores if isinstance(base_scores, (list, tuple, np.ndarray)) else [base_scores])]
    ft_scores   = [to_scalar(s) for s in (ft_scores   if isinstance(ft_scores,   (list, tuple, np.ndarray)) else [ft_scores])]

    s0 = s1 = 0.0
    for i, (q, g, a0, a1, sc0, sc1) in enumerate(zip(qs, golds, base_pred, ft_pred, base_scores, ft_scores), 1):
        print(f"\n[{i}] {q}")
        print("GOLD:", g)
        print("BASE:", textwrap.shorten(a0, width=220, placeholder=" ..."))
        print(" FT :", textwrap.shorten(a1, width=220, placeholder=" ..."))
        print(f"SCORE  base={sc0:.3f}   ft={sc1:.3f}   Δ={sc1-sc0:+.3f}")
        s0 += sc0; s1 += sc1

    n = len(rows)
    print(f"\n=== AVG SCORE ===   base={s0/n:.3f}   ft={s1/n:.3f}   Δ={(s1-s0)/n:+.3f}")

if __name__ == "__main__":
    main()
