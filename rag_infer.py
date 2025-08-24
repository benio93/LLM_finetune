# rag_infer.py — multi-index RAG: (dense retrieve z wielu encoderów) → merge → rerank (BGE) → kontekst → odpowiedź
import os
import json
import argparse
import textwrap
from typing import List, Dict, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM
import torch


# =========================
# Wczytanie wielu indeksów
# =========================

def load_indexes(index_dirs_csv: str):
    """
    Ładuje wiele indeksów FAISS. Każdy katalog musi zawierać:
    - faiss.index
    - docs.jsonl
    - meta.json (z kluczem 'embed_model')
    Zwraca listę krotek: (index, docs, meta, embedder)
    """
    bundles = []
    dirs = [p.strip() for p in index_dirs_csv.split(",") if p.strip()]
    if not dirs:
        raise ValueError("Podaj co najmniej jeden katalog z indeksem w --index_dirs")
    for d in dirs:
        idx_path = os.path.join(d, "faiss.index")
        docs_path = os.path.join(d, "docs.jsonl")
        meta_path = os.path.join(d, "meta.json")
        if not (os.path.exists(idx_path) and os.path.exists(docs_path) and os.path.exists(meta_path)):
            raise FileNotFoundError(f"Brakuje plików w {d} (wymagane: faiss.index, docs.jsonl, meta.json)")
        index = faiss.read_index(idx_path)
        docs = []
        with open(docs_path, "r", encoding="utf-8") as f:
            for line in f:
                docs.append(json.loads(line))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        embed_model = meta.get("embed_model")
        if not embed_model:
            raise ValueError(f"meta.json w {d} nie zawiera 'embed_model'")
        embedder = SentenceTransformer(embed_model)
        bundles.append((index, docs, meta, embedder))
    return bundles


# ======================================
# Dense retrieve dla pojedynczego bundla
# ======================================

def retrieve_from_bundle(index, docs, embedder, query: str, k: int) -> List[Tuple[Dict, float]]:
    """
    Zwraca top-k kandydatów (doc, score) z jednego indeksu.
    Dla e5/mpnet itp. dodajemy prefiks 'query:' (e5 go oczekuje; innym nie szkodzi).
    """
    q = embedder.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True)
    D, I = index.search(q, k)
    hits = []
    for rank, idx in enumerate(I[0]):
        if 0 <= idx < len(docs):
            score = float(D[0][rank])  # IP przy znormalizowanych = cos
            hits.append((docs[idx], score))
    hits.sort(key=lambda x: x[1], reverse=True)
    return hits


# ======================
# Reranker (cross-encoder)
# ======================

def load_reranker():
    """
    Lekki i szybki reranker (korzysta z GPU jeśli jest).
    """
    return FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)


def rerank(reranker, query: str, cand_docs: List[Dict], topn: int) -> List[Tuple[Dict, float]]:
    """
    Reranking całej puli kandydatów (po merge z wielu indeksów).
    Zwraca topn par (doc, score).
    """
    if not cand_docs:
        return []
    pairs = [(query, d.get("text", "")) for d in cand_docs]
    scores = reranker.compute_score(pairs, normalize=True)  # wyższy = lepszy
    order = np.argsort(scores)[::-1][:topn]
    return [(cand_docs[i], float(scores[i])) for i in order]


# =================
# Budowa kontekstu
# =================

def truncate_to_tokens(tok, text: str, max_tokens: int) -> str:
    """
    Tnie tekst do max_tokens (bez specjalnych tokenów).
    """
    ids = tok(text, add_special_tokens=False, truncation=True, max_length=max_tokens, return_tensors="pt")
    return tok.decode(ids["input_ids"][0], skip_special_tokens=True)


def pack_context(tok, hits: List[Tuple[Dict, float]], ctx_budget_tokens: int,
                 per_chunk_floor: int = 220, max_chunks: int = 2) -> str:
    """
    Układa kontekst z top-N trafień po rerankingu, pilnując budżetu tokenów.
    """
    if not hits:
        return ""
    top_hits = hits[:max_chunks]
    n = len(top_hits)
    per_chunk = max(per_chunk_floor, ctx_budget_tokens // max(1, n))

    ctx_parts = []
    used = 0
    for doc, score in top_hits:
        header = f"{doc.get('title','')}:".strip()
        body = (doc.get("text") or "").strip()
        header_tok = tok(header, add_special_tokens=False, return_tensors="pt")["input_ids"].shape[1] if header else 0
        budget_for_body = max(0, per_chunk - header_tok)
        trunc_body = truncate_to_tokens(tok, body, budget_for_body) if budget_for_body > 0 else ""
        piece = (f"{header}\n{trunc_body}".strip() if header else trunc_body)
        if piece:
            ctx_parts.append(piece)
        used += per_chunk
        if used >= ctx_budget_tokens:
            break
    return "\n\n".join(ctx_parts)


def make_prompt(question: str, context: str) -> str:
    return (
        f"### Pytanie:\n{question}\n\n"
        f"### Kontekst (fragmenty aktów prawnych):\n{context}\n\n"
        f"### Odpowiedź:"
    )


# ===========
# Model LLM
# ===========

def load_llm(model_path: str, use_peft: bool = True, fourbit: bool = True):
    """
    Ładuje tokenizer i model (Bielik z Twoim SFT/PEFT), opcjonalnie w 4-bit.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Konserwatywnie — Bielik ma często krótsze okno:
    tok.model_max_length = 1024

    if use_peft:
        if fourbit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoPeftModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                quantization_config=bnb_cfg,
            )
        else:
            model = AutoPeftModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
    else:
        if fourbit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                quantization_config=bnb_cfg,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )

    model.config.use_cache = True
    model.eval()
    return tok, model


def generate_answer(tok, model, prompt: str, max_new_tokens=160, sample=False, temperature=0.5, top_p=0.9):
    """
    Domyślnie greedy (deterministycznie). Możesz włączyć sampling flagą --sample.
    Pilnujemy budżetu kontekstu (input) względem model_max_length.
    """
    max_input = tok.model_max_length - max_new_tokens - 16
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=max_input).to(model.device)
    if sample:
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy
        )
    return tok.decode(out[0], skip_special_tokens=True)


# ======
#  CLI
# ======

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dirs", required=True,
                    help="lista katalogów indeksów FAISS rozdzielona przecinkami, np. 'index_kk_e5,index_kk_mpnet'")
    ap.add_argument("--question", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--use_peft", action="store_true")

    ap.add_argument("--k", type=int, default=30, help="ilu kandydatów pobrać z KAŻDEGO indeksu")
    ap.add_argument("--rerank_topn", type=int, default=8, help="ilu najlepszych po rerankingu zachować")
    ap.add_argument("--max_chunks", type=int, default=2, help="ile fragmentów finalnie włożyć do kontekstu")

    ap.add_argument("--answer_tokens", type=int, default=160)
    ap.add_argument("--ctx_budget", type=int, default=900, help="budżet tokenów na 'Kontekst'")
    ap.add_argument("--sample", action="store_true", help="użyj samplingu (temperature/top_p) zamiast greedy")
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    # 1) Załaduj wiele indeksów
    bundles = load_indexes(args.index_dirs)

    # 2) Zbierz kandydatów (dense) z każdego indeksu i zrób unikalną pulę po id
    cand_map = {}  # id -> doc
    for (index, docs, meta, embedder) in bundles:
        hits = retrieve_from_bundle(index, docs, embedder, args.question, k=args.k)
        for d, _ in hits:
            cand_map[d["id"]] = d
    cand_docs = list(cand_map.values())

    # 3) Reranking (BGE)
    reranker = load_reranker()
    reranked = rerank(reranker, args.question, cand_docs, topn=args.rerank_topn)

    print("[RETRIEVED]")
    for i, (d, sc) in enumerate(reranked[:args.max_chunks], 1):
        print(f"- {i}. {d['id']}  |  {d['title']}  |  score={sc:.3f}")

    # 4) LLM
    tok, model = load_llm(args.model_path, use_peft=args.use_peft, fourbit=True)

    # 5) Kontekst + prompt
    context = pack_context(tok, reranked, ctx_budget_tokens=args.ctx_budget,
                           per_chunk_floor=220, max_chunks=args.max_chunks)
    prompt = make_prompt(args.question, context)

    # 6) Odpowiedź
    ans = generate_answer(tok, model, prompt,
                          max_new_tokens=args.answer_tokens,
                          sample=args.sample,
                          temperature=args.temperature,
                          top_p=args.top_p)

    print("\n[PROMPT]\n", textwrap.shorten(prompt, width=1200, placeholder=" ..."))
    print("\n[ANSWER]\n", textwrap.fill(ans, 110))


if __name__ == "__main__":
    main()
