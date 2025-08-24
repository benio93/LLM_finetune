# build_index.py
import re, os, json, argparse
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss

# Wzorzec artykułów: "Art. 123", "Art 123", opcj. paragraf "§ 1"
ART_PAT = re.compile(
    r'(?P<header>Art\.?\s*\d+[a-zA-Z]*\s*(?:§\s*\d+)?)\s*(?P<body>.*?)(?=(?:\n|\r|\r\n)Art\.?\s*\d|\Z)',
    re.S
)

def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        t = f.read()
    t = t.replace("\r", "")
    # normalizacja spacji, ale zostawiamy podziały akapitów
    t = re.sub(r'[ \t]+', ' ', t)
    return t

# --- NOWOŚĆ: chunkowanie długich artykułów po akapitach ---
def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    """
    Dzieli tekst na kawałki ~max_chars, zachowując akapity i dodając overlap na łączeniach.
    max_chars ~ 1200 dobrze się mieści w oknie 1024 tokenów (po tokenizacji).
    """
    # dziel po „pustych liniach” = nagryzmolone akapity
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            tail = buf[-overlap:] if buf else ""
            buf = (tail + "\n\n" + p).strip()
    if buf:
        chunks.append(buf)
    # fallback: jeśli tekst krótki, zwróć w całości
    if not chunks:
        return [text.strip()]
    return chunks

def split_articles(text: str, source_id: str) -> List[Dict]:
    segs = []
    for m in ART_PAT.finditer(text):
        header = m.group("header").strip()
        body   = m.group("body").strip()
        full   = f"{header}\n{body}".strip()
        # --- NOWOŚĆ: rozbij artykuł na kilka fragmentów ---
        pieces = chunk_text(full, max_chars=1200, overlap=150)
        for i, ch in enumerate(pieces, 1):
            segs.append({
                "id": f"{source_id}:{header}#{i}",
                "title": f"{header} (frag. {i})" if len(pieces) > 1 else header,
                "text": ch,
                "source_id": source_id,
            })
    if not segs:
        segs = [{
            "id": f"{source_id}:SEKCJA_1",
            "title": "SEKCJA_1",
            "text": text.strip(),
            "source_id": source_id
        }]
    return segs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", required=True, help="ścieżka do TXT (np. data/kodeks_karny.txt)")
    ap.add_argument("--outdir", required=True, help="katalog wyjściowy (np. index_kk)")
    ap.add_argument("--source_id", default="USTAWA")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    text = load_text(args.txt)
    docs = split_articles(text, args.source_id)

    # Embeddingi (E5 działa dobrze multi‑językowo; normalizujemy = kosinus w IP)
    embedder = SentenceTransformer(args.model)
    embs = embedder.encode([f"passage: {d['text']}" for d in docs],
                       convert_to_numpy=True, normalize_embeddings=True)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product = kosinus przy znormalizowanych wektorach
    index.add(embs)

    faiss.write_index(index, os.path.join(args.outdir, "faiss.index"))
    with open(os.path.join(args.outdir, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {"embed_model": args.model, "num_docs": len(docs), "source_id": args.source_id}
    with open(os.path.join(args.outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] Zapisano indeks: {args.outdir} (docs={len(docs)})")

if __name__ == "__main__":
    main()
