# check_dataset.py
import argparse, json, os, sys, random, collections
from typing import List, Dict, Any, Tuple

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[ERROR] Linia {i}: niepoprawny JSON ({e})", file=sys.stderr)
                continue
            data.append(obj)
    return data

def norm_text(s: str) -> str:
    return " ".join((s or "").strip().split()).lower()

def validate_record(obj: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errs = []
    for k in ["instruction", "input", "output"]:
        if k not in obj:
            errs.append(f"brak pola '{k}'")
        else:
            v = obj[k]
            if not isinstance(v, str):
                errs.append(f"'{k}' nie jest stringiem (typ={type(v).__name__})")
            elif k in ["instruction", "output"] and len(v.strip()) == 0:
                errs.append(f"'{k}' puste")
    # meta opcjonalne, jeśli jest to sprawdzamy typ
    if "meta" in obj and not isinstance(obj["meta"], dict):
        errs.append("'meta' nie jest obiektem")
    return (len(errs) == 0, errs)

def basic_stats(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    N = len(data)
    def length_stats(key):
        vals = [len((r.get(key) or "").strip()) for r in data]
        return {
            "mean": round(sum(vals)/max(1,N), 1),
            "min": min(vals) if vals else 0,
            "max": max(vals) if vals else 0,
        }
    tags_counter = collections.Counter()
    for r in data:
        tags = []
        if isinstance(r.get("meta"), dict):
            t = r["meta"].get("tags")
            if isinstance(t, list):
                tags.extend([str(x) for x in t])
        if tags:
            tags_counter.update(tags)
    return {
        "num_examples": N,
        "len_instruction": length_stats("instruction"),
        "len_input": length_stats("input"),
        "len_output": length_stats("output"),
        "num_with_input": sum(1 for r in data if (r.get("input") or "").strip()),
        "tag_top10": tags_counter.most_common(10),
    }

def deduplicate(data: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen = set()
    out = []
    dropped = 0
    for r in data:
        key = (norm_text(r.get("instruction","")),
               norm_text(r.get("input","")),
               norm_text(r.get("output","")))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(r)
    return out, dropped

def stratified_split(data: List[Dict[str, Any]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    # jeżeli mamy meta.tags — spróbujmy prostej stratyfikacji po pierwszym tagu
    buckets = collections.defaultdict(list)
    for r in data:
        tag = None
        if isinstance(r.get("meta"), dict):
            t = r["meta"].get("tags")
            if isinstance(t, list) and len(t) > 0:
                tag = str(t[0])
        buckets[tag].append(r)
    rng = random.Random(seed)
    train, val = [], []
    for tag, items in buckets.items():
        rng.shuffle(items)
        k = max(1, int(round(len(items) * val_ratio))) if len(items) > 10 else max(0, int(len(items)*val_ratio))
        val.extend(items[:k])
        train.extend(items[k:])
    # jeżeli wszystko poszło do jednego worka (brak tagów), zrób zwykły split
    if len(buckets) == 1 and list(buckets.keys())[0] is None:
        all_items = buckets[None]
        rng.shuffle(all_items)
        k = int(round(len(all_items) * val_ratio))
        val = all_items[:k]
        train = all_items[k:]
    return train, val

def write_jsonl(path: str, data: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser(description="Walidacja i podział JSONL na train/val")
    ap.add_argument("--in", dest="inp", required=True, help="ścieżka do wejściowego JSONL")
    ap.add_argument("--outdir", required=True, help="folder wyjściowy (np. data/)")
    ap.add_argument("--val_ratio", type=float, default=0.1, help="ułamek walidacji (domyślnie 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_output_chars", type=int, default=3000, help="flaga ostrzegająca o zbyt długich outputach")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    data = read_jsonl(args.inp)
    print(f"[INFO] Wczytano {len(data)} rekordów z {args.inp}")

    # Walidacja pól
    bad = []
    good = []
    for i, r in enumerate(data, 1):
        ok, errs = validate_record(r)
        if not ok:
            bad.append((i, errs))
        else:
            good.append(r)

    if bad:
        print(f"[WARN] Niewłaściwe rekordy: {len(bad)}")
        for i,(lineno, errs) in enumerate(bad[:10], 1):
            print(f"  - linia {lineno}: {', '.join(errs)}")
        if len(bad) > 10:
            print(f"  ... i jeszcze {len(bad)-10} kolejnych.")
    print(f"[INFO] Poprawne rekordy: {len(good)}")

    # Ostrzeżenia dot. długości outputów
    long_idx = [idx for idx,r in enumerate(good,1) if len((r.get("output") or "")) > args.max_output_chars]
    if long_idx:
        print(f"[WARN] Bardzo długie outputy (> {args.max_output_chars} znaków) w {len(long_idx)} rekordach (np. indeksy: {long_idx[:5]} ...)")

    # Dedup
    deduped, dropped = deduplicate(good)
    if dropped:
        print(f"[INFO] Usunięto duplikaty: {dropped} (pozostało {len(deduped)})")
    else:
        print("[INFO] Brak duplikatów po (instruction,input,output)")

    # Statystyki
    stats = basic_stats(deduped)
    print("[STATS]")
    for k,v in stats.items():
        print(f"  {k}: {v}")

    # Split
    train, val = stratified_split(deduped, args.val_ratio, args.seed)
    print(f"[SPLIT] train={len(train)}  val={len(val)}  (val_ratio={args.val_ratio})")

    # Zapis
    train_path = os.path.join(args.outdir, "train.jsonl")
    val_path   = os.path.join(args.outdir, "val.jsonl")
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    print(f"[OK] Zapisano:\n  - {train_path}\n  - {val_path}")

if __name__ == "__main__":
    main()
