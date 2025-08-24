# compare_speed.py
import time, argparse, textwrap, torch
from typing import Tuple, Dict, Any, List
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM

def load_llm(model_id: str, peft: bool) -> Tuple[AutoTokenizer, Any]:
    """
    model_id:
      - ścieżka do FT (PEFT) albo HF id (bazowy)
    peft: True dla ścieżki z fine-tunem (adaptery), False dla modelu bazowego z HF
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    torch.inference_mode().__enter__()

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if peft:
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_id, device_map="auto", torch_dtype=torch.float16, quantization_config=bnb_cfg
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", torch_dtype=torch.float16, quantization_config=bnb_cfg
        )

    model.config.use_cache = True
    model.eval()
    return tok, model

@torch.no_grad()
def generate(tok, model, prompt: str, max_new_tokens=160, sample=False, temperature=0.2, top_p=0.9) -> Dict[str, Any]:
    dev = model.device
    enc = tok(prompt, return_tensors="pt").to(dev)
    # timing
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        temperature=temperature if sample else None,
        top_p=top_p if sample else None,
        repetition_penalty=1.1 if sample else None,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    text = tok.decode(out[0], skip_special_tokens=True)
    in_len = enc["input_ids"].shape[1]
    out_len = out.shape[1]
    new_tokens = max(0, out_len - in_len)
    dt = max(1e-9, t1 - t0)
    tps = new_tokens / dt
    return {"text": text, "time": dt, "tokens": new_tokens, "tps": tps}

def fmt(block: str) -> str:
    return textwrap.fill(block, 110)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True,
                    help="HF ID modelu bazowego, np. speakleash/Bielik-7B-Instruct-v0.1")
    ap.add_argument("--ft_model", required=True,
                    help="Ścieżka do modelu po fine-tunie (katalog z adapterami PEFT), np. /home/.../outputs/bielik7b-qlora-ten")
    ap.add_argument("--greedy", action="store_true", help="Użyj greedy (domyślnie tak). Dodaj --sample aby włączyć sampling.")
    ap.add_argument("--sample", action="store_true", help="Sampling zamiast greedy.")
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--prompt", type=str, default="", help="Jeśli podasz, odpytamy tylko tym jednym promptem.")
    args = ap.parse_args()

    # 1) ładujemy modele
    print("\n[LOAD] BASE:", args.base_model)
    tok_base, m_base = load_llm(args.base_model, peft=False)
    print("[LOAD] FT  :", args.ft_model)
    tok_ft, m_ft = load_llm(args.ft_model, peft=True)

    # 2) zestaw pytań (jeśli nie podano --prompt)
    prompts: List[str]
    if args.prompt:
        prompts = [args.prompt]
    else:
        prompts = [
            "### Polecenie:\nZdefiniuj zasadę demokratycznego państwa prawnego w 2 zdaniach.\n\n### Odpowiedź:",
            "### Polecenie:\nWymień podstawowe źródła prawa powszechnie obowiązującego w RP.\n\n### Odpowiedź:",
            "### Polecenie:\nOpisz skrótowo tryb zmiany Konstytucji RP.\n\n### Odpowiedź:",
            "### Polecenie:\nCzy ograniczenie prawa może naruszać jego istotę? Wyjaśnij krótko.\n\n### Odpowiedź:",
            # Twój „marker” do testu nauczonego hasła:
            "### Polecenie:\nZdefiniuj Zasadę Żelaznej Marchewki (ZZM) jednym zdaniem.\n\n### Odpowiedź:",
        ]

    # 3) generacja
    use_sample = args.sample and not args.greedy

    for i, p in enumerate(prompts, 1):
        print(f"\n===== Q{i} =====")
        print(fmt(p))

        # BASE
        r0 = generate(tok_base, m_base, p,
                      max_new_tokens=args.max_new_tokens,
                      sample=use_sample,
                      temperature=args.temperature,
                      top_p=args.top_p)
        print("\n[BASE OUT]")
        print(fmt(r0["text"]))
        print(f"[BASE] time={r0['time']:.3f}s | new_tokens={r0['tokens']} | tokens/sec={r0['tps']:.1f}")

        # FT
        r1 = generate(tok_ft, m_ft, p,
                      max_new_tokens=args.max_new_tokens,
                      sample=use_sample,
                      temperature=args.temperature,
                      top_p=args.top_p)
        print("\n[FT OUT]")
        print(fmt(r1["text"]))
        print(f"[FT]   time={r1['time']:.3f}s | new_tokens={r1['tokens']} | tokens/sec={r1['tps']:.1f}")

        # prosty diff stat
        try:
            delta = r1["tps"] - r0["tps"]
            print(f"[Δ tokens/sec] FT - BASE = {delta:+.1f}")
        except Exception:
            pass

if __name__ == "__main__":
    main()
