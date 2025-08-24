# chat_auto.py
import os, glob, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# 🔧 PODMIEŃ: ścieżka do Twojego katalogu (może to być pełny model ALBO adapter LoRA)
MODEL_PATH = "/home/giovanni/bielik_ft/outputs/bielik7b-qlora-alfa"

# Gdy MODEL_PATH to adapter LoRA, potrzebna jest baza, na której trenowałeś adapter
BASE_ID = "speakleash/Bielik-7B-Instruct-v0.1"

# Domyślnie 4-bit (QLoRA inference). Ustaw False, jeśli chcesz pełne wagi.
USE_4BIT = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def is_full_checkpoint(path: str) -> bool:
    # szukamy shardów pełnych wag
    has_bin = bool(glob.glob(os.path.join(path, "pytorch_model*.bin"))) or \
              bool(glob.glob(os.path.join(path, "model*.safetensors")))
    return has_bin

def is_lora_adapter(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json"))

def load_tokenizer_for(path: str):
    # adapter -> tokenizer z bazy; pełny -> tokenizer z katalogu
    src = BASE_ID if is_lora_adapter(path) and not is_full_checkpoint(path) else path
    tok = AutoTokenizer.from_pretrained(src, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def load_model(path: str):
    tok = load_tokenizer_for(path)

    if USE_4BIT:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        bnb = None

    # Przypadek 1: pełny model w katalogu
    if is_full_checkpoint(path) and not is_lora_adapter(path):
        if USE_4BIT:
            base = AutoModelForCausalLM.from_pretrained(
                path, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16
            )
        else:
            base = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.bfloat16 if DEVICE=="cuda" else torch.float32,
                attn_implementation="eager", low_cpu_mem_usage=False, device_map=None
            )
            base.to(DEVICE)
        print("🔹 Załadowano: pełny model")
        return tok, base

    # Przypadek 2: adapter LoRA w katalogu (typowy dla QLoRA)
    if is_lora_adapter(path):
        if USE_4BIT:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_ID, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16
            )
            model = PeftModel.from_pretrained(base, path)
        else:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_ID, torch_dtype=torch.bfloat16 if DEVICE=="cuda" else torch.float32,
                attn_implementation="eager", low_cpu_mem_usage=False, device_map=None
            )
            model = PeftModel.from_pretrained(base, path, device_map=None)
            model.to(DEVICE)
        print("🔹 Załadowano: baza + adapter LoRA")
        # szybka weryfikacja, że adapter „siedzi”
        try:
            model.print_trainable_parameters()
        except Exception:
            pass
        return tok, model

    raise RuntimeError(f"Nie rozpoznano formatu w {path} — brak pełnych wag i adaptera.")

@torch.inference_mode()
def chat_loop(tok, model):
    history = []
    print("Chat (wpisz '::exit' aby wyjść)\n")
    while True:
        user = input("Ty: ").strip()
        if user == "::exit":
            break
        prompt = "".join(f"{r.upper()}: {m}\n" for r, m in history) + f"USER: {user}\nASSISTANT:"
        # dla modeli z device_map='auto' wybierz device pierwszego parametru
        target_device = next(model.parameters()).device if any(p.is_cuda for p in model.parameters()) else DEVICE
        inputs = tok(prompt, return_tensors="pt").to(target_device)
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True, top_p=0.9, temperature=0.7,
            repetition_penalty=1.05,
            eos_token_id=tok.eos_token_id
        )
        text = tok.decode(out[0], skip_special_tokens=True)
        reply = text.split("ASSISTANT:")[-1].strip()
        print(f"Model: {reply}\n")
        history += [("user", user), ("assistant", reply)]

if __name__ == "__main__":
    tok, model = load_model(MODEL_PATH)
    model.eval()
    chat_loop(tok, model)
