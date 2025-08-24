from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM
import torch, textwrap

PATH = "/home/giovanni/bielik_ft/outputs/bielik7b-qlora-konstytucja"

# 1) małe „tweaki” wydajności
torch.backends.cuda.matmul.allow_tf32 = True          # ok na RTX
torch.set_grad_enabled(False)                         # brak autograd
torch.inference_mode().__enter__()                    # no_grad + opt

tok = AutoTokenizer.from_pretrained(PATH, use_fast=True)

# 2) 4-bit inference (zostajemy w 4-bit, bo 12 GB VRAM nie udźwignie bf16 7B)
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,   # często szybciej niż bf16 na konsumenckich GPU
    bnb_4bit_quant_type="nf4",
)
model = AutoPeftModelForCausalLM.from_pretrained(
    PATH, device_map="auto", torch_dtype=torch.float16,
    quantization_config=bnb_cfg,
)

# 3) cache ON (KLUCZ DO SZYBKOŚCI)
model.config.use_cache = True
model.eval()

def ask(prompt, max_new_tokens=256, temperature=0.2, top_p=0.9):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **ids, max_new_tokens=max_new_tokens,
        do_sample=True, temperature=temperature, top_p=top_p,
        repetition_penalty=1.1
    )
    return tok.decode(out[0], skip_special_tokens=True)

p = "### Polecenie:\nco to jest wieksozsc bezwzgledna?\n\n### Odpowiedź:"
print(textwrap.fill(ask(p), 100))

p = "dlaczego skrocenie vocatio legis moze byc problematyczne?"

print(textwrap.fill(ask(p), 100))