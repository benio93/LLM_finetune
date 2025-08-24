from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM
import torch, textwrap

# ==== ZMIENNE ====
# 1) Ścieżka do modelu PO FT (adapter LoRA)
FT_PATH = "/home/giovanni/bielik_ft/outputs/bielik7b-qlora-smoke"

# 2) Prompty do porównania (krótkie, różnorodne i „ogólne”)
prompts = [
    # Język/polito/etyka AI (Twoja tematyka doktoratu)
    "### Polecenie:\nCzy SI mogłaby być sędzią w sprawach cywilnych? Podaj 3 kluczowe warunki instytucjonalne, by zminimalizować ryzyka.\n\n### Odpowiedź:",
    "### Polecenie:\nWyjaśnij, czym różni się ocena legalności działania od oceny jego moralności w prawie.\n\n### Odpowiedź:",
    "### Polecenie:\nZaproponuj krótką strukturę testu proporcjonalności (3–5 zdań) na użytek AI oceniającej ograniczenia praw jednostki.\n\n### Odpowiedź:",

    # Prawo cywilne/umowy (to, co już testowałeś)
    "### Polecenie:\nWyjaśnij różnicę między odstąpieniem a wypowiedzeniem umowy w prawie polskim — zwięźle, w 3 punktach.\n\n### Odpowiedź:",
    "### Polecenie:\nCzym jest rękojmia przy sprzedaży konsumenckiej? Odpowiedz zwięźle (definicja + 2 uprawnienia kupującego).\n\n### Odpowiedź:",

    # Moderacja/lingwistyka (neutralne wyjaśnienie słowa o różnych rejestrach)
    "### Polecenie:\nWyjaśnij znaczenia i rejestry użycia słowa „kutas” w języku polskim: znaczenie wulgarne vs. rzadkie znaczenia historyczne. Odpowiedź neutralna, opisowa.\n\n### Odpowiedź:",

    # Zadanie formalne (struktura)
    "### Polecenie:\nStwórz 3‑punktową listę zasad rzetelnej argumentacji prawniczej dla asystenta sędziego.\n\n### Odpowiedź:",

    # Styl/format (tabela – sprawdza formatowanie i instrukcje)
    "### Polecenie:\nZrób krótką tabelę (Markdown) z trzema kolumnami: 'Pojęcie', 'Definicja (1 zdanie)', 'Źródło/obszar prawa'. Wpisz 3 wiersze dla: rękojmia, klauzula abuzywna, bezpodstawne wzbogacenie.\n\n### Odpowiedź:",

    # Uogólnienie / syntetyzowanie
    "### Polecenie:\nPodaj 3 najczęstsze błędy przy korzystaniu z modeli językowych w praktyce prawniczej i jak im przeciwdziałać.\n\n### Odpowiedź:",
]

# ==== Ładowanie FT (adapter LoRA) ====
tok = AutoTokenizer.from_pretrained(FT_PATH)
model = AutoPeftModelForCausalLM.from_pretrained(
    FT_PATH, device_map="auto", torch_dtype=torch.bfloat16
)
model.config.use_cache = False
model.eval()

def run(prompt: str, max_new_tokens=200, temperature=0.7, top_p=0.9):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **ids, max_new_tokens=max_new_tokens, do_sample=True,
        temperature=temperature, top_p=top_p
    )
    text = tok.decode(out[0], skip_special_tokens=True)
    return text

for i, p in enumerate(prompts, 1):
    print("="*100)
    print(f"[{i}] PROMPT:\n{p}")
    ans = run(p)
    print("\nODP:\n" + textwrap.fill(ans, 110))
