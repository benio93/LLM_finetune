import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "speakleash/Bielik-7B-Instruct-v0.1"
DATA_PATH  = os.path.expanduser("~/bielik_ft/data/train.jsonl")
OUT_DIR    = os.path.expanduser("~/bielik_ft/outputs/bielik7b-qlora-konstytucja2")

# --- tokenizer ---
tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.model_max_length = 1024  # TRL użyje limitu z tokenizera

# --- 4-bit quant (QLoRA) ---
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_storage=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    quantization_config=bnb_cfg,
)
model = prepare_model_for_kbit_training(model)

# --- LoRA ---
lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# --- dataset -> pole "text" ---
def to_text(ex):
    instr = (ex.get("instruction") or "").strip()
    inp   = (ex.get("input") or "").strip()
    out   = (ex.get("output") or "").strip()
    if inp:
        prompt = f"### Polecenie:\n{instr}\n\n### Dane dodatkowe:\n{inp}\n\n### Odpowiedź:"
    else:
        prompt = f"### Polecenie:\n{instr}\n\n### Odpowiedź:"
    ex["text"] = prompt + " " + out
    return ex

ds = load_dataset("json", data_files={"train": DATA_PATH})
ds = ds.map(to_text, remove_columns=ds["train"].column_names)

# --- TRL config (packing -> tutaj) ---
sft_cfg = SFTConfig(
    output_dir=OUT_DIR,
    num_train_epochs=2,                  # 1–3 epoki zwykle wystarczą
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,      # efektywny batch ≈16
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    save_steps=200,                      # zapis rzadziej niż w smoke
    learning_rate=2e-4,                  # 1e-4 do 2e-4 dla LoRA
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
)

# --- SFTTrainer (bez 'packing', bez 'dataset_text_field', bez 'max_seq_length') ---
trainer = SFTTrainer(
    model=model,
    args=sft_cfg,
    train_dataset=ds["train"],
    peft_config=lora_cfg,
    processing_class=tok,               # zamiast tokenizer=tok w nowych TRL
)

trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("DONE. Saved to:", OUT_DIR)
