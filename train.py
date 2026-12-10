import json
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# 1. Load Locked Config
with open("lora_config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

MODEL_PATH = "./Qwen2.5-Coder-3B-Instruct"
OUTPUT_DIR = "./adapter_output"

# Auto-tune batch size based on GPU VRAM (6GB vs 8GB+)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
batch_size = 4 if vram_gb >= 7.5 else 2
grad_accum = 16 // batch_size  # Keeps effective batch size = 16 for everyone
print(f"Detected {vram_gb:.1f} GB VRAM -> using batch_size={batch_size}, grad_accum={grad_accum}")

# 2. Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 3. Load 4-Bit Base Model (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)

# 4. Locked LoRA Adapter Settings
peft_config = LoraConfig(
    r=cfg["lora_r"],
    lora_alpha=cfg["lora_alpha"],
    lora_dropout=cfg["lora_dropout"],
    target_modules=cfg["target_modules"],
    bias="none",
    task_type="CAUSAL_LM",
)

# 5. Load Formatted Dataset
dataset = load_dataset("json", data_files="train.jsonl", split="train")

# 6. Training Arguments
training_args = SFTConfig(
    output_dir="./checkpoints",
    max_seq_length=cfg["max_seq_length"],
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=grad_accum,
    num_train_epochs=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    optim="paged_adamw_8bit",
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=25,
    save_strategy="epoch",
    gradient_checkpointing=True,
    report_to="none",
)

# 7. Train & Save Final Adapter
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done! Adapter saved to {Path(OUTPUT_DIR).resolve()}")

