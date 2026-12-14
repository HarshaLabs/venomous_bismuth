import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Load the Model
max_seq_length = 512

# IMPORTANT: 
# If on Windows, change this to your local path: "C:/Models/qwen-coder-3b"
# If on Kaggle, you can leave it as the HuggingFace ID below
model_path = "Qwen/Qwen2.5-Coder-3B-Instruct" 

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_path,
    max_seq_length = max_seq_length,
    dtype = None, 
    load_in_4bit = True, 
)

# 2. Apply LoRA Adapters
print("Applying LoRA...")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0.05,
    bias = "none",
    use_gradient_checkpointing = "unsloth", 
    random_state = 42,
)

# 3. Load Data
print("Loading dataset...")
dataset = load_dataset("json", data_files="train.jsonl", split="train")

# 4. Format Data BEFORE passing to Trainer
print("Formatting dataset into strings...")
def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = []
    for convo in convos:
        text = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True, remove_columns=dataset.column_names)

# 5. Setup Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text", 
    max_seq_length = max_seq_length,
    dataset_num_proc = 1,
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8,
        warmup_steps = 5,
        max_steps = 1000, 
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        save_steps = 200,
        output_dir = "outputs",
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 34,
    ),
)

# 6. Train and Save!
print("Starting training...")
trainer.train()
print("Training finished! Saving adapter...")

model.save_pretrained("adapter_part3") 
tokenizer.save_pretrained("adapter_part3")
print("Adapter saved to 'adapter_part3' folder.")