import json
from pathlib import Path
from datasets import load_dataset

# ==========================================================
# EDIT ONLY THESE 4 LINES FOR YOUR DATASET
# ==========================================================
# If on Windows: "./nl2sh-alfa-data/train.csv"
# If on Kaggle:  "/kaggle/input/nl2sh-alfa-data/train.csv"
DATASET_PATH = "nl2sh-alfa-data/train.csv"

SPLIT = "train"

PROMPT_COL = "nl"

CMD_COL = "bash"

MAX_SAMPLES = 10000
# ==========================================================

SYSTEM_PROMPT = "Translate the user request into a single safe POSIX/Bash command. Output only the command."

# ---- No edits below this line ----

ds = load_dataset("csv", data_files=DATASET_PATH, split=SPLIT)

if len(ds) > MAX_SAMPLES:
    ds = ds.shuffle(seed=42).select(range(MAX_SAMPLES))

output_file = Path("train.jsonl")
saved_count = 0

with output_file.open("w", encoding="utf-8", newline="\n") as f:
    for row in ds:
        prompt = str(row[PROMPT_COL]).strip()
        cmd = str(row[CMD_COL]).strip()
        if not prompt or not cmd:
            continue
        record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": cmd}
            ]
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        saved_count += 1

print(f"Saved {saved_count} formatted rows to {output_file.resolve()}")