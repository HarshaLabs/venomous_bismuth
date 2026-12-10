import json
from pathlib import Path
from datasets import load_dataset

DATASET_PATH = "./nl2sh-alfa-data"
SPLIT = "train"
PROMPT_COL = "nl"
CMD_COL = "bash"
MAX_SAMPLES = 15000

SYSTEM_PROMPT = "Translate the user request into a single safe POSIX/Bash command. Output only the command."

def export_jsonl(dataset_split, out_path: Path):
    saved_count = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in dataset_split:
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
    print(f"Saved {saved_count} formatted rows to {out_path.resolve()}")

train_ds = load_dataset(str(Path(DATASET_PATH)), split=SPLIT)
if len(train_ds) > MAX_SAMPLES:
    train_ds = train_ds.shuffle(seed=42).select(range(MAX_SAMPLES))
export_jsonl(train_ds, Path("train.jsonl"))

test_ds = load_dataset(str(Path(DATASET_PATH)), split="test")
export_jsonl(test_ds, Path("test.jsonl"))

