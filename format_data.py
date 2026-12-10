import json
from pathlib import Path
from datasets import load_dataset

# ==========================================================
# EDIT ONLY THESE 4 LINES FOR YOUR DATASET
# ==========================================================
# DATASET_PATH — what to fill:
#   - Local folder:   "./nl2bash-data"        (path to downloaded dataset folder)
#   - HuggingFace ID: "jiacheng-ye/nl2bash"   (only if you did NOT download it)
#   Use FORWARD SLASHES / always. Do NOT wrap in Path().
DATASET_PATH = "./nl2bash-data"

# SPLIT — what to fill:
#   Usually "train". Check your dataset card on HF (could be "train", "test", "validation").
SPLIT = "train"

# PROMPT_COL — what to fill (the COLUMN NAME that holds the natural-language request):
#   nl2bash        -> "nl"
#   NL2SH-ALFA     -> "nl"
#   nl2bash-custom -> "nl_command"
#   (open your dataset and look at the column headers — pick the one with the English sentence)
PROMPT_COL = "nl"

# CMD_COL — what to fill (the COLUMN NAME that holds the bash command):
#   nl2bash        -> "bash"
#   NL2SH-ALFA     -> "bash"
#   nl2bash-custom -> "bash_code"
#   (pick the column that contains the actual shell command text)
CMD_COL = "bash"

# MAX_SAMPLES — keep this the SAME on all 3 laptops so datasets stay balanced for merging.
#   10000 for everyone (or reduce together to 5000 if 6GB laptops are too slow).
MAX_SAMPLES = 10000
# ==========================================================

SYSTEM_PROMPT = "Translate the user request into a single safe POSIX/Bash command. Output only the command."

# ---- No edits below this line ----

ds = load_dataset(DATASET_PATH, split=SPLIT)   # NOTE: no Path() here — breaks HF IDs on Windows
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
