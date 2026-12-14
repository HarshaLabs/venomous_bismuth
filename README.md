
***

## 1. Setup Your Environment

### Option A: If you are on Windows (Local Machine)
You need an NVIDIA GPU (at least 6GB-8GB VRAM). 

**Step 1: Install PyTorch with CUDA**
Open PowerShell and check your CUDA version by running `nvidia-smi`. Then, install PyTorch matching that version. For CUDA 12.6, run:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```
*(If your CUDA is 12.1, change `cu126` to `cu121`).*

**Step 2: Create Virtual Environment & Install Requirements**
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**Step 3: Download the Base Model**
You need the base model locally. Download it using the Hugging Face CLI:
```powershell
hf download Qwen/Qwen2.5-Coder-3B-Instruct --local-dir C:/Models/qwen-coder-3b
```
*(Note: Open `train_qlora.py` and change `model_path = "Qwen/Qwen2.5-Coder-3B-Instruct"` to `model_path = "C:/Models/qwen-coder-3b"`)*.

### Option B: If you are on Kaggle (Cloud)
Kaggle already has PyTorch and CUDA installed. 

1. Create a new notebook.
2. On the right panel, set **Accelerator** to **GPU T4 x2**.
3. Upload this project folder and your dataset (see section below).
4. In the first cell, just run: `!pip install -r requirements.txt`
5. Leave `model_path = "Qwen/Qwen2.5-Coder-3B-Instruct"` as it is in `train_qlora.py`.

---

## 2. Prepare the Data & Train

**Step 1: Format the Data**
Open `format_data.py`. Check the `DATASET_PATH` variable.
*   If on Windows: `DATASET_PATH = "nl2bash-custom/train.csv"` (or your local path).
*   If on Kaggle: `DATASET_PATH = "/kaggle/input/your-dataset-name/train.csv"`.

Run the script to generate `train.jsonl`:
```powershell
python format_data.py
```

**Step 2: Start Training**
Once `train.jsonl` is created, start the training. 
*(If on Windows, you can run it in the background so you don't have to watch it: `Start-Process -WindowStyle Hidden conhost.exe -ArgumentList "python train_qlora.py > training.log 2>&1"`)*.

Wait for it to finish 1000 steps. It will create a folder called `adapter_part3`.

---

## 3. What to send back to us

Once training is done, open the `adapter_part3` folder. Zip these **two files** and send them to Harsha:
1. `adapter_model.safetensors`
2. `adapter_config.json`

**Do NOT send the `outputs` folder, the base model, or the whole environment.** Just those two files are your trained "brain" and they are all we need to merge with ours.

---

## 📌 Datasets Used by the Team (For Context)
To make sure our combined model learns different things, here is how we split the data:

*   **Person 1 (Anudeep): Core POSIX & Classic Utilities**
    *   **Dataset:** `jiacheng-ye/nl2bash` (~9.3k pairs)
    *   **Focus:** Classic file search (`find`), text processing (`awk`, `sed`, `grep`), archive handling (`tar`).
*   **Person 2 (Harsha Vardhan): Modern Linux & Difficulty-Graded Commands**
    *   **Dataset:** `westenfelder/NL2SH-ALFA` (~40.6k pairs + 600 test pairs)
    *   **Focus:** Modern Ubuntu/Linux sysadmin (`apt`, `lscpu`, `crontab`). Provides the 600-row benchmark test set we will use to evaluate the final model.
*   **Person 3 (Gnana Sri Harsha): Real-World Sysadmin One-Liners**
    *   **Dataset:** `AnishJoshi/nl2bash-custom` (~24.6k rows) OR `emirkaanozdemr/bash_command_data_6K` (~6k rows)
    *   **Focus:** Practical shell automation, hardware monitoring one-liners, and complex multi-pipe script combinations.
    *   *(Your dataset columns should be `nl_command` and `bash_code` for AnishJoshi, or adjust `PROMPT_COL` and `CMD_COL` in `format_data.py` to match).*

