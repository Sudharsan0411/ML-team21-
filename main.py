import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from tqdm import tqdm

# =============================
# STEP 1 — Load summarization model
# =============================
model_name = "facebook/bart-large-cnn"
print("[+] Loading HuggingFace summarization model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# =============================
# STEP 2 — Load raw Sysmon logs
# =============================
input_file = r"C:\SysmonLogs\sysmon_live.csv"
df = pd.read_csv(input_file)

print("[+] Loaded", len(df), "Sysmon events")
print("[+] Columns found:", df.columns.tolist())

if "Message" not in df.columns:
    raise Exception("ERROR: CSV must contain a 'Message' column")

summaries = []

# =============================
# STEP 3 — Summarize each Sysmon event
# =============================
print("[+] Summarizing Sysmon logs...")

for i, row in tqdm(df.iterrows(), total=len(df)):
    text = str(row["Message"])

    # Prepare text
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    # Generate summary
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=100,
        num_beams=4
    )

    summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # Save result
    summaries.append({
        "id": i,
        "event_time": row["TimeCreated"],
        "event_id": row["EventID"],
        "original_message": text,
        "summary": summary_text
    })

# =============================
# STEP 4 — Save summaries.csv
# =============================
output_path = r"C:\CTI_Outlier_Project\summaries.csv"
pd.DataFrame(summaries).to_csv(output_path, index=False)

print("[✔] Summaries saved to:", output_path)
