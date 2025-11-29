import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics.pairwise import cosine_similarity
from rouge import Rouge

import matplotlib.pyplot as plt
import seaborn as sns

# =============================================
# CONFIG PATHS
# =============================================
PROJECT_DIR = r"C:\CTI_Outlier_Project"
SUMMARIES_CSV = os.path.join(PROJECT_DIR, "summaries.csv")

# Models
EMB_MODEL = "all-MiniLM-L6-v2"
OCSVM_NU = 0.05  # 5% outliers expected


# =============================================
# LOAD SUMMARIES
# =============================================
df = pd.read_csv(SUMMARIES_CSV)

print(f"[+] Loaded {len(df)} summaries")
print(df.head())


# =============================================
# STEP 2 — EMBED SUMMARIES + ORIGINAL MESSAGES
# =============================================
print("[+] Loading embedding model:", EMB_MODEL)
emb_model = SentenceTransformer(EMB_MODEL)

print("[+] Embedding summaries...")
emb_summaries = emb_model.encode(df["summary"].astype(str).tolist(),
                                 convert_to_numpy=True,
                                 batch_size=64,
                                 show_progress_bar=True)

print("[+] Embedding original messages...")
emb_originals = emb_model.encode(df["original_message"].astype(str).tolist(),
                                 convert_to_numpy=True,
                                 batch_size=64,
                                 show_progress_bar=True)

np.save(os.path.join(PROJECT_DIR, "summary_embeddings.npy"), emb_summaries)


# =============================================
# STEP 3 — OUTLIER DETECTION (ONE-CLASS SVM)
# =============================================
print("[+] Running One-Class SVM...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(emb_summaries)

ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=OCSVM_NU)
ocsvm.fit(X_scaled)

decision_scores = ocsvm.decision_function(X_scaled)
outlier_scores = -decision_scores
is_outlier = (ocsvm.predict(X_scaled) == -1)

df["outlier_score"] = outlier_scores
df["is_outlier"] = is_outlier.astype(int)

print(f"[+] Detected {df['is_outlier'].sum()} outliers")


# =============================================
# STEP 4 — MANUAL REVIEW (SAVE FLAGGED)
# =============================================
flagged = df[df["is_outlier"] == 1].sort_values("outlier_score", ascending=False)
flagged_path = os.path.join(PROJECT_DIR, "flagged_examples.csv")
flagged.to_csv(flagged_path, index=False)
print("[✔] Saved flagged outliers →", flagged_path)


# =============================================
# STEP 5 — QUALITY METRICS (ROUGE & FACTUALITY)
# =============================================
print("[+] Computing ROUGE-L and factuality scores...")
rouge = Rouge()

rouge_scores = []
for s, o in tqdm(zip(df["summary"], df["original_message"]),
                 total=len(df), desc="ROUGE score"):
    try:
        score = rouge.get_scores(str(s), str(o))[0]["rouge-l"]["f"]
    except:
        score = 0.0
    rouge_scores.append(score)

df["rouge_l_f"] = rouge_scores

# factuality = embedding similarity between summary and original message
dot = np.sum(emb_summaries * emb_originals, axis=1)
norm_s = np.linalg.norm(emb_summaries, axis=1)
norm_o = np.linalg.norm(emb_originals, axis=1)
df["factuality_score"] = dot / (norm_s * norm_o + 1e-9)


# =============================================
# SAVE FULL RESULTS
# =============================================
full_output = os.path.join(PROJECT_DIR, "summary_dataset_with_outliers.csv")
df.to_csv(full_output, index=False)
print("[✔] Saved full outlier dataset →", full_output)


# =============================================
# HEATMAP (SIMILARITY BETWEEN SUMMARIES)
# =============================================
print("[+] Creating similarity heatmap...")
top_n = 100
n = min(top_n, len(emb_summaries))

sim_matrix = cosine_similarity(emb_summaries[:n], emb_summaries[:n])

plt.figure(figsize=(10, 8))
sns.heatmap(sim_matrix, cmap="viridis")
plt.title("Top Summary Similarity Heatmap")
plt.tight_layout()

heatmap_path = os.path.join(PROJECT_DIR, "similarity_heatmap.png")
plt.savefig(heatmap_path)
plt.close()

print("[✔] Saved similarity heatmap →", heatmap_path)


# =============================================
# CORRELATIONS (OUTLIERS vs QUALITY)
# =============================================
corr_path = os.path.join(PROJECT_DIR, "correlations.txt")
with open(corr_path, "w") as f:
    f.write("Correlation Analysis\n")
    f.write("====================\n\n")

    for metric in ["rouge_l_f", "factuality_score"]:
        pearson = df[["outlier_score", metric]].corr(method="pearson").iloc[0, 1]
        spearman = df[["outlier_score", metric]].corr(method="spearman").iloc[0, 1]

        f.write(f"{metric}:\n")
        f.write(f"  Pearson:  {pearson:.4f}\n")
        f.write(f"  Spearman: {spearman:.4f}\n\n")

print("[✔] Saved correlations →", corr_path)

print("\n[✅] Outlier detection complete!")
print("Generated files:")
print("- summary_dataset_with_outliers.csv")
print("- flagged_examples.csv")
print("- summary_embeddings.npy")
print("- similarity_heatmap.png")
print("- correlations.txt")
