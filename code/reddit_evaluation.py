"""
reddit_evaluation.py
=======================
Evaluates all trained models on hand-annotated r/CasualConversation posts.

Outputs:
  results/reddit_metrics.csv              — per-model metrics on Reddit data
  results/reddit_confusion_matrices.png   — confusion matrix grid
  results/reddit_roc_curves.png           — ROC curves
  results/reddit_llm_predictions.csv      — per-post LLM raw responses
  results/reddit_comparison_table.csv     — side-by-side in-dist vs OOD F1

"""

import os
import sys
import re
import json
import time
import shutil
import random
import warnings

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ═══════════════════════════════════════════════════════════════════════════
# ENVIRONMENT — mirrors model_comparison.py path logic exactly
# ═══════════════════════════════════════════════════════════════════════════

ON_COLAB = "google.colab" in sys.modules or os.path.exists("/content")

DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/genz_project"
SCRIPT_DIR         = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()

if ON_COLAB:
    DATA_DIR    = os.path.join(DRIVE_PROJECT_ROOT, "data")
    MODELS_DIR  = os.path.join(DRIVE_PROJECT_ROOT, "models")
    RESULTS_DIR  = os.path.join(DRIVE_PROJECT_ROOT, "results")
    BACKUP_RESULTS = os.path.join(DRIVE_PROJECT_ROOT, "results")
    BACKUP_MODELS  = os.path.join(DRIVE_PROJECT_ROOT, "models")
    print("Environment : Google Colab")
else:
    DATA_DIR    = os.path.join(SCRIPT_DIR, "data")
    MODELS_DIR  = os.path.join(SCRIPT_DIR, "models")
    RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
    BACKUP_RESULTS = None
    BACKUP_MODELS  = None
    print("Environment : local")

os.makedirs(RESULTS_DIR, exist_ok=True)

ANNOTATED_PATH = os.path.join(DATA_DIR, "reddit_annotated.csv")


def persist_file(local_path: str) -> None:
    if BACKUP_RESULTS is None:
        return
    dest_dir = BACKUP_MODELS if os.path.dirname(local_path) == MODELS_DIR \
               else BACKUP_RESULTS
    dest = os.path.join(dest_dir, os.path.basename(local_path))
    if os.path.abspath(local_path) == os.path.abspath(dest):
        return
    shutil.copy2(local_path, dest)
    print(f"    ✓ Mirrored → {dest}")


COLOURS = {
    "Word frequency":       "#888780",
    "Logistic Regression":  "#534AB7",
    "SVM":                  "#D85A30",
    "Random Forest":        "#1D9E75",
    "BERT":                 "#378ADD",
    "LLM (GPT-4o-mini)":   "#C04FC8",
}

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ═══════════════════════════════════════════════════════════════════════════
# LOAD ANNOTATED DATA
# ═══════════════════════════════════════════════════════════════════════════

print(f"\nLoading annotated data from: {ANNOTATED_PATH}")

if not os.path.exists(ANNOTATED_PATH):
    raise FileNotFoundError(
        f"Annotated file not found: {ANNOTATED_PATH}\n"
        f"Place your CSV at that path, or update ANNOTATED_PATH in this script."
    )

df = pd.read_csv(ANNOTATED_PATH)
print(f"  Columns : {df.columns.tolist()}")
print(f"  Rows    : {len(df):,}")

# Validate required columns
for col in ["text", "label"]:
    if col not in df.columns:
        raise ValueError(
            f"Required column '{col}' not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

# Drop rows with missing text or label
before = len(df)
df = df.dropna(subset=["text", "label"]).copy()
df["label"] = df["label"].astype(int)
df["text"]  = df["text"].astype(str)
print(f"  After dropping nulls : {len(df):,}  (removed {before - len(df)})")

# Label distribution
n0 = (df["label"] == 0).sum()
n1 = (df["label"] == 1).sum()
print(f"\n  Label distribution:")
print(f"    Standard (0) : {n0:,} ({n0/len(df)*100:.1f}%)")
print(f"    Gen-Z    (1) : {n1:,} ({n1/len(df)*100:.1f}%)")

# Report source/year breakdown if columns present
if "source" in df.columns:
    print(f"\n  By source:\n{df['source'].value_counts().to_string()}")
if "year" in df.columns:
    print(f"\n  By year:\n{df['year'].value_counts().sort_index().to_string()}")

texts  = df["text"].tolist()
labels = df["label"].tolist()
y_true = np.array(labels)


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

all_results = {}
all_proba   = {}
all_preds   = {}


def evaluate(name: str, y_true, y_pred, y_prob=None) -> dict:
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    metrics = dict(model=name, accuracy=acc, precision=prec, recall=rec, f1=f1)
    all_results[name] = metrics
    all_preds[name]   = y_pred
    if y_prob is not None:
        all_proba[name] = y_prob

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(classification_report(y_true, y_pred,
                                target_names=["Standard", "Gen-Z"],
                                zero_division=0))
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 1 — WORD FREQUENCY BASELINE
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 1: Word Frequency Baseline")
print("═"*50)

# Try both possible lexicon filenames
_vocab_paths = [
    os.path.join(DATA_DIR, "lexicon_combined.json"),
    os.path.join(DATA_DIR, "vocab_combined.json"),
]
genz_vocab = None
for _path in _vocab_paths:
    if os.path.exists(_path):
        with open(_path) as f:
            raw = json.load(f)
        genz_vocab = {entry["term"] for entry in raw} \
                     if raw and isinstance(raw[0], dict) else set(raw)
        print(f"  Vocabulary loaded from : {_path}")
        print(f"  Vocabulary size        : {len(genz_vocab):,} terms")
        break

if genz_vocab is None:
    print("  WARNING: No lexicon file found — skipping word frequency model.")
else:
    def wf_score(texts, vocab):
        scores = []
        for text in texts:
            words   = str(text).lower().split()
            tokens  = set(words)
            bigrams = {f"{words[i]} {words[i+1]}" for i in range(len(words)-1)}
            scores.append(len((tokens | bigrams) & vocab))
        return np.array(scores)

    # Use threshold=1 as default (no val set available for tuning here)
    # Note for paper: threshold was tuned on the HuggingFace val set.
    # Applying it directly to Reddit data is a deliberate OOD test.
    wf_scores = wf_score(texts, genz_vocab)
    wf_preds  = (wf_scores >= 1).astype(int)
    wf_proba  = wf_scores / (wf_scores + 1)
    evaluate("Word frequency", y_true, wf_preds, wf_proba)


# ═══════════════════════════════════════════════════════════════════════════
# MODELS 2–4 — SKLEARN PIPELINES (LR, SVM, RF)
# ═══════════════════════════════════════════════════════════════════════════

sklearn_models = [
    ("Logistic Regression", "lr_pipeline.pkl"),
    ("SVM",                 "svm_pipeline.pkl"),
    ("Random Forest",       "rf_pipeline.pkl"),
]

for name, filename in sklearn_models:
    print("\n" + "═"*50)
    print(f"MODEL: {name}")
    print("═"*50)

    model_path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(model_path):
        print(f"  WARNING: {model_path} not found — skipping.")
        print(f"  Run model_comparison.py first to generate this artefact.")
        continue

    pipeline = joblib.load(model_path)
    preds    = pipeline.predict(texts)
    proba    = pipeline.predict_proba(texts)[:, 1]
    evaluate(name, y_true, preds, proba)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 5 — BERT
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 5: BERT")
print("═"*50)

bert_pt_path  = os.path.join(MODELS_DIR, "bert_best.pt")
bert_tok_path = os.path.join(MODELS_DIR, "bert_tokenizer")

if not os.path.exists(bert_pt_path):
    print(f"  WARNING: {bert_pt_path} not found — skipping BERT.")
    print("  Run model_comparison.py with GPU first.")
else:
    try:
        import torch
        from torch.utils.data import Dataset, DataLoader
        from transformers import BertTokenizerFast, BertForSequenceClassification

        DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        BATCH_SIZE = int(os.environ.get("BERT_BATCH_SIZE", "16"))
        MAX_LEN    = 128

        print(f"  Device : {DEVICE}")

        class SimpleDataset(Dataset):
            def __init__(self, texts, tokenizer, max_len):
                self.encodings = tokenizer(
                    texts,
                    max_length=max_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
            def __len__(self):
                return self.encodings["input_ids"].shape[0]
            def __getitem__(self, idx):
                return {
                    "input_ids":      self.encodings["input_ids"][idx],
                    "attention_mask": self.encodings["attention_mask"][idx],
                }

        tokenizer  = BertTokenizerFast.from_pretrained(bert_tok_path)
        bert_model = BertForSequenceClassification.from_pretrained(
            "bert-base-uncased", num_labels=2
        )
        bert_model.load_state_dict(
            torch.load(bert_pt_path, map_location=DEVICE)
        )
        bert_model = bert_model.to(DEVICE)
        bert_model.eval()

        dataset    = SimpleDataset(texts, tokenizer, MAX_LEN)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE)

        bert_preds_list, bert_proba_list = [], []
        with torch.no_grad():
            for batch in dataloader:
                out   = bert_model(
                    input_ids=batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                )
                probs = torch.softmax(out.logits, dim=-1)[:, 1].cpu().tolist()
                preds = out.logits.argmax(-1).cpu().tolist()
                bert_preds_list.extend(preds)
                bert_proba_list.extend(probs)

        evaluate("BERT", y_true,
                 np.array(bert_preds_list),
                 np.array(bert_proba_list))

    except ImportError:
        print("  torch / transformers not installed — skipping BERT.")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 6 — LLM (GPT-4o-mini, zero-shot)
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 6: LLM (GPT-4o-mini, zero-shot)")
print("═"*50)

SKIP_LLM   = os.environ.get("SKIP_LLM", "0") == "1"
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

if SKIP_LLM:
    print("  Skipped (SKIP_LLM=1).")
elif not OPENAI_KEY:
    print("  Skipped — OPENAI_API_KEY not set.")
    print("  Set it before running to include the LLM in this evaluation.")
else:
    try:
        import openai

        LLM_MODEL = "gpt-4o-mini-2024-07-18"
        LLM_DELAY = float(os.environ.get("LLM_DELAY", "0.5"))
        n         = len(texts)

        openai_client = openai.OpenAI(api_key=OPENAI_KEY)
        print(f"  Model          : {LLM_MODEL}")
        print(f"  Examples       : {n:,}")
        print(f"  Estimated cost : ~${n * 30 * 0.00000015:.4f} USD")
        print(f"  Estimated time : ~{n * (LLM_DELAY + 1.5) / 60:.0f} min\n")

        LLM_SYSTEM = """Classify whether the following text contains Gen-Z slang or language.

Respond with ONLY the digit 0 or 1. Do not include any other text, punctuation, or explanation.
  1 = contains Gen-Z language
  0 = does not contain Gen-Z language"""

        def parse_llm_label(response_text):
            if response_text is None:
                return None
            t = response_text.strip().lower()
            if t in ("0", "1"):
                return int(t)
            digits = re.findall(r"\b[01]\b", t)
            if digits:
                return int(digits[0])
            if any(w in t for w in ["yes", "gen-z", "genz", "gen z",
                                      "contains", "informal", "slang"]):
                return 1
            if any(w in t for w in ["no", "standard", "formal",
                                      "does not", "not contain"]):
                return 0
            return None

        def call_openai(text):
            def _call():
                resp = openai_client.chat.completions.create(
                    model=LLM_MODEL,
                    max_tokens=8,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": LLM_SYSTEM},
                        {"role": "user",   "content": f"Text: {text}"},
                    ],
                )
                return resp.choices[0].message.content.strip()
            for attempt in range(5):
                try:
                    return _call()
                except Exception as e:
                    err = str(e).lower()
                    if any(c in err for c in ["429", "rate", "503", "500",
                                               "overloaded", "timeout"]) \
                            and attempt < 4:
                        wait = (2 ** attempt) + random.uniform(0, 1)
                        print(f"\n  Rate limit — retrying in {wait:.1f}s")
                        time.sleep(wait)
                    else:
                        raise
            return None

        raw_responses  = []
        llm_preds_list = []
        parse_failures = 0

        for text in texts:
            raw   = call_openai(text)
            label = parse_llm_label(raw)
            raw_responses.append(raw)
            if label is None:
                parse_failures += 1
                label = 0
            llm_preds_list.append(label)
            time.sleep(LLM_DELAY)

        print(f"\n  Parse failures: {parse_failures} "
              f"({parse_failures / n * 100:.1f}%)")

        llm_preds = np.array(llm_preds_list)
        evaluate("LLM (GPT-4o-mini)", y_true,
                 llm_preds, llm_preds.astype(float))

        # Save per-post predictions for error analysis
        pred_df = df.copy()
        pred_df["llm_raw_response"] = raw_responses
        pred_df["llm_pred"]         = llm_preds
        pred_df["correct"]          = (llm_preds == y_true)
        llm_path = os.path.join(RESULTS_DIR, "reddit_llm_predictions.csv")
        pred_df.to_csv(llm_path, index=False)
        persist_file(llm_path)
        print(f"  Saved → {llm_path}")

    except ImportError:
        print("  openai not installed — skipping LLM.")


# ═══════════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("SUMMARY — Reddit OOD Evaluation")
print("═"*50)

reddit_df = pd.DataFrame(all_results.values()) \
              .sort_values("f1", ascending=False) \
              .reset_index(drop=True)
print(reddit_df.to_string(index=False, float_format="{:.4f}".format))

reddit_csv = os.path.join(RESULTS_DIR, "reddit_metrics.csv")
reddit_df.to_csv(reddit_csv, index=False)
persist_file(reddit_csv)
print(f"\nSaved → {reddit_csv}")


# ═══════════════════════════════════════════════════════════════════════════
# COMPARISON TABLE — in-distribution vs OOD
# Loads the original metrics_all_models.csv and merges with Reddit results
# ═══════════════════════════════════════════════════════════════════════════

indist_path = os.path.join(RESULTS_DIR, "metrics_all_models.csv")
if os.path.exists(indist_path):
    indist_df = pd.read_csv(indist_path)[["model", "f1"]] \
                  .rename(columns={"f1": "f1_indist"})
    ood_df    = reddit_df[["model", "f1"]] \
                  .rename(columns={"f1": "f1_reddit"})

    comparison = pd.merge(indist_df, ood_df, on="model", how="outer") \
                   .sort_values("f1_indist", ascending=False)
    comparison["f1_drop"] = (
        comparison["f1_indist"] - comparison["f1_reddit"]
    ).round(4)

    print("\n── In-distribution vs Reddit OOD (F1) ──")
    print(comparison.to_string(index=False, float_format="{:.4f}".format))

    comp_path = os.path.join(RESULTS_DIR, "reddit_comparison_table.csv")
    comparison.to_csv(comp_path, index=False)
    persist_file(comp_path)
    print(f"\nSaved → {comp_path}")
else:
    print("\nNote: metrics_all_models.csv not found — "
          "comparison table skipped.")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — CONFUSION MATRICES
# ═══════════════════════════════════════════════════════════════════════════

model_names = list(all_preds.keys())
n_models    = len(model_names)
ncols       = 3
nrows       = (n_models + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
axes = axes.flatten()

for i, name in enumerate(model_names):
    ax = axes[i]
    cm = confusion_matrix(y_true, all_preds[name])
    ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Purples, vmin=0)
    ax.set_title(name, fontsize=10, fontweight="medium", pad=8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Standard", "Gen-Z"], fontsize=8)
    ax.set_yticklabels(["Standard", "Gen-Z"], fontsize=8)
    thresh = cm.max() / 2.0
    for row in range(2):
        for col_idx in range(2):
            ax.text(col_idx, row, f"{cm[row, col_idx]:,}",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm[row, col_idx] > thresh else "black")

for j in range(n_models, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Confusion matrices — r/CasualConversation (OOD)",
             fontsize=12, fontweight="medium", y=1.01)
fig.tight_layout()
cm_path = os.path.join(RESULTS_DIR, "reddit_confusion_matrices.png")
fig.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close(fig)
persist_file(cm_path)
print(f"Saved → {cm_path}")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — ROC CURVES
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.50)")

for name, proba in all_proba.items():
    fpr, tpr, _ = roc_curve(y_true, proba)
    roc_auc     = auc(fpr, tpr)
    colour      = COLOURS.get(name, "#888780")
    if name == "LLM (GPT-4o-mini)":
        ax.scatter(fpr, tpr, color=colour, s=80, zorder=5,
                   label=f"{name} (single point)")
    else:
        ax.plot(fpr, tpr, color=colour, linewidth=1.8,
                label=f"{name} (AUC={roc_auc:.3f})")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves — r/CasualConversation (OOD)",
             fontsize=12, fontweight="medium")
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
roc_path = os.path.join(RESULTS_DIR, "reddit_roc_curves.png")
fig.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.close(fig)
persist_file(roc_path)
print(f"Saved → {roc_path}")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — F1 DROP BAR CHART (in-dist vs OOD)
# Visualises how much each model degrades on Reddit data.
# ═══════════════════════════════════════════════════════════════════════════

if os.path.exists(indist_path):
    fig, ax = plt.subplots(figsize=(9, 4))

    models    = comparison["model"].tolist()
    f1_in     = comparison["f1_indist"].tolist()
    f1_out    = comparison["f1_reddit"].tolist()
    x         = np.arange(len(models))
    width     = 0.35

    bars_in  = ax.bar(x - width/2, f1_in,  width, label="In-distribution",
                      color="#378ADD", alpha=0.85)
    bars_out = ax.bar(x + width/2, f1_out, width, label="Reddit OOD",
                      color="#C04FC8", alpha=0.85)

    ax.bar_label(bars_in,  fmt="{:.3f}", padding=3, fontsize=8)
    ax.bar_label(bars_out, fmt="{:.3f}", padding=3, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.12)
    ax.set_title("F1 — in-distribution vs r/CasualConversation OOD",
                 fontsize=12, fontweight="medium")
    ax.legend()
    fig.tight_layout()

    drop_path = os.path.join(RESULTS_DIR, "reddit_f1_comparison.png")
    fig.savefig(drop_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    persist_file(drop_path)
    print(f"Saved → {drop_path}")

print("\n" + "═"*50)
print("Reddit OOD evaluation complete.")
print(f"Outputs in : {RESULTS_DIR}")
if ON_COLAB:
    print(f"Mirrored to Drive : {DRIVE_PROJECT_ROOT}")
print("═"*50)