"""
model_comparison.py
======================
Trains and evaluates six models for Gen-Z language detection:

  1. Word frequency baseline  (combined lexicon lookup)
  2. Logistic Regression      (TF-IDF features)
  3. Support Vector Machine   (TF-IDF features)
  4. Random Forest            (TF-IDF features)
  5. BERT                     (fine-tuned bert-base-uncased)
  6. LLM                      (GPT-4o-mini, zero-shot)

Each model is trained on train.csv, tuned/selected on val.csv,
and given a final evaluation on test.csv.

Outputs:
  results/metrics_all_models.csv     — per-model precision/recall/F1/accuracy
  results/metrics_interim.csv        — flushed after each model (crash safety)
  results/confusion_matrices.png     — grid of confusion matrices
  results/roc_curves.png             — ROC curves for all models
  results/feature_importance_lr.png  — top-20 LR coefficients
  results/training_log.json          — BERT epoch-by-epoch log
  results/llm_predictions.csv        — per-example LLM predictions + raw responses
  models/lr_pipeline.pkl
  models/svm_pipeline.pkl
  models/rf_pipeline.pkl
  models/bert_best.pt
  models/bert_tokenizer/

Setup for MODEL 6 (LLM):
  The OpenAI API key must be available as an environment variable.
  On Colab, add it to the Secrets panel (key icon in the left sidebar)
  and load it in a cell before running this script:
    from google.colab import userdata
    import os
    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")

  To skip the LLM (e.g. no API key available):
    import os
    os.environ["SKIP_LLM"] = "1"
"""

import os
import sys
import re
import json
import time
import shutil
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline  import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model  import LogisticRegression
from sklearn.svm           import LinearSVC
from sklearn.ensemble      import RandomForestClassifier
from sklearn.calibration   import CalibratedClassifierCV
from sklearn.metrics       import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report,
)
import joblib
from datasets import load_dataset

# Load .env file if present (local runs with python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ═══════════════════════════════════════════════════════════════════════════
# ENVIRONMENT DETECTION
# Sets ON_COLAB, and resolves all DATA_DIR / MODELS_DIR / RESULTS_DIR
# paths once. Everything below this block uses only these variables.
# ═══════════════════════════════════════════════════════════════════════════

ON_COLAB = "google.colab" in sys.modules or os.path.exists("/content")

DRIVE_PROJECT_ROOT = "/content/drive/MyDrive/genz_project"
DRIVE_DATA         = os.path.join(DRIVE_PROJECT_ROOT, "data")
DRIVE_MODELS       = os.path.join(DRIVE_PROJECT_ROOT, "models")
DRIVE_RESULTS      = os.path.join(DRIVE_PROJECT_ROOT, "results")

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
LOCAL_DATA    = os.path.join(SCRIPT_DIR, "data")
LOCAL_MODELS  = os.path.join(SCRIPT_DIR, "models")
LOCAL_RESULTS = os.path.join(SCRIPT_DIR, "results")

if ON_COLAB:
    DATA_DIR    = DRIVE_DATA
    MODELS_DIR  = "/content/models"
    RESULTS_DIR = "/content/results"
    BACKUP_MODELS  = DRIVE_MODELS
    BACKUP_RESULTS = DRIVE_RESULTS
    print("Environment : Google Colab")
    print(f"Drive root  : {DRIVE_PROJECT_ROOT}")

    if not os.path.exists("/content/drive/MyDrive"):
        raise RuntimeError(
            "Google Drive is not mounted.\n"
            "Run this in a Colab cell first:\n\n"
            "  from google.colab import drive\n"
            "  drive.mount('/content/drive')"
        )
else:
    DATA_DIR    = LOCAL_DATA
    MODELS_DIR  = LOCAL_MODELS
    RESULTS_DIR = LOCAL_RESULTS
    BACKUP_MODELS  = None
    BACKUP_RESULTS = None
    print("Environment : local")
    print(f"Script dir  : {SCRIPT_DIR}")

for d in [MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)
if ON_COLAB:
    for d in [DRIVE_MODELS, DRIVE_RESULTS]:
        os.makedirs(d, exist_ok=True)


# ── Persistence helpers ───────────────────────────────────────────────────

def persist_file(local_path: str) -> None:
    """Mirror a single file to Drive. No-op when running locally."""
    if BACKUP_RESULTS is None:
        return
    if os.path.dirname(local_path) == MODELS_DIR:
        dest_dir = BACKUP_MODELS
    else:
        dest_dir = BACKUP_RESULTS
    dest = os.path.join(dest_dir, os.path.basename(local_path))
    shutil.copy2(local_path, dest)
    print(f"    ✓ Mirrored to Drive → {dest}")


def persist_dir(local_dir: str) -> None:
    """Mirror an entire directory to Drive. No-op when running locally."""
    if BACKUP_MODELS is None:
        return
    dirname  = os.path.basename(local_dir.rstrip("/"))
    dest_dir = os.path.join(BACKUP_MODELS, dirname)
    shutil.copytree(local_dir, dest_dir, dirs_exist_ok=True)
    print(f"    ✓ Directory mirrored to Drive → {dest_dir}")


# ── Colour palette ────────────────────────────────────────────────────────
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
# 0. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════

print(f"\nLoading data from: {DATA_DIR}")
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
val   = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

X_train, y_train = train["text"].tolist(), train["label"].tolist()
X_val,   y_val   = val["text"].tolist(),   val["label"].tolist()
X_test,  y_test  = test["text"].tolist(),  test["label"].tolist()

print(f"  Train : {len(X_train):,}  |  Val : {len(X_val):,}  |  Test : {len(X_test):,}")


# ═══════════════════════════════════════════════════════════════════════════
# HELPER — unified evaluation
# Flushes an interim CSV after every model so a crash mid-run
# does not lose already-completed results.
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

    interim = os.path.join(RESULTS_DIR, "metrics_interim.csv")
    pd.DataFrame(all_results.values()).to_csv(interim, index=False)
    persist_file(interim)

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 1 — WORD FREQUENCY BASELINE
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 1: Word Frequency Baseline")
print("═"*50)

ds        = load_dataset("MLBtrio/genz-slang-dataset")
split     = list(ds.keys())[0]
df_slang  = ds[split].to_pandas()

# Normalise to lowercase and strip whitespace, filter empty strings
genz_vocab = {
    term.lower().strip()
    for term in df_slang["Slang"].dropna().tolist()
    if term.strip()
}

print(f"  Loaded Gen-Z vocabulary from MLBtrio/genz-slang-dataset")
print(f"  Vocabulary size : {len(genz_vocab):,} terms")


def wf_predict(texts, threshold=1):
    preds, scores = [], []
    for text in texts:
        tokens  = set(text.lower().split())
        words   = text.lower().split()
        bigrams = {f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)}
        score   = len((tokens | bigrams) & genz_vocab)
        preds.append(1 if score >= threshold else 0)
        scores.append(score / (score + 1))
    return np.array(preds), np.array(scores)


best_f1, best_thr = 0.0, 1
for thr in range(1, 6):
    preds, _ = wf_predict(X_val, threshold=thr)
    f1 = f1_score(y_val, preds, zero_division=0)
    if f1 > best_f1:
        best_f1, best_thr = f1, thr

print(f"  Best threshold (val F1={best_f1:.3f}): {best_thr}")
wf_preds, wf_scores = wf_predict(X_test, threshold=best_thr)
evaluate("Word frequency", y_test, wf_preds, wf_scores)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 2 — LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 2: Logistic Regression")
print("═"*50)

lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )),
    ("clf", LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )),
])

t0 = time.time()
lr_pipeline.fit(X_train, y_train)
print(f"  Trained in {time.time()-t0:.1f}s")

lr_preds = lr_pipeline.predict(X_test)
lr_proba = lr_pipeline.predict_proba(X_test)[:, 1]
evaluate("Logistic Regression", y_test, lr_preds, lr_proba)

lr_path = os.path.join(MODELS_DIR, "lr_pipeline.pkl")
joblib.dump(lr_pipeline, lr_path)
persist_file(lr_path)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 3 — SVM
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 3: SVM (LinearSVC)")
print("═"*50)

svm_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )),
    ("clf", CalibratedClassifierCV(
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_SEED,
        ),
        cv=3,
    )),
])

t0 = time.time()
svm_pipeline.fit(X_train, y_train)
print(f"  Trained in {time.time()-t0:.1f}s")

svm_preds = svm_pipeline.predict(X_test)
svm_proba = svm_pipeline.predict_proba(X_test)[:, 1]
evaluate("SVM", y_test, svm_preds, svm_proba)

svm_path = os.path.join(MODELS_DIR, "svm_pipeline.pkl")
joblib.dump(svm_pipeline, svm_path)
persist_file(svm_path)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 4 — RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 4: Random Forest")
print("═"*50)

rf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=30_000,
        sublinear_tf=True,
    )),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )),
])

t0 = time.time()
rf_pipeline.fit(X_train, y_train)
print(f"  Trained in {time.time()-t0:.1f}s")

rf_preds = rf_pipeline.predict(X_test)
rf_proba = rf_pipeline.predict_proba(X_test)[:, 1]
evaluate("Random Forest", y_test, rf_preds, rf_proba)

rf_path = os.path.join(MODELS_DIR, "rf_pipeline.pkl")
joblib.dump(rf_pipeline, rf_path)
persist_file(rf_path)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 5 — BERT
# Saves best checkpoint after every epoch improvement so a Colab
# disconnection loses at most one epoch of work.
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 5: BERT")
print("═"*50)

BERT_AVAILABLE = False

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        BertTokenizerFast, BertForSequenceClassification,
        get_linear_schedule_with_warmup,
    )
    from torch.optim import AdamW

    DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BERT_EPOCHS = int(os.environ.get("BERT_EPOCHS",     "3"))
    BATCH_SIZE  = int(os.environ.get("BERT_BATCH_SIZE", "16"))
    MAX_LEN     = 128
    LR_BERT     = 2e-5

    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {BERT_EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Max length : {MAX_LEN}")

    if DEVICE.type == "cpu":
        print("  ⚠️  WARNING: Running BERT on CPU will be very slow.")
        print("     Select a GPU runtime in Colab: Runtime → Change runtime type → T4 GPU")

    class GenzDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len):
            self.encodings = tokenizer(
                texts,
                max_length=max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return {
                "input_ids":      self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels":         self.labels[idx],
            }

    MODEL_NAME = "bert-base-uncased"
    tokenizer  = BertTokenizerFast.from_pretrained(MODEL_NAME)
    bert_model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(DEVICE)

    train_ds = GenzDataset(X_train, y_train, tokenizer, MAX_LEN)
    val_ds   = GenzDataset(X_val,   y_val,   tokenizer, MAX_LEN)
    test_ds  = GenzDataset(X_test,  y_test,  tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    optimizer   = AdamW(bert_model.parameters(), lr=LR_BERT, weight_decay=0.01)
    total_steps = len(train_loader) * BERT_EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_f1     = 0
    bert_pt_path    = os.path.join(MODELS_DIR, "bert_best.pt")
    training_log    = []

    for epoch in range(BERT_EPOCHS):
        bert_model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            labels    = batch["labels"].to(DEVICE)

            outputs    = bert_model(input_ids=input_ids,
                                    attention_mask=attn_mask,
                                    labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bert_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_loss = total_loss / len(train_loader)

        bert_model.eval()
        val_preds_ep = []
        with torch.no_grad():
            for batch in val_loader:
                out = bert_model(
                    input_ids=batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                )
                val_preds_ep.extend(out.logits.argmax(-1).cpu().tolist())

        val_f1 = f1_score(y_val, val_preds_ep, zero_division=0)
        print(f"  Epoch {epoch+1}/{BERT_EPOCHS}  "
              f"loss={avg_loss:.4f}  val_F1={val_f1:.4f}")

        training_log.append({
            "epoch":      epoch + 1,
            "train_loss": round(avg_loss, 6),
            "val_f1":     round(val_f1, 6),
            "is_best":    val_f1 > best_val_f1,
        })
        log_path = os.path.join(RESULTS_DIR, "training_log.json")
        with open(log_path, "w") as f:
            json.dump(training_log, f, indent=2)
        persist_file(log_path)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(bert_model.state_dict(), bert_pt_path)
            persist_file(bert_pt_path)
            print(f"    ✓ Best checkpoint saved (val F1={best_val_f1:.4f})")

    bert_model.load_state_dict(torch.load(bert_pt_path, map_location=DEVICE))
    bert_model.eval()

    bert_preds_list, bert_proba_list = [], []
    with torch.no_grad():
        for batch in test_loader:
            out = bert_model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            )
            probs = torch.softmax(out.logits, dim=-1)[:, 1].cpu().tolist()
            preds = out.logits.argmax(-1).cpu().tolist()
            bert_preds_list.extend(preds)
            bert_proba_list.extend(probs)

    evaluate("BERT", y_test,
             np.array(bert_preds_list),
             np.array(bert_proba_list))

    tok_dir = os.path.join(MODELS_DIR, "bert_tokenizer")
    tokenizer.save_pretrained(tok_dir)
    persist_dir(tok_dir)

    BERT_AVAILABLE = True

except ImportError:
    print("  torch / transformers not installed — skipping BERT.")
    if ON_COLAB:
        print("  Run: !pip install torch transformers")
    else:
        print("  Run: pip install torch transformers")
    BERT_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 6 — LLM (GPT-4o-mini, zero-shot)
#
# Skipped automatically if:
#   - OPENAI_API_KEY is not set, OR
#   - SKIP_LLM=1 environment variable is set
#
# To skip intentionally on Colab (no API key):
#   import os; os.environ["SKIP_LLM"] = "1"
#
# Note on ROC curve: zero-shot produces hard labels (0/1) with no
# confidence score, so the LLM ROC "curve" is a single point rather
# than a smooth curve. This is correct and expected behaviour —
# document it in your results section.
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("MODEL 6: LLM (GPT-4o-mini, zero-shot)")
print("═"*50)

LLM_AVAILABLE = False
SKIP_LLM      = os.environ.get("SKIP_LLM", "0") == "1"
OPENAI_KEY    = os.environ.get("OPENAI_API_KEY", "")

if SKIP_LLM:
    print("  Skipped (SKIP_LLM=1).")
elif not OPENAI_KEY:
    print("  Skipped — OPENAI_API_KEY not set.")
    print("  To enable, set the key before running:")
    print("    On Colab : os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')")
    print("    Locally  : export OPENAI_API_KEY=sk-proj-...")
else:
    try:
        import openai

        LLM_MODEL     = "gpt-4o-mini-2024-07-18"
        LLM_DELAY     = float(os.environ.get("LLM_DELAY", "0.5"))
        LLM_RETRIES   = 5

        openai_client = openai.OpenAI(api_key=OPENAI_KEY)
        print(f"  Model : {LLM_MODEL}")
        print(f"  Delay : {LLM_DELAY}s between requests")
        n = len(X_test)
        print(f"  Examples       : {n:,}")
        print(f"  Estimated cost : ~${n * 30 * 0.00000015:.4f} USD")
        print(f"  Estimated time : ~{n * (LLM_DELAY + 1.5) / 60:.0f} min\n")

        # ── prompt ────────────────────────────────────────────────────────
        LLM_SYSTEM = """Classify whether the following text contains Gen-Z slang or language.

Respond with ONLY the digit 0 or 1. Do not include any other text, punctuation, or explanation.
  1 = contains Gen-Z language
  0 = does not contain Gen-Z language"""

        # ── label parser ──────────────────────────────────────────────────
        def parse_llm_label(response_text: str):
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

        # ── API call with exponential backoff ─────────────────────────────
        def call_openai(text: str) -> str:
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

            for attempt in range(LLM_RETRIES):
                try:
                    return _call()
                except Exception as e:
                    err = str(e).lower()
                    retryable = any(c in err for c in
                                    ["429", "rate", "503", "500",
                                     "overloaded", "timeout"])
                    if retryable and attempt < LLM_RETRIES - 1:
                        wait = (2 ** attempt) + random.uniform(0, 1)
                        print(f"\n  Rate limit — retrying in {wait:.1f}s")
                        time.sleep(wait)
                    else:
                        raise
            return None

        # ── classify test set ─────────────────────────────────────────────
        raw_responses  = []
        llm_preds_list = []
        parse_failures = 0

        for text in test["text"].tolist():
            raw   = call_openai(text)
            label = parse_llm_label(raw)
            raw_responses.append(raw)
            if label is None:
                parse_failures += 1
                label = 0
            llm_preds_list.append(label)
            time.sleep(LLM_DELAY)

        print(f"\n  Parse failures (defaulted to 0): {parse_failures} "
              f"({parse_failures / n * 100:.1f}%)")
        if parse_failures / n > 0.05:
            print("  WARNING: >5% parse failures — inspect llm_predictions.csv")

        llm_preds = np.array(llm_preds_list)
        llm_proba = llm_preds.astype(float)   # hard labels — single ROC point

        evaluate("LLM (GPT-4o-mini)", y_test, llm_preds, llm_proba)

        # ── save per-example predictions ──────────────────────────────────
        pred_df = test.copy()
        pred_df["llm_raw_response"] = raw_responses
        pred_df["llm_pred"]         = llm_preds
        pred_df["correct"]          = (llm_preds == np.array(y_test))
        llm_pred_path = os.path.join(RESULTS_DIR, "llm_predictions.csv")
        pred_df.to_csv(llm_pred_path, index=False)
        persist_file(llm_pred_path)
        print(f"  Saved → {llm_pred_path}")

        LLM_AVAILABLE = True

    except ImportError:
        print("  openai package not installed — skipping LLM.")
        print("  Run: pip install openai")


# ═══════════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "═"*50)
print("SUMMARY — Test Set Performance")
print("═"*50)

results_df = pd.DataFrame(all_results.values())
results_df = results_df.sort_values("f1", ascending=False).reset_index(drop=True)
print(results_df.to_string(index=False, float_format="{:.4f}".format))

final_csv = os.path.join(RESULTS_DIR, "metrics_all_models.csv")
results_df.to_csv(final_csv, index=False)
persist_file(final_csv)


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
    cm = confusion_matrix(y_test, all_preds[name])
    ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0)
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

fig.suptitle("Confusion matrices — test set", fontsize=12,
             fontweight="medium", y=1.01)
fig.tight_layout()
cm_path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
fig.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close(fig)
persist_file(cm_path)
print(f"Saved → {cm_path}")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — ROC CURVES
# Note: the LLM appears as a single point (no confidence score).
# ═══════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC=0.50)")

for name, proba in all_proba.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc     = auc(fpr, tpr)
    colour      = COLOURS.get(name, "#888780")

    if name == "LLM (GPT-4o-mini)":
        # Hard labels produce a single point — plot as a marker, not a line
        ax.scatter(fpr, tpr, color=colour, s=80, zorder=5,
                   label=f"{name} (single point, no AUC)")
    else:
        ax.plot(fpr, tpr, color=colour, linewidth=1.8,
                label=f"{name} (AUC={roc_auc:.3f})")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves — test set", fontsize=12, fontweight="medium")
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
roc_path = os.path.join(RESULTS_DIR, "roc_curves.png")
fig.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.close(fig)
persist_file(roc_path)
print(f"Saved → {roc_path}")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — LOGISTIC REGRESSION TOP FEATURES
# ═══════════════════════════════════════════════════════════════════════════

tfidf         = lr_pipeline.named_steps["tfidf"]
clf           = lr_pipeline.named_steps["clf"]
feature_names = tfidf.get_feature_names_out()
coefs         = clf.coef_[0]

top_n   = 20
top_pos = np.argsort(coefs)[-top_n:][::-1]
top_neg = np.argsort(coefs)[:top_n]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, idxs, title, colour in [
    (axes[0], top_pos, f"Top {top_n} Gen-Z features",    "#D85A30"),
    (axes[1], top_neg, f"Top {top_n} Standard features", "#378ADD"),
]:
    ax.barh(feature_names[idxs][::-1], coefs[idxs][::-1],
            color=colour, height=0.7)
    ax.set_title(title, fontsize=11, fontweight="medium")
    ax.set_xlabel("LR coefficient")
    ax.axvline(0, color="black", linewidth=0.5)

fig.suptitle("Logistic Regression — most discriminative features",
             fontsize=12, fontweight="medium")
fig.tight_layout()
fi_path = os.path.join(RESULTS_DIR, "feature_importance_lr.png")
fig.savefig(fi_path, dpi=150, bbox_inches="tight")
plt.close(fig)
persist_file(fi_path)
print(f"Saved → {fi_path}")

print("\n" + "═"*50)
print("All models complete.")
print(f"Outputs written to : {RESULTS_DIR}")
if ON_COLAB:
    print(f"Mirrored to Drive  : {DRIVE_PROJECT_ROOT}")
print("═"*50)