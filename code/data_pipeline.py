"""
data_pipeline.py
================
Merges and labels three HuggingFace datasets into a single binary
classification dataset for Gen-Z language detection.

    label = 1  →  Gen-Z text
    label = 0  →  Standard / normal text

Outputs:
  data/genz_binary_dataset.csv   — full merged dataset
  data/train.csv                 — 70 % split
  data/val.csv                   — 15 % split
  data/test.csv                  — 15 % split

Dataset schemas:
  DS1  shvn22k/brainrot-dataset
         columns : source (str), target (str)
         → source = standard English  → label 0
         → target = Gen-Z style    → label 1

  DS2  Programmer-RD-AI/genz-slang-pairs-1k
         columns : normal (str), gen_z (str)
         → normal = standard English  → label 0
         → gen_z  = Gen-Z phrasing    → label 1

  DS3  MLBtrio/genz-slang-dataset
         columns : Slang, Description, Example, Context
         → Slang → label 1
         NOTE: no paired "normal" text
"""

import os
import re
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


# ── helpers ──────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Normalise smart quotes to straight quotes (no semantic content lost)
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    # Preserve emoji — they carry genuine Gen-Z signal
    # Strip only non-printable control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid(text: str, min_tokens: int = 3) -> bool:
    """
    Reject rows that are empty or implausibly short.
    min_tokens=3 removes single-word entries that carry no sentence
    context (needed by BERT and LLM classifiers downstream).
    """
    return isinstance(text, str) and len(text.split()) >= min_tokens


# ── Dataset 1: brainrot ───────────────────────────────────────────────────────

def load_ds1() -> pd.DataFrame:
    """
    shvn22k/brainrot-dataset
    Columns: source, target
    """
    print("\n[DS1] Loading brainrot dataset …")
    ds = load_dataset("shvn22k/brainrot-dataset")

    rows = []
    for split_name in ds.keys():
        for example in ds[split_name]:
            rows.append({
                "text":           clean_text(example["source"]),
                "label":          0,
                "source_dataset": "brainrot",
                "source_split":   split_name,
            })
            rows.append({
                "text":           clean_text(example["target"]),
                "label":          1,
                "source_dataset": "brainrot",
                "source_split":   split_name,
            })

    df = pd.DataFrame(rows)
    print(f"  Raw rows extracted : {len(df)}")
    return df


# ── Dataset 2: Gen-Z slang pairs ──────────────────────────────────────────────

def load_ds2() -> pd.DataFrame:
    """
    Programmer-RD-AI/genz-slang-pairs-1k
    """
    print("\n[DS2] Loading Gen-Z slang pairs dataset …")
    ds = load_dataset("Programmer-RD-AI/genz-slang-pairs-1k")

    rows = []
    for split_name in ds.keys():
        for example in ds[split_name]:
            rows.append({
                "text":           clean_text(example["normal"]),
                "label":          0,
                "source_dataset": "slang_pairs",
                "source_split":   split_name,
            })
            rows.append({
                "text":           clean_text(example["gen_z"]),
                "label":          1,
                "source_dataset": "slang_pairs",
                "source_split":   split_name,
            })

    df = pd.DataFrame(rows)
    print(f"  Raw rows extracted : {len(df)}")
    return df


# ── Dataset 3: Gen-Z slang definitions ───────────────────────────────────────

def load_ds3() -> pd.DataFrame:
    """
    MLBtrio/genz-slang-dataset
    """
    print("\n[DS3] Loading Gen-Z slang definitions dataset …")
    ds = load_dataset("MLBtrio/genz-slang-dataset")

    # Identify the Example column regardless of exact capitalisation
    rows = []
    for split_name in ds.keys():
        col_names = ds[split_name].column_names
        # Find the 'Example' column flexibly
        example_col = next(
            (c for c in col_names if "example" in c.lower()), None
        )
        if example_col is None:
            print(f"  WARNING: No 'Example' column found in split '{split_name}'. "
                  f"Available columns: {col_names}")
            continue

        for row in ds[split_name]:
            rows.append({
                "text":           clean_text(row[example_col]),
                "label":          1,          # all examples are Gen-Z usage
                "source_dataset": "slang_defs",
                "source_split":   split_name,
            })

    df = pd.DataFrame(rows)
    print(f"  Raw rows extracted : {len(df)}")
    return df


# ── Merge, clean, deduplicate ─────────────────────────────────────────────────

def merge_and_clean(*dfs: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate all dataset frames, apply validity filter,
    and remove exact duplicates on the text column.
    """
    print("\n[MERGE] Combining datasets …")
    combined = pd.concat(dfs, ignore_index=True)
    print(f"  Total rows before cleaning : {len(combined)}")

    # Apply minimum-length filter
    mask = combined["text"].apply(is_valid)
    combined = combined[mask].copy()
    print(f"  After length filter        : {len(combined)}")

    # Remove exact text duplicates, keeping first occurrence.
    # Duplicates can arise because DS1 and DS2 may share paraphrases
    # of common phrases.
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset="text", keep="first")
    print(f"  After deduplication        : {len(combined)} "
          f"(removed {before_dedup - len(combined)})")

    # Reset index
    combined = combined.reset_index(drop=True)
    return combined


# ── Class balance report ──────────────────────────────────────────────────────

def report_balance(df: pd.DataFrame, label: str = "") -> None:
    counts = df["label"].value_counts().sort_index()
    total  = len(df)
    header = f"[BALANCE] {label}" if label else "[BALANCE]"
    print(f"\n{header}")
    print(f"  label=0 (standard) : {counts.get(0, 0):>6}  "
          f"({counts.get(0, 0)/total*100:.1f}%)")
    print(f"  label=1 (gen-z)    : {counts.get(1, 0):>6}  "
          f"({counts.get(1, 0)/total*100:.1f}%)")
    print(f"  total              : {total:>6}")

    by_source = df.groupby(["source_dataset", "label"]).size().unstack(fill_value=0)
    print("\n  Breakdown by source dataset:")
    print(by_source.to_string(index=True))


# ── Train / val / test split ──────────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
    seed:       int   = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split of 70 / 15 / 15
    """
    test_frac = 1.0 - train_frac - val_frac

    train, temp = train_test_split(
        df,
        test_size=1 - train_frac,
        stratify=df["label"],
        random_state=seed,
    )
    # Split temp into val and test in the correct proportion
    relative_val = val_frac / (val_frac + test_frac)
    val, test = train_test_split(
        temp,
        test_size=1 - relative_val,
        stratify=temp["label"],
        random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs("data", exist_ok=True)

    # 1. Load each dataset
    df1 = load_ds1()
    df2 = load_ds2()
    df3 = load_ds3()

    # 2. Merge and clean
    df = merge_and_clean(df1, df2, df3)

    # 3. Balance report on full dataset
    report_balance(df, label="Full dataset")

    # 4. Save full merged dataset
    full_path = "data/genz_binary_dataset.csv"
    df.to_csv(full_path, index=False)
    print(f"\n[SAVE] Full dataset → {full_path}")

    # 5. Stratified train / val / test split
    train, val, test = stratified_split(df)

    report_balance(train, label="Train split")
    report_balance(val,   label="Val split")
    report_balance(test,  label="Test split")

    train.to_csv("data/train.csv", index=False)
    val.to_csv("data/val.csv",     index=False)
    test.to_csv("data/test.csv",   index=False)

    print("\n[SAVE] Splits written:")
    print(f"  data/train.csv  ({len(train)} rows)")
    print(f"  data/val.csv    ({len(val)} rows)")
    print(f"  data/test.csv   ({len(test)} rows)")
    print("\nDone.")


if __name__ == "__main__":
    main()