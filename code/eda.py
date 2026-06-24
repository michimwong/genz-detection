"""
eda.py
=========
Exploratory Data Analysis on the merged Gen-Z binary classification dataset.

Outputs:
  - Console summary statistics for your paper's data section
  - figures/eda_class_balance.png
  - figures/eda_length_distributions.png
  - figures/eda_length_by_source.png
  - data/eda_summary.txt 
"""

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from datasets import load_dataset
from data_pipeline import *
import emoji as emoji_lib

os.makedirs("figures", exist_ok=True)
os.makedirs("data",    exist_ok=True)

C0  = "#378ADD"   # blue  → label 0 (standard)
C1  = "#D85A30"   # coral → label 1 (gen-z)
CSRC = ["#534AB7", "#1D9E75", "#EF9F27"]   # purple / teal / amber per source

LABEL_NAMES = {0: "Standard (label 0)", 1: "Gen-Z (label 1)"}


# ── helpers ──────────────────────────────────────────────────────────────────

def token_count(text: str) -> int:
    """Whitespace-tokenise; intentionally simple — matches clean_text() logic."""
    return len(str(text).split())


def word_set(text: str) -> set:
    """Lowercase word tokens, letters only — for overlap checking."""
    return set(re.findall(r"[a-z]+", str(text).lower()))


def fmt(n: int, total: int) -> str:
    return f"{n:>7,}  ({n / total * 100:5.1f}%)"


# ── load data ────────────────────────────────────────────────────────────────

print("Loading datasets …")
full  = pd.read_csv("data/genz_binary_dataset.csv")
train = pd.read_csv("data/train.csv")
val   = pd.read_csv("data/val.csv")
test  = pd.read_csv("data/test.csv")

# Add token-count column to each split
for df in [full, train, val, test]:
    df["n_tokens"] = df["text"].apply(token_count)

lines = []   # accumulate lines for the summary file


def log(msg: str = "") -> None:
    print(msg)
    lines.append(msg)


# ═══════════════════════════════════════════════════════════════════════════
# 1. OVERALL CORPUS STATISTICS
# ═══════════════════════════════════════════════════════════════════════════

log("=" * 62)
log("1. OVERALL CORPUS STATISTICS")
log("=" * 62)

total = len(full)
n0    = (full["label"] == 0).sum()
n1    = (full["label"] == 1).sum()

log(f"  Total examples   : {total:,}")
log(f"  Standard  (0)    : {fmt(n0, total)}")
log(f"  Gen-Z     (1)    : {fmt(n1, total)}")
log(f"  Class ratio (0:1): {n0/n1:.2f}:1")
log()

# Per-source breakdown
log("  By source dataset:")
src_table = (
    full.groupby(["source_dataset", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "standard", 1: "gen-z"})
)
src_table["total"] = src_table["standard"] + src_table["gen-z"]
log(src_table.to_string())
log()


# ═══════════════════════════════════════════════════════════════════════════
# 2. SPLIT SIZES
# ═══════════════════════════════════════════════════════════════════════════

log("=" * 62)
log("2. SPLIT SIZES")
log("=" * 62)

for name, df in [("Train", train), ("Val", val), ("Test", test)]:
    n  = len(df)
    s0 = (df["label"] == 0).sum()
    s1 = (df["label"] == 1).sum()
    log(f"  {name:<6}: {n:>6,} total  |  standard {fmt(s0, n)}  |  gen-z {fmt(s1, n)}")
log()


# ═══════════════════════════════════════════════════════════════════════════
# 3. TEXT LENGTH STATISTICS
# ═══════════════════════════════════════════════════════════════════════════

log("=" * 62)
log("3. TEXT LENGTH (token count) STATISTICS")
log("=" * 62)

for label, name in LABEL_NAMES.items():
    sub = full[full["label"] == label]["n_tokens"]
    log(f"  {name}")
    log(f"    mean={sub.mean():.1f}  median={sub.median():.0f}  "
        f"std={sub.std():.1f}  min={sub.min()}  max={sub.max()}")
log()

# Very short text warning
short = full[full["n_tokens"] <= 3]
log(f"  Texts with ≤3 tokens: {len(short)} ({len(short)/total*100:.1f}%)  "
    f"[these survive the is_valid() filter exactly at the boundary]")
log()


# ═══════════════════════════════════════════════════════════════════════════
# 4. DATA LEAKAGE / SPLIT OVERLAP CHECK
# ═══════════════════════════════════════════════════════════════════════════

log("=" * 62)
log("4. SPLIT OVERLAP CHECK (exact text match)")
log("=" * 62)

train_texts = set(train["text"])
val_texts   = set(val["text"])
test_texts  = set(test["text"])

tv = train_texts & val_texts
tt = train_texts & test_texts
vt = val_texts   & test_texts

log(f"  Train ∩ Val  : {len(tv)} duplicates")
log(f"  Train ∩ Test : {len(tt)} duplicates")
log(f"  Val   ∩ Test : {len(vt)} duplicates")

if len(tv) == len(tt) == len(vt) == 0:
    log("  ✓ No cross-split leakage detected.")
else:
    log("  WARNING: overlapping texts found — review deduplication step.")
log()


# ═══════════════════════════════════════════════════════════════════════════
# 5. FIGURES
# ═══════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":  "sans-serif",
    "font.size":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── Figure 1: class balance bar chart ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left: absolute counts
ax = axes[0]
bars = ax.bar(["Standard\n(label 0)", "Gen-Z\n(label 1)"],
              [n0, n1], color=[C0, C1], width=0.5)
ax.bar_label(bars, fmt="{:,.0f}", padding=4)
ax.set_title("Class distribution — full dataset", fontsize=12, fontweight="medium")
ax.set_ylabel("Number of examples")
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# Right: per-source stacked bar
ax = axes[1]
src_names = src_table.index.tolist()
colours   = CSRC[:len(src_names)]
bottom    = [0] * len(src_names)
for col, cname in zip(["standard", "gen-z"], ["Standard", "Gen-Z"]):
    vals = src_table[col].tolist()
    ax.bar(src_names, vals, bottom=bottom,
           label=cname, color=[C0 if cname == "Standard" else C1] * len(src_names),
           alpha=0.7 if cname == "Standard" else 1.0)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.set_title("Label breakdown by source", fontsize=12, fontweight="medium")
ax.set_ylabel("Number of examples")
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.legend()

fig.tight_layout()
path1 = "figures/eda_class_balance.png"
fig.savefig(path1, dpi=150, bbox_inches="tight")
plt.close(fig)
log(f"  Saved → {path1}")


# ── Figure 2: token-length distribution per label ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, label, colour, name in [
    (axes[0], 0, C0, "Standard (label 0)"),
    (axes[1], 1, C1, "Gen-Z (label 1)"),
]:
    sub = full[full["label"] == label]["n_tokens"]
    # Cap display at 99th percentile to avoid long tail squishing the plot
    cap = int(sub.quantile(0.99))
    sub_capped = sub.clip(upper=cap)
    ax.hist(sub_capped, bins=40, color=colour, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(sub.median(), color="black", linestyle="--", linewidth=1,
               label=f"median = {sub.median():.0f}")
    ax.set_title(f"Token length — {name}", fontsize=11, fontweight="medium")
    ax.set_xlabel("Token count (capped at 99th pct)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=10)

fig.tight_layout()
path2 = "figures/eda_length_distributions.png"
fig.savefig(path2, dpi=150, bbox_inches="tight")
plt.close(fig)
log(f"  Saved → {path2}")


# ── Figure 3: median token length by source dataset ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))

grouped = full.groupby(["source_dataset", "label"])["n_tokens"].median().unstack()
x       = range(len(grouped))
width   = 0.35
bars0   = ax.bar([i - width/2 for i in x], grouped[0], width,
                 label="Standard (0)", color=C0, alpha=0.9)
bars1   = ax.bar([i + width/2 for i in x], grouped[1], width,
                 label="Gen-Z (1)", color=C1, alpha=0.9)
ax.bar_label(bars0, fmt="%.1f", padding=3, fontsize=9)
ax.bar_label(bars1, fmt="%.1f", padding=3, fontsize=9)
ax.set_xticks(list(x))
ax.set_xticklabels(grouped.index.tolist())
ax.set_title("Median token length by source dataset and label",
             fontsize=12, fontweight="medium")
ax.set_ylabel("Median token count")
ax.legend()
fig.tight_layout()
path3 = "figures/eda_length_by_source.png"
fig.savefig(path3, dpi=150, bbox_inches="tight")
plt.close(fig)
log(f"  Saved → {path3}")


# ═══════════════════════════════════════════════════════════════════════════
# 6. SAVE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

summary_path = "data/eda_summary.txt"
with open(summary_path, "w") as f:
    f.write("\n".join(lines))
print(f"\nSummary saved → {summary_path}")
print("\nEDA complete.")


# ═══════════════════════════════════════════════════════════════════════════
# EXTRA: EMOJI ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

df1 = load_ds1()
df2 = load_ds2()
df3 = load_ds3()


def has_emoji(text):
    """True if text contains at least one actual emoji character."""
    return any(char in emoji_lib.EMOJI_DATA for char in str(text))

def has_smart_quotes(text):
    """True if text contains curly quotes or typographic apostrophes."""
    return bool(re.search(r'[\u2018\u2019\u201c\u201d]', str(text)))

def has_non_ascii(text):
    """True if text contains any non-ASCII character."""
    return bool(re.search(r'[^\x00-\x7F]', str(text)))

# Run a breakdown on each dataset
for df, name in [(df1, "DS1"), (df2, "DS2"), (df3, "DS3")]:
    n_emoji       = df["text"].apply(has_emoji).sum()
    n_smartquotes = df["text"].apply(has_smart_quotes).sum()
    n_other       = df["text"].apply(
        lambda t: has_non_ascii(t) and not has_emoji(t) and not has_smart_quotes(t)
    ).sum()
    total = len(df)
    print(f"\n{name}")
    print(f"  Actual emoji       : {n_emoji:,} ({n_emoji/total*100:.1f}%)")
    print(f"  Smart quotes only  : {n_smartquotes:,} ({n_smartquotes/total*100:.1f}%)")
    print(f"  Other non-ASCII    : {n_other:,} ({n_other/total*100:.1f}%)")