"""
sample_reddit.py
=======================
Streams r/CasualConversation JSONL files, filters, stratifies by year,
and outputs a clean CSV ready for annotation.
"""

import json
import csv
import random
import argparse
import re
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MIN_WORDS = 20
MAX_WORDS = 300
START_YEAR = 2018
END_YEAR   = 2025   # inclusive

BOT_ACCOUNTS = {
    "AutoModerator", "bot", "BotDefense", "reddit", "snapshillbot", "repostsleuthbot",
    "remindmebot", "clashofstatsbot", "savevideo", "vredditdownloader",
    "flair_helper", "casualconversation-modteam", "comment-nuke",
    "bot-bouncer", "admin-tattler", "drawing-app", 
    "clickerquicker", "rapidremover", "human-verifier",
    "automod-app", "queue-pruner", "evasion-guard", "social-blacklist",
    "misterdrprof", "LionGhost", "MajorParadox",
    "tizorres", "Tetizeraz", "FillsYourNiche",
    "DJHamster", "dragonesszena", "ThereIsAThingForThat",
    "CasualMods", "EponaMom", "Pedantichrist", "rossy78",
    "WizKvothe", "kingkaynl", "OnTreeWatch"
}

DELETED_TOKENS = {"[deleted]", "[removed]", ""}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    return len(text.split())

def clean_text(text: str) -> str:
    """Strip markdown links, excess whitespace."""
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)   # [label](url) → label
    text = re.sub(r"http\S+", "", text)                       # bare URLs
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_bot(author: str) -> bool:
    a = author.lower()
    return a in BOT_ACCOUNTS or a.endswith("bot") or a.startswith("bot_")

def extract_year(record: dict) -> int | None:
    ts = record.get("created_utc") or record.get("created")
    if ts is None:
        return None
    try:
        import datetime
        return datetime.datetime.utcfromtimestamp(float(ts)).year
    except Exception:
        return None

def get_text(record: dict, source: str) -> str | None:
    """Pull the body / selftext from a record."""
    if source == "comment":
        body = record.get("body", "")
    else:
        title = record.get("title", "")
        self_  = record.get("selftext", "")
        body   = f"{title} {self_}".strip() if self_ not in DELETED_TOKENS else title
    return body if body not in DELETED_TOKENS else None

# ---------------------------------------------------------------------------
# Streaming pass
# ---------------------------------------------------------------------------

def stream_file(path: str, source: str):
    """Yield clean, filtered records from a JSONL file one line at a time."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            author = rec.get("author", "")
            if not author or author in DELETED_TOKENS or is_bot(author):
                continue

            raw_text = get_text(rec, source)
            if not raw_text:
                continue

            text = clean_text(raw_text)
            wc   = word_count(text)
            if not (MIN_WORDS <= wc <= MAX_WORDS):
                continue

            year = extract_year(rec)
            if year is None or not (START_YEAR <= year <= END_YEAR):
                continue

            yield {
                "id":     rec.get("id", ""),
                "source": source,
                "author": author,
                "year":   year,
                "text":   text,
            }

# ---------------------------------------------------------------------------
# Stratified reservoir sampling
# ---------------------------------------------------------------------------

def stratified_sample(records_by_year: dict, n: int, rng: random.Random) -> list:
    """
    Sample n items spread evenly across years.
    """
    years = sorted(records_by_year.keys())
    per_year = max(1, n // len(years))
    sampled  = []

    for yr in years:
        pool = records_by_year[yr]
        k    = min(per_year, len(pool))
        sampled.extend(rng.sample(pool, k))

    all_remaining = [r for yr in years for r in records_by_year[yr]
                     if r not in sampled]
    shortfall = n - len(sampled)
    if shortfall > 0 and all_remaining:
        sampled.extend(rng.sample(all_remaining, min(shortfall, len(all_remaining))))

    rng.shuffle(sampled)
    return sampled[:n]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comments", required=True)
    parser.add_argument("--posts",    required=True)
    parser.add_argument("--output",   default="data/sample_to_label.csv")
    parser.add_argument("--n",        type=int, default=300,
                        help="Total items to sample (split 80/20 comments/posts)")
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    n_comments = int(args.n * 0.80)
    n_posts    = args.n - n_comments

    print(f"Streaming comments from {args.comments} ...")
    comment_buckets: dict[int, list] = defaultdict(list)
    for rec in stream_file(args.comments, "comment"):
        comment_buckets[rec["year"]].append(rec)

    print(f"  Kept {sum(len(v) for v in comment_buckets.values()):,} candidate comments.")

    print(f"Streaming posts from {args.posts} ...")
    post_buckets: dict[int, list] = defaultdict(list)
    for rec in stream_file(args.posts, "post"):
        post_buckets[rec["year"]].append(rec)

    print(f"  Kept {sum(len(v) for v in post_buckets.values()):,} candidate posts.")

    print("Sampling ...")
    comments_sample = stratified_sample(comment_buckets, n_comments, rng)
    posts_sample    = stratified_sample(post_buckets,    n_posts,    rng)

    combined = comments_sample + posts_sample
    rng.shuffle(combined)

    for i, rec in enumerate(combined, 1):
        rec["label_id"] = i

    out_path = Path(args.output)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["label_id", "id", "source", "year", "author", "text"])
        writer.writeheader()
        writer.writerows(combined)

    print(f"\nDone. {len(combined)} items written to {out_path}")
    print("Year distribution:")
    from collections import Counter
    counts = Counter(r["year"] for r in combined)
    for yr in sorted(counts):
        print(f"  {yr}: {counts[yr]}")
    print("Source distribution:")
    src = Counter(r["source"] for r in combined)
    for s, c in src.items():
        print(f"  {s}: {c}")

if __name__ == "__main__":
    main()