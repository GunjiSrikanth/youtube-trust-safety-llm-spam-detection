"""Step 1 baseline: simple keyword/regex rules. Anything the LLM does should beat this."""
import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    r"https?://", r"www\.", r"\.com\b", r"check (out|my|this)", r"subscribe", r"my (channel|video|page|song|music)",
    r"follow me", r"click", r"\bfree\b", r"giveaway", r"\bwin\b", r"visit", r"plz|please (like|sub|visit|watch)",
    r"\bsub (4|for|to)\b", r"\$\d+", r"make money", r"earn",
]
RX = re.compile("|".join(PATTERNS), re.I)

for split in ["dev", "eval"]:
    df = pd.read_csv(ROOT / f"data/{split}_sample.csv")
    df["pred"] = df.text.apply(lambda t: "spam" if RX.search(t) else "not_spam")
    df["reason"] = ""
    df[["id", "pred", "reason"]].to_csv(ROOT / f"predictions/rules_baseline_{split}.csv", index=False)
    print(f"wrote predictions/rules_baseline_{split}.csv")
