"""Clean the raw dataset, hold out a stratified evaluation sample, keep the rest for training a reference model."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, N_EVAL, N_DEV = 42, 300, 100  # eval = final test (150/150); dev = for prompt iteration (50/50)

raw = pd.read_csv(ROOT / "data/raw_youtube_spam.csv")
df = pd.DataFrame({
    "id": raw["COMMENT_ID"],
    "text": raw["CONTENT"].astype(str).str.replace("\ufeff", "", regex=False).str.strip(),
    "label": raw["CLASS"].map({1: "spam", 0: "not_spam"}),
}).dropna().drop_duplicates(subset="text")

ev = pd.concat([df[df.label == lab].sample(N_EVAL // 2, random_state=SEED) for lab in ["spam", "not_spam"]])
rest = df.drop(ev.index)
dev = pd.concat([rest[rest.label == lab].sample(N_DEV // 2, random_state=SEED) for lab in ["spam", "not_spam"]])
train = rest.drop(dev.index)
dev.sample(frac=1, random_state=SEED).to_csv(ROOT / "data/dev_sample.csv", index=False)

ev.sample(frac=1, random_state=SEED).to_csv(ROOT / "data/eval_sample.csv", index=False)
train.to_csv(ROOT / "data/train_rest.csv", index=False)
print(f"after de-dup: {len(df)} | eval: {len(ev)} | dev: {len(dev)} | train: {len(train)}")
print(ev.label.value_counts().to_string())
