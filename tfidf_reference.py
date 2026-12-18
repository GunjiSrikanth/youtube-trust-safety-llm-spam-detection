"""Reference point: classic TF-IDF + logistic regression trained on the ~1.6k comments NOT in the dev or eval samples."""
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
train = pd.read_csv(ROOT / "data/train_rest.csv")
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True),
                      LogisticRegression(max_iter=1000, random_state=0))
model.fit(train.text, train.label)
for split in ["dev", "eval"]:
    ev = pd.read_csv(ROOT / f"data/{split}_sample.csv")
    ev["pred"] = model.predict(ev.text)
    ev["reason"] = ""
    ev[["id", "pred", "reason"]].to_csv(ROOT / f"predictions/tfidf_logreg_{split}.csv", index=False)
    print(f"wrote predictions/tfidf_logreg_{split}.csv")
