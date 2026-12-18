"""Step 4: score every predictions/*_<split>.csv against that split's labels; write results/results.md and results/misses_<run>.csv."""
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
GOLD = {s: pd.read_csv(ROOT / f"data/{s}_sample.csv") for s in ["dev", "eval"]}
rows, cms = [], {}
for p in sorted((ROOT / "predictions").glob("*.csv")):
    split = p.stem.rsplit("_", 1)[1]  # file names end in _dev or _eval
    pred = pd.read_csv(p).fillna({"reason": ""})
    m = GOLD[split].merge(pred, on="id", how="inner")
    if m.empty:
        continue
    unusable = (~m.pred.isin(["spam", "not_spam"])).sum()
    y_pred = m.pred.where(m.pred.isin(["spam", "not_spam"]), "not_spam")  # unusable replies count as 'not_spam'
    pr, rc, f1, _ = precision_recall_fscore_support(m.label, y_pred, pos_label="spam", average="binary", zero_division=0)
    acc = (m.label == y_pred).mean()
    tn, fp, fn, tp = confusion_matrix(m.label, y_pred, labels=["not_spam", "spam"]).ravel()
    rows.append({"run": p.stem.rsplit("_", 1)[0], "split": split, "n": len(m), "precision": pr, "recall": rc, "F1": f1, "accuracy": acc,
                 "TP": tp, "FP": fp, "FN": fn, "TN": tn, "unusable_replies": int(unusable)})
    miss = m[m.label != y_pred].assign(error_type=lambda d: d.label.map({"spam": "missed spam (FN)", "not_spam": "false alarm (FP)"}))
    miss[["id", "text", "label", "pred", "error_type", "reason"]].to_csv(ROOT / f"results/misses_{p.stem}.csv", index=False)

res = pd.DataFrame(rows)
fmt = res.copy()
for c in ["precision", "recall", "F1", "accuracy"]:
    fmt[c] = fmt[c].map("{:.3f}".format)
md = "| " + " | ".join(fmt.columns) + " |\n|" + "---|" * len(fmt.columns) + "\n"
md += "\n".join("| " + " | ".join(map(str, r)) + " |" for r in fmt.values)
(ROOT / "results/results.md").write_text(md + "\n")
print(md)
