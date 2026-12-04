# Builds docs/data.json for the GitHub Pages app from the Marimo notebook's results.
# Run from the repo folder:  python build_app_data.py
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import stroke_notebook as n
from sklearn.metrics import roc_auc_score, roc_curve

_, d = n.app.run()
df, models, probs, y_test, feats = d["df"], d["models"], d["probs"], d["y_test"].values, d["features"]


def tree_json(t):
    v = t.value[:, 0, :]
    p = v[:, 1] / v.sum(axis=1)
    return {
        "f": t.feature.tolist(),
        "t": [round(float(x), 4) for x in t.threshold],
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "p": [round(float(x), 4) for x in p],
    }


out = {"features": feats}
nn, st = len(df), int(df["stroke"].sum())
out["meta"] = {
    "n": nn, "strokes": st, "rate": st / nn,
    "nTest": int(len(y_test)), "strokesTest": int(y_test.sum()),
    "nTrain": nn - int(len(y_test)), "bmiMissing": int(df["bmi"].isna().sum()),
}
hist = {}
for col in ["age", "avg_glucose_level", "bmi"]:
    v = df[col].dropna()
    edges = np.linspace(v.min(), v.max(), 26)
    hist[col] = {
        "edges": [round(float(e), 2) for e in edges],
        "no": np.histogram(df.loc[df.stroke == 0, col].dropna(), bins=edges, density=True)[0].round(5).tolist(),
        "yes": np.histogram(df.loc[df.stroke == 1, col].dropna(), bins=edges, density=True)[0].round(5).tolist(),
    }
out["hist"] = hist
out["rates"] = {
    c: {
        k: {"n": int((df[c] == val).sum()), "rate": float(df.loc[df[c] == val, "stroke"].mean())}
        for k, val in [("yes", 1), ("no", 0)]
    }
    for c in ["hypertension", "heart_disease"]
}

mj = {}
lr = models["Logistic Regression"]
imp, sc, clf = lr.steps[0][1], lr.steps[1][1], lr.steps[2][1]
mj["Logistic Regression"] = {
    "type": "lr", "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
    "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
}
mj["Decision Tree"] = {"type": "tree", "tree": tree_json(models["Decision Tree"].steps[-1][1].tree_)}
mj["Random Forest"] = {
    "type": "rf",
    "trees": [tree_json(e.tree_) for e in models["Random Forest"].steps[-1][1].estimators_],
}
out["models"] = mj

ev = {}
ths = [round(0.05 * k, 2) for k in range(1, 20)]
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(150, len(fpr))).astype(int))
    thr = {}
    for t in ths:
        pred = (p >= t).astype(int)
        thr[f"{t:.2f}"] = {
            "tp": int(((pred == 1) & (y_test == 1)).sum()), "fn": int(((pred == 0) & (y_test == 1)).sum()),
            "fp": int(((pred == 1) & (y_test == 0)).sum()), "tn": int(((pred == 0) & (y_test == 0)).sum()),
        }
    ev[name] = {
        "auc": float(roc_auc_score(y_test, p)), "cvAuc": float(d["cv_scores"][name]),
        "roc": [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx],
        "thr": thr,
    }
out["eval"] = ev
n0, n1 = int((y_test == 0).sum()), int(y_test.sum())
out["baseline"] = {"accuracy": n0 / (n0 + n1), "tp": 0, "fn": n1, "fp": 0, "tn": n0}
out["selected"] = {"model": d["selected_model"], "threshold": d["selected_threshold"]}
out["trainThr"] = d["cv_thresholds"].round(4).to_dict("records")

os.makedirs("docs", exist_ok=True)
with open("docs/data.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("wrote docs/data.json", round(os.path.getsize("docs/data.json") / 1024), "KB")

# Reference predictions so the JavaScript can be checked against scikit-learn.
pt = pd.DataFrame([[72, 185.0, 31.0, 1, 0]], columns=feats)
print("CHECK age72 glu185 bmi31 htn1 hd0:", {k: round(float(m.predict_proba(pt)[0, 1]), 4) for k, m in models.items()})
