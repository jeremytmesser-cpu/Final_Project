# CAI5735 Final Project - Stroke Prediction (Marimo notebook)
# Group members: Jeremy Messer
# GitHub repository: https://github.com/jeremytmesser-cpu/Final_Project
import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # Import the libraries used throughout the notebook.
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    return mo, np, pd, plt


@app.cell
def _(mo):
    # Explain the project and state the research question up front.
    mo.md(
        r"""
    # Predicting Stroke From Clinical Measurements

    **Research question:** How accurately can age, average glucose level, BMI,
    hypertension and heart disease predict whether a patient has had a stroke?

    **Dataset:** Stroke Prediction Dataset by fedesoriano on Kaggle
    (https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).
    Credit to the original author; the data is for educational use only.
    """
    )
    return


@app.cell
def _(pd):
    # Load the dataset. bmi has "N/A" text values, so convert it to numbers (blanks become NaN).
    df = pd.read_csv("stroke_data.csv")
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df.head()
    return (df,)


@app.cell
def _(df, mo):
    # Show how imbalanced the outcome is, because that affects how we judge the models.
    _counts = df["stroke"].value_counts()
    mo.md(
        f"Rows: **{len(df)}**. No stroke: **{_counts[0]}**. Stroke: **{_counts[1]}** "
        f"({_counts[1] / len(df):.1%}). Missing BMI values: **{int(df['bmi'].isna().sum())}**."
    )
    return


@app.cell
def _(df):
    # Select predictor (X) and response (y) variables, then split into training and testing sets.
    # stratify=y keeps the same stroke rate in both sets because strokes are rare.
    from sklearn.model_selection import train_test_split

    features = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]
    X = df[features]
    y = df["stroke"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    return X_test, X_train, features, y_test, y_train


@app.cell
def _(X_test, X_train, pd, y_test, y_train):
    # Train three classification models. Each pipeline fills missing BMI with the median.
    # class_weight="balanced" makes the models pay more attention to the rare stroke cases.
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score

    models = {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "Decision Tree": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=10,
                class_weight="balanced", random_state=42,
            ),
        ),
    }

    # Fit each model, get predicted stroke probabilities on the test set, and score at a 0.5 threshold.
    probs = {}
    rows = []
    for _name, _model in models.items():
        _model.fit(X_train, y_train)
        _p = _model.predict_proba(X_test)[:, 1]
        probs[_name] = _p
        _pred = (_p >= 0.5).astype(int)
        _tn, _fp, _fn, _tp = confusion_matrix(y_test, _pred).ravel()
        rows.append(
            {
                "Model": _name,
                "TN": _tn, "FP": _fp, "FN": _fn, "TP": _tp,
                "Accuracy": (_tp + _tn) / (_tp + _tn + _fp + _fn),
                "Sensitivity": _tp / (_tp + _fn),
                "Specificity": _tn / (_tn + _fp),
                "AUROC": roc_auc_score(y_test, _p),
            }
        )
    results = pd.DataFrame(rows).round(3)
    results
    return confusion_matrix, models, probs, results


@app.cell
def _(plt, probs, results, y_test):
    # Plot all three ROC curves together so the models are easy to compare.
    from sklearn.metrics import roc_curve

    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _name, _p in probs.items():
        _fpr, _tpr, _ = roc_curve(y_test, _p)
        _auc = results.loc[results["Model"] == _name, "AUROC"].iloc[0]
        _ax.plot(_fpr, _tpr, label=f"{_name} (AUROC = {_auc})")
    _ax.plot([0, 1], [0, 1], "k--", label="Chance")
    _ax.set_xlabel("False positive rate (1 - specificity)")
    _ax.set_ylabel("True positive rate (sensitivity)")
    _ax.set_title("ROC curves on the test set")
    _ax.legend()
    _fig
    return (roc_curve,)


@app.cell
def _(confusion_matrix, np, plt, probs, y_test):
    # Draw a confusion matrix for each model at the default 0.5 threshold.
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for _ax, (_name, _p) in zip(_axes, probs.items()):
        _cm = confusion_matrix(y_test, (_p >= 0.5).astype(int))
        _ax.imshow(_cm, cmap="Blues")
        for (_i, _j), _v in np.ndenumerate(_cm):
            _ax.text(_j, _i, int(_v), ha="center", va="center")
        _ax.set_title(_name)
        _ax.set_xticks([0, 1], ["No stroke", "Stroke"])
        _ax.set_yticks([0, 1], ["No stroke", "Stroke"])
        _ax.set_xlabel("Predicted")
        _ax.set_ylabel("Actual")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(models, pd):
    # Demonstrate each model classifying a new, made-up patient.
    new_patient = pd.DataFrame(
        {
            "age": [72],
            "avg_glucose_level": [185.0],
            "bmi": [31.0],
            "hypertension": [1],
            "heart_disease": [0],
        }
    )
    demo = pd.DataFrame(
        {
            "Model": list(models.keys()),
            "Predicted stroke probability": [
                round(float(_m.predict_proba(new_patient)[0, 1]), 3) for _m in models.values()
            ],
            "Predicted class (0.5 threshold)": [
                int(_m.predict(new_patient)[0]) for _m in models.values()
            ],
        }
    )
    demo
    return


@app.cell
def _(pd, probs, y_test):
    # Check how the chosen model (Logistic Regression) behaves at different thresholds.
    _p = probs["Logistic Regression"]
    _rows = []
    for _t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        _pred = (_p >= _t).astype(int)
        _tp = int(((_pred == 1) & (y_test == 1)).sum())
        _fn = int(((_pred == 0) & (y_test == 1)).sum())
        _fp = int(((_pred == 1) & (y_test == 0)).sum())
        _tn = int(((_pred == 0) & (y_test == 0)).sum())
        _rows.append(
            {
                "Threshold": _t,
                "Sensitivity": round(_tp / (_tp + _fn), 3),
                "Specificity": round(_tn / (_tn + _fp), 3),
                "Missed strokes (FN)": _fn,
                "False alarms (FP)": _fp,
            }
        )
    pd.DataFrame(_rows)
    return


@app.cell
def _(mo):
    # Written justification for the model choice and threshold.
    mo.md(
        r"""
    ## Model comparison and threshold

    **Best model: Logistic Regression.** It has the highest AUROC (0.841, versus
    0.836 for the random forest and 0.806 for the decision tree), the best accuracy
    and specificity, and a sensitivity within one patient of the random forest. It is also
    the simplest and easiest to explain to clinicians, so there is no reason to prefer a
    more complex model that does not perform better.

    **Threshold: 0.5 (with class weights balanced).** Missing a stroke is much more
    costly than a false alarm, so we want high sensitivity. At 0.5 the model already
    catches about 79% of strokes. Because strokes are rare, there are already many more
    false alarms than true detections; lowering the threshold further would raise
    sensitivity a little but flood the clinic with false positives. The table above shows
    this trade-off. This model is a screening aid, not a diagnosis.
    """
    )
    return


if __name__ == "__main__":
    app.run()
