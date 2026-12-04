# CAI5735 Final Project - Stroke Prediction (Marimo notebook)
# Group members: Jeremy Messer, James Jobczynski
# GitHub repository: https://github.com/jeremytmesser-cpu/Final_Project
import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    # GitHub repository: https://github.com/jeremytmesser-cpu/Final_Project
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

    **Group members:** Jeremy Messer and James Jobczynski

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
            RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                   class_weight="balanced", random_state=42),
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
                "Precision": _tp / (_tp + _fp) if _tp + _fp else 0.0,
            }
        )
    results = pd.DataFrame(rows)
    results.round(3)
    return confusion_matrix, models, probs, results


@app.cell
def _(plt, probs, results, y_test):
    # Plot all three ROC curves together so the models are easy to compare.
    from sklearn.metrics import roc_curve

    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _name, _p in probs.items():
        _fpr, _tpr, _ = roc_curve(y_test, _p)
        _auc = results.loc[results["Model"] == _name, "AUROC"].iloc[0]
        _ax.plot(_fpr, _tpr, label=f"{_name} (AUROC = {_auc:.3f})")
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
            "Stroke classification score": [
                round(float(_m.predict_proba(new_patient)[0, 1]), 3) for _m in models.values()
            ],
            "Predicted class (0.5 threshold)": [
                int(_m.predict_proba(new_patient)[0, 1] >= 0.5) for _m in models.values()
            ],
        }
    )
    demo
    return (demo,)


@app.cell
def _(X_train, y_train, models, pd):
    # Select model and threshold using training-only out-of-fold predictions.
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score as cv_auc, confusion_matrix as cv_cm
    _cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {}
    cv_probs = {}
    for _name, _model in models.items():
        _p = cross_val_predict(_model, X_train, y_train, cv=_cv, method="predict_proba")[:, 1]
        cv_probs[_name] = _p
        cv_scores[_name] = cv_auc(y_train, _p)
    selected_model = max(cv_scores, key=cv_scores.get)
    _rows = []
    for _t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        _tn, _fp, _fn, _tp = cv_cm(y_train, cv_probs[selected_model] >= _t, labels=[0, 1]).ravel()
        _rows.append({"Threshold": _t, "Sensitivity": _tp/(_tp+_fn), "Specificity": _tn/(_tn+_fp)})
    cv_thresholds = pd.DataFrame(_rows)
    # Illustrative screening target, not a clinically validated requirement.
    _eligible = cv_thresholds[cv_thresholds.Sensitivity >= 0.80]
    selected_threshold = float((_eligible if len(_eligible) else cv_thresholds).sort_values(
        ["Specificity", "Sensitivity"] if len(_eligible) else ["Sensitivity", "Specificity"], ascending=False).iloc[0].Threshold)
    pd.DataFrame({"Model": list(cv_scores), "Training CV AUROC": list(cv_scores.values())})
    return cv_scores, cv_thresholds, selected_model, selected_threshold


@app.cell
def _(pd, results, cv_scores, y_test):
    # Compare all models with a no-stroke baseline; precision is undefined for no flags.
    comparison = results.copy()
    comparison["Training CV AUROC"] = comparison.Model.map(cv_scores)
    _n0 = int((y_test == 0).sum())
    _n1 = int((y_test == 1).sum())
    comparison = pd.concat([comparison, pd.DataFrame([{
        "Model": "Majority-class baseline", "TN": _n0, "FP": 0, "FN": _n1, "TP": 0,
        "Accuracy": _n0 / (_n0 + _n1), "Sensitivity": 0.0, "Specificity": 1.0,
        "AUROC": 0.5, "Precision": float("nan"), "Training CV AUROC": 0.5,
    }])], ignore_index=True)
    comparison.round(3)
    return (comparison,)


@app.cell
def _(cv_thresholds):
    # Display training-only threshold evidence separately from held-out evaluation.
    cv_thresholds.round(3)
    return


@app.cell
def _(pd, probs, y_test, selected_model, selected_threshold):
    # Evaluate the selected model on held-out records across thresholds.
    _rows = []
    for _t in sorted(set([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, selected_threshold])):
        _pred = probs[selected_model] >= _t
        _tp = int((_pred & (y_test == 1)).sum())
        _fn = int((~_pred & (y_test == 1)).sum())
        _fp = int((_pred & (y_test == 0)).sum())
        _tn = int((~_pred & (y_test == 0)).sum())
        _rows.append({"Model": selected_model, "Threshold": _t, "Selected": _t == selected_threshold,
                      "Sensitivity": _tp/(_tp+_fn), "Specificity": _tn/(_tn+_fp),
                      "Precision": _tp/(_tp+_fp) if _tp+_fp else 0.0,
                      "TP": _tp, "FN": _fn, "FP": _fp, "TN": _tn, "Flagged": _tp+_fp})
    threshold_results = pd.DataFrame(_rows)
    threshold_results.round(3)
    return (threshold_results,)


@app.cell
def _(mo, results, cv_scores, selected_model, selected_threshold, threshold_results, y_test):
    # Explain the model choice, threshold trade-off and limitations.
    _r = results.set_index("Model").loc[selected_model]
    _t = threshold_results.loc[threshold_results.Selected].iloc[0]
    _rf = results.set_index("Model").loc["Random Forest"]
    _lr = results.set_index("Model").loc["Logistic Regression"]
    _baseline = (y_test == 0).mean()
    _default = threshold_results.loc[threshold_results.Threshold == 0.5].iloc[0]
    mo.md(f"""
    ## Model comparison and threshold

    The majority-class baseline achieves {_baseline:.1%} test accuracy while identifying no stroke cases.
    We selected {selected_model} using the highest training cross-validation AUROC ({cv_scores[selected_model]:.3f}).
    Its held-out AUROC was {_r.AUROC:.3f}, with sensitivity {_r.Sensitivity:.1%} and specificity {_r.Specificity:.1%} at the default threshold.
    At the default threshold, random forest has accuracy {_rf.Accuracy:.1%}, sensitivity {_rf.Sensitivity:.1%}, specificity {_rf.Specificity:.1%}, precision {_rf.Precision:.1%} and test AUROC {_rf.AUROC:.3f}. Logistic regression has accuracy {_lr.Accuracy:.1%}, sensitivity {_lr.Sensitivity:.1%}, specificity {_lr.Specificity:.1%}, precision {_lr.Precision:.1%} and test AUROC {_lr.AUROC:.3f}. The test AUROC difference alone does not establish statistical superiority. Logistic regression is relatively interpretable. Accuracy alone is misleading because stroke cases are rare.

    ## Threshold justification

    We chose a threshold of {selected_threshold:.2f} using training-only cross-validation, aiming for at least 80% sensitivity and maximizing specificity among eligible thresholds (or maximizing sensitivity if none qualify).
    On the held-out test set this flags {int(_t.Flagged)} records, identifies {int(_t.TP)} stroke cases, misses {int(_t.FN)}, and produces {int(_t.FP)} false positives. Sensitivity is {_t.Sensitivity:.1%} and specificity is {_t.Specificity:.1%}.
    Compared with 0.50, this changes detected cases by {int(_t.TP-_default.TP):+d}, false positives by {int(_t.FP-_default.FP):+d}, and flagged records by {int(_t.Flagged-_default.Flagged):+d}.

    ## Limitations

    The 80% target is an illustrative screening preference, not a clinical standard. Class weighting may distort probability calibration.
    This dataset records stroke status; timing, representativeness and external validity are uncertain. The model is educational and not suitable for diagnosis or prospective clinical risk prediction.
    
    **AI assistance:** ChatGPT assisted with code revision, numerical checks and drafting the interpretation. The team should review and understand the final analysis.
    """)
    return


if __name__ == "__main__":
    app.run()

