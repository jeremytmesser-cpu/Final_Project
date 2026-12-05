# Predicting Stroke From Clinical Measurements (CAI5735 Final Project)

**Group members:** Jeremy Messer and James Jobczynski

**Research question:** How accurately can age, average glucose level, BMI, hypertension and heart disease predict whether a patient has had a stroke?

## Links
- **Interactive app (GitHub Pages):** https://jeremytmesser-cpu.github.io/Final_Project/
- **Video (YouTube):** (https://youtu.be/xthYTEGcW2A)
- **Notebook:** `stroke_notebook.py` (Marimo)

## Dataset
[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano on Kaggle (5,110 patients, 249 strokes). Saved here as `stroke_data.csv`. Educational use only.

## Running the notebook
1. Install the packages: `pip install marimo pandas numpy scikit-learn matplotlib`
2. Keep `stroke_data.csv` in the same folder as `stroke_notebook.py`.
3. Run `marimo edit stroke_notebook.py` (interactive) or `marimo run stroke_notebook.py` (read-only).

## What is in the notebook
Three classifiers (logistic regression, decision tree, random forest), each with a confusion matrix, accuracy, sensitivity, specificity, ROC curve with AUROC and a new-patient demo. It also compares the models with 5-fold cross-validation on the training data and a majority-class baseline, justifies the best model (logistic regression) and a 0.40 threshold, and lists limitations.

## The app
`docs/index.html` and `docs/data.json` make up the GitHub Pages site. `build_app_data.py` regenerates `docs/data.json` from the notebook (`python build_app_data.py`).

This is a classroom project, not medical advice.
