import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_bug_reports.csv"
RESULTS_DIR = ROOT / "results"

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["cleaned_description", "Severity Label"]).copy()

X = df["cleaned_description"].astype(str)
y = df["Severity Label"].astype(str)
groups = pd.factorize(X)[0]

# --------------------------------------------------
# 2. Reproduce group-aware 70/15/15 split
# --------------------------------------------------

split_1 = GroupShuffleSplit(
    n_splits=1,
    train_size=0.70,
    random_state=42
)

train_idx, remaining_idx = next(
    split_1.split(X, y, groups)
)

split_2 = GroupShuffleSplit(
    n_splits=1,
    train_size=0.50,
    random_state=42
)

val_rel, test_rel = next(
    split_2.split(
        X.iloc[remaining_idx],
        y.iloc[remaining_idx],
        groups[remaining_idx]
    )
)

val_idx = remaining_idx[val_rel]
test_idx = remaining_idx[test_rel]

X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

# Verify group separation.
train_groups = set(groups[train_idx])
val_groups = set(groups[val_idx])
test_groups = set(groups[test_idx])

assert not (train_groups & val_groups)
assert not (train_groups & test_groups)
assert not (val_groups & test_groups)

print("Group overlap verification: PASSED")
print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))

# --------------------------------------------------
# 3. Fit TF-IDF using training data only
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

# --------------------------------------------------
# 4. Compare C values on validation set
# --------------------------------------------------

C_VALUES = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5]

validation_results = []
best_C = None
best_macro_f1 = -1

for C in C_VALUES:

    model = LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_val_tfidf)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(y_val, predictions)

    validation_results.append({
        "C": C,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    print(
        f"C={C} | Accuracy={accuracy:.4f} "
        f"| Macro F1={macro_f1:.4f}"
    )

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_C = C

print("\nSelected C:", best_C)
print("Best validation Macro F1:", round(best_macro_f1, 4))

# --------------------------------------------------
# 5. Retrain using training + validation
# --------------------------------------------------

X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

final_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_val_tfidf = final_vectorizer.fit_transform(X_train_val)
X_test_tfidf = final_vectorizer.transform(X_test)

final_model = LinearSVC(
    C=best_C,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

final_model.fit(X_train_val_tfidf, y_train_val)

# --------------------------------------------------
# 6. Evaluate selected model on test set once
# --------------------------------------------------

test_predictions = final_model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, test_predictions)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

report = classification_report(
    y_test,
    test_predictions,
    zero_division=0
)

print("\nFINAL GROUP-AWARE TUNED MODEL")
print("Selected C:", best_C)
print("Test Accuracy:", round(accuracy, 4))
print("Test Macro F1:", round(macro_f1, 4))
print("Test Weighted F1:", round(weighted_f1, 4))
print("\nClassification Report:")
print(report)

# --------------------------------------------------
# 7. Save separate experiment results
# --------------------------------------------------

RESULTS_DIR.mkdir(exist_ok=True)

pd.DataFrame(validation_results).to_csv(
    RESULTS_DIR / "grouped_svm_validation_tuning.csv",
    index=False
)

with open(
    RESULTS_DIR / "grouped_svm_tuned_test_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Selected C: {best_C}\n")
    file.write(f"Test Accuracy: {accuracy:.4f}\n")
    file.write(f"Test Macro F1: {macro_f1:.4f}\n")
    file.write(f"Test Weighted F1: {weighted_f1:.4f}\n\n")
    file.write(report)

print("\nSeparate tuning results saved in:", RESULTS_DIR)
print("Existing models and reports were not modified.")
