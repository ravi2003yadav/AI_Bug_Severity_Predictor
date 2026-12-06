import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_bug_reports.csv"
RESULTS_DIR = ROOT / "results"

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["cleaned_description", "Severity Label"]).copy()

X = df["cleaned_description"].astype(str)
y = df["Severity Label"].astype(str)
groups = pd.factorize(X)[0]

all_classes = sorted(y.unique())

# First split: approximately 70% training, 30% remaining.
split_1 = GroupShuffleSplit(
    n_splits=1, train_size=0.70, random_state=42
)
train_idx, remaining_idx = next(split_1.split(X, y, groups))

# Second split: divide remaining data approximately equally.
remaining_groups = groups[remaining_idx]

split_2 = GroupShuffleSplit(
    n_splits=1, train_size=0.50, random_state=42
)
val_rel, test_rel = next(
    split_2.split(
        X.iloc[remaining_idx],
        y.iloc[remaining_idx],
        remaining_groups
    )
)

val_idx = remaining_idx[val_rel]
test_idx = remaining_idx[test_rel]

X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

# Verify description groups do not overlap.
train_groups = set(groups[train_idx])
val_groups = set(groups[val_idx])
test_groups = set(groups[test_idx])

overlaps = {
    "Train vs Validation": len(train_groups & val_groups),
    "Train vs Test": len(train_groups & test_groups),
    "Validation vs Test": len(val_groups & test_groups)
}

print("GROUP OVERLAP:")
for name, count in overlaps.items():
    print(f"{name}: {count}")

if any(overlaps.values()):
    raise RuntimeError("Description groups overlap. Stopping.")

# Display class distributions before training.
print("\nSPLIT SIZES:")
for name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    print(f"\n{name}: {len(labels)} records")
    print(labels.value_counts().reindex(all_classes, fill_value=0))

# Require every class in training and test.
missing_train = set(all_classes) - set(y_train.unique())
missing_test = set(all_classes) - set(y_test.unique())

if missing_train or missing_test:
    print("\nSTOPPING: A severity class is missing.")
    print("Missing from training:", sorted(missing_train))
    print("Missing from test:", sorted(missing_test))
    raise SystemExit(1)

# Train final model using training + validation.
X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_val_tfidf = vectorizer.fit_transform(X_train_val)
X_test_tfidf = vectorizer.transform(X_test)

model = LinearSVC(
    C=0.1,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

model.fit(X_train_val_tfidf, y_train_val)
predictions = model.predict(X_test_tfidf)
# Save all group-aware test predictions for later analysis
all_test_results = pd.DataFrame({
    "Actual Severity": y_test.values,
    "Predicted Severity": predictions,
    "Original Description": df.iloc[test_idx]["Short Description"].values,
    "Cleaned Description": X_test.values
})

all_test_results.to_csv(
    RESULTS_DIR / "grouped_all_test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test, predictions, average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

report = classification_report(
    y_test,
    predictions,
    labels=model.classes_,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

print("\nGROUP-AWARE RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))
print("\nClassification report:")
print(report)

RESULTS_DIR.mkdir(exist_ok=True)

with open(
    RESULTS_DIR / "grouped_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("GROUP-AWARE EVALUATION\n\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n")
    file.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
    file.write(report)

pd.DataFrame(
    matrix,
    index=model.classes_,
    columns=model.classes_
).to_csv(RESULTS_DIR / "grouped_confusion_matrix.csv")

print("\nSeparate results saved in:", RESULTS_DIR)
print("Existing model artifacts were not modified.")
# --------------------------------------------------
# 8. Save misclassified test examples for inspection
# --------------------------------------------------

test_results = pd.DataFrame({
    "Actual Severity": y_test.values,
    "Predicted Severity": predictions,
    "Original Description": df.iloc[test_idx]["Short Description"].values,
    "Cleaned Description": X_test.values
})

# Focus on Major and Minor reports predicted as Normal.
focused_errors = test_results[
    test_results["Actual Severity"].isin(["major", "minor"])
    & (test_results["Predicted Severity"] == "normal")
].copy()

error_path = RESULTS_DIR / "grouped_major_minor_as_normal.csv"

focused_errors.to_csv(error_path, index=False, encoding="utf-8-sig")

print("\nMajor/Minor reports predicted as Normal:", len(focused_errors))
print("Diagnostic examples saved to:", error_path)

print("\nFirst 10 examples:")
print(focused_errors.head(10).to_string(index=False))