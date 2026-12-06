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
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_bug_reports.csv"
RESULTS_DIR = ROOT / "results"

# --------------------------------------------------
# 1. Load data and reproduce the exact same split
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["cleaned_description", "Severity Label"]).copy()

X = df["cleaned_description"].astype(str)
y = df["Severity Label"].astype(str)
groups = pd.factorize(X)[0]

split_1 = GroupShuffleSplit(
    n_splits=1, train_size=0.70, random_state=42
)
train_idx, remaining_idx = next(split_1.split(X, y, groups))

split_2 = GroupShuffleSplit(
    n_splits=1, train_size=0.50, random_state=42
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

X_train_val = pd.concat([
    X.iloc[train_idx],
    X.iloc[val_idx]
])
y_train_val = pd.concat([
    y.iloc[train_idx],
    y.iloc[val_idx]
])

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

# --------------------------------------------------
# 2. Create TF-IDF features
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train_val)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------------------------------
# 3. Define two weighting strategies
# --------------------------------------------------

classes = np.sort(y_train_val.unique())

balanced_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_val
)

sqrt_weights = np.sqrt(balanced_weights)

strategies = {
    "balanced": dict(zip(classes, balanced_weights)),
    "sqrt_inverse_frequency": dict(zip(classes, sqrt_weights))
}

# --------------------------------------------------
# 4. Train and evaluate separately
# --------------------------------------------------

results = []

for strategy_name, weights in strategies.items():

    print("\nTesting:", strategy_name)

    model = LinearSVC(
        C=0.1,
        class_weight=weights,
        max_iter=5000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train_val)
    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Strategy": strategy_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Major Recall": report["major"]["recall"],
        "Minor Recall": report["minor"]["recall"],
        "Major F1": report["major"]["f1-score"],
        "Minor F1": report["minor"]["f1-score"]
    })

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Major Recall:", round(report["major"]["recall"], 4))
    print("Minor Recall:", round(report["minor"]["recall"], 4))

# --------------------------------------------------
# 5. Save separate comparison results
# --------------------------------------------------

comparison = pd.DataFrame(results)

print("\nCLASS-WEIGHT COMPARISON")
print(comparison.to_string(index=False))

RESULTS_DIR.mkdir(exist_ok=True)

output_path = RESULTS_DIR / "grouped_class_weight_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nComparison saved to:", output_path)
print("Existing models and reports were not modified.")