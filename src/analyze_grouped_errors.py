import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "results" / "grouped_all_test_predictions.csv"
RESULTS_DIR = ROOT / "results"

df = pd.read_csv(INPUT_PATH)

# Keep only Major and Minor reports.
df = df[df["Actual Severity"].isin(["major", "minor"])].copy()

# Separate correct predictions from reports predicted as Normal.
correct = df[
    df["Actual Severity"] == df["Predicted Severity"]
].copy()

predicted_normal = df[
    df["Predicted Severity"] == "normal"
].copy()

print("MAJOR AND MINOR ERROR ANALYSIS")
print("\nTotal Major/Minor reports:", len(df))
print("Correctly classified:", len(correct))
print("Predicted as Normal:", len(predicted_normal))

print("\nCORRECT PREDICTIONS BY ACTUAL CLASS")
print(correct["Actual Severity"].value_counts())

print("\nPREDICTED AS NORMAL BY ACTUAL CLASS")
print(predicted_normal["Actual Severity"].value_counts())

# Save separate examples for manual inspection.
correct.to_csv(
    RESULTS_DIR / "grouped_major_minor_correct.csv",
    index=False,
    encoding="utf-8-sig"
)

predicted_normal.to_csv(
    RESULTS_DIR / "grouped_major_minor_predicted_normal.csv",
    index=False,
    encoding="utf-8-sig"
)

# Find frequent terms separately in each group.
def show_common_terms(data, title):
    print(f"\n{title}")

    if data.empty:
        print("No examples available.")
        return

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=25,
        ngram_range=(1, 1)
    )

    matrix = vectorizer.fit_transform(
        data["Cleaned Description"].fillna("").astype(str)
    )

    frequencies = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    term_counts = (
        pd.DataFrame({
            "Term": terms,
            "Frequency": frequencies
        })
        .sort_values("Frequency", ascending=False)
    )

    print(term_counts.head(20).to_string(index=False))


for severity in ["major", "minor"]:
    show_common_terms(
        correct[correct["Actual Severity"] == severity],
        f"CORRECTLY CLASSIFIED {severity.upper()} TERMS"
    )

    show_common_terms(
        predicted_normal[
            predicted_normal["Actual Severity"] == severity
        ],
        f"{severity.upper()} PREDICTED AS NORMAL TERMS"
    )

print("\nFIRST 10 MAJOR/MINOR ERRORS")
print(
    predicted_normal[
        ["Actual Severity", "Original Description"]
    ].head(10).to_string(index=False)
)

print("\nDiagnostic files saved in:", RESULTS_DIR)
print("No model or existing evaluation report was modified.")