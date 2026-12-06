import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

correct_path = RESULTS_DIR / "grouped_major_minor_correct.csv"
incorrect_path = RESULTS_DIR / "grouped_major_minor_predicted_normal.csv"

correct = pd.read_csv(correct_path)
incorrect = pd.read_csv(incorrect_path)

def calculate_statistics(df):
    descriptions = df["Original Description"].fillna("").astype(str)

    return pd.DataFrame({
        "Word Count": descriptions.apply(lambda x: len(x.split())),
        "Character Count": descriptions.apply(len)
    })

groups = {
    "Major - Correct": correct[correct["Actual Severity"] == "major"],
    "Major - Predicted Normal": incorrect[incorrect["Actual Severity"] == "major"],
    "Minor - Correct": correct[correct["Actual Severity"] == "minor"],
    "Minor - Predicted Normal": incorrect[incorrect["Actual Severity"] == "minor"]
}

results = []

for group_name, group_data in groups.items():

    stats = calculate_statistics(group_data)

    results.append({
        "Group": group_name,
        "Reports": len(group_data),
        "Average Words": round(stats["Word Count"].mean(), 2),
        "Median Words": round(stats["Word Count"].median(), 2),
        "Average Characters": round(stats["Character Count"].mean(), 2),
        "Median Characters": round(stats["Character Count"].median(), 2)
    })

comparison = pd.DataFrame(results)

print("\nDESCRIPTION LENGTH COMPARISON")
print(comparison.to_string(index=False))

output_path = RESULTS_DIR / "description_length_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
print("No model or existing reports were modified.")