import pandas as pd

df = pd.read_csv(
    "data/raw/bugzilla_reports.csv",
    usecols=["Project", "Bug ID", "Severity Label", "Short Description"]
)

summary = (
    df.groupby("Short Description")
    .agg(
        occurrences=("Bug ID", "size"),
        projects=("Project", "nunique"),
        project_list=("Project", lambda x: ", ".join(sorted(x.unique()))),
        severity_count=("Severity Label", "nunique"),
        labels=("Severity Label", lambda x: ", ".join(sorted(x.dropna().unique())))
    )
)

conflicts = summary[summary["severity_count"] > 1]

print("Conflicting descriptions:", len(conflicts))
print("Conflicts involving multiple projects:",
      (conflicts["projects"] > 1).sum())
print("Conflicts within a single project:",
      (conflicts["projects"] == 1).sum())

print("\nConflict details:")
print(conflicts.to_string())