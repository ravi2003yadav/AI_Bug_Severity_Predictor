# AI-Based Software Bug Severity Predictor

An academic NLP and machine-learning project that predicts the severity
of software bug reports from their short descriptions. The repository
also contains an **experimental, read-only Windows Event Log diagnostic
assistant** that combines the existing classifier with optional local AI
explanations through Ollama.

## Project overview

The project has two related components:

1.  **Bug severity prediction:** a TF-IDF and class-balanced Linear
    Support Vector Machine (LinearSVC) model classifies short Bugzilla
    descriptions into six severity labels.
2.  **Windows diagnostics (experimental):** a Streamlit page and
    supporting Python modules retrieve Windows Application error events,
    show an experimental SVM classification, and optionally request a
    diagnostic explanation from a locally running Ollama model.

The Windows assistant is an exploratory extension. The classifier was
trained on Bugzilla short descriptions, not Windows Event Logs, so its
Windows-event severity predictions are out-of-domain estimates and must
not be treated as validated Windows fault-severity classifications.

## Objectives

-   Automate an initial severity estimate for software bug descriptions.
-   Apply text preprocessing and TF-IDF feature extraction.
-   Train and evaluate multi-class machine-learning models.
-   Examine class imbalance and compare model configurations.
-   Explain LinearSVC decision-score contributions in the prediction
    interface.
-   Explore read-only Windows Application error monitoring with optional
    local AI assistance.

## Severity categories

The classifier predicts one of the six labels present in the dataset:

  Label      Dataset category description
  ---------- ------------------------------------
  Blocker    Potentially release-blocking issue
  Critical   Highly severe software issue
  Major      Significant functional issue
  Minor      Comparatively less severe issue
  Normal     Report labelled normal
  Trivial    Very low-severity issue

The definitions are descriptive summaries; the model learns from the
dataset's existing labels.

## Dataset

**Dataset:** Bugzilla Eclipse Bug Reports Dataset\
**Source:** [Hugging Face -- Bugzilla Eclipse Bug Reports
Dataset](https://huggingface.co/datasets/AliArshad/Bugzilla_Eclipse_Bug_Reports_Dataset)

The recovered raw CSV contains 88,682 records and these columns:

-   `Project`
-   `Bug ID`
-   `Severity Label`
-   `Resolution Status`
-   `Short Description`

The prediction input is `Short Description`; the target is
`Severity Label`. The processed dataset additionally contains
`cleaned_description`, produced by the project's cleaning pipeline.

The data audit found no duplicate `(Project, Bug ID)` composite keys in
the recovered raw dataset. Identical short descriptions can nevertheless
occur in different reports and can have different labels; these are
conflicting annotations for identical text, not proof that the records
themselves are corrupt.

## Machine-learning workflow

1.  Inspect and audit the raw dataset.
2.  Clean descriptions by lowercasing, trimming, and collapsing repeated
    whitespace.
3.  Create training, validation, and test splits.
4.  Convert text into TF-IDF features.
5.  Train and compare candidate classifiers.
6.  Evaluate class-wise performance and inspect confusion matrices.
7.  Save the selected model and vectorizer.
8.  Load the saved artifacts in the Streamlit application.

### Reference model configuration

The original saved model uses:

-   Algorithm: `LinearSVC`
-   `C`: `0.1`
-   Class weighting: `balanced`
-   Maximum iterations: `5000`
-   TF-IDF maximum features: `5000`
-   N-gram range: `(1, 2)`
-   `min_df`: `2`
-   `max_df`: `0.95`
-   `sublinear_tf`: `True`

The saved artifacts are:

-   `models/final_svm_model.joblib`
-   `models/final_tfidf_vectorizer.joblib`

The exploratory group-aware tuning script selected `C=0.05` on
validation macro F1, but its test macro F1 did not exceed the
group-aware `C=0.1` reference. The original saved model artifacts remain
the reference model; the exploratory tuning script does not overwrite
them.

## Evaluation results

### Original stratified split

The original saved model's held-out test report contains 13,303 records:

  Metric          Result
  ------------- --------
  Accuracy        78.56%
  Macro F1        0.3787
  Weighted F1     0.7813

Class-wise F1:

  Severity       F1
  ---------- ------
  Blocker      0.24
  Critical     0.69
  Major        0.17
  Minor        0.10
  Normal       0.88
  Trivial      0.20

### Group-aware evaluation

A separate exploratory evaluation grouped identical cleaned descriptions
so that the same cleaned description did not appear across training,
validation, and test partitions. It verified zero group overlap between
the three partitions.

  Metric          Group-aware result
  ------------- --------------------
  Accuracy                    79.41%
  Macro F1                    0.3855
  Weighted F1                 0.7876

Class-wise F1:

  Severity       F1
  ---------- ------
  Blocker      0.26
  Critical     0.69
  Major        0.17
  Minor        0.11
  Normal       0.89
  Trivial      0.20

These two evaluations use different test partitions. Their scores should
not be interpreted as evidence that one split strategy improved model
performance.

The dataset is highly imbalanced, with `normal` forming the majority
class. The model performs substantially better on `normal` and
`critical` than on several less frequent classes. Accuracy alone
therefore does not describe performance across all severity categories.

## Streamlit application

The repository contains the original application and an upgraded
application candidate:

-   `app/app.py` --- original Streamlit application.
-   `app/app_upgraded.py` --- earlier upgraded version.
-   `app/app_upgraded_fixed.py` --- updated candidate with the
    confusion-matrix display fix and hidden dataframe index for the
    C-value comparison table.
-   `app/app_backup.py` and `app/app_upgraded_backup.py` --- local
    backups; these are not required to run the application.

The upgraded candidate has been launched and visually checked locally.
To run it:

``` powershell
python -m pip install -r requirements.txt
python -m streamlit run app/app_upgraded_fixed.py --server.port 8503
```

Then open `http://localhost:8503` in a browser.

The interface includes Dashboard, Bug Severity Predictor, Windows
Diagnostics, Model Analytics, and About & Limitations sections. The
prediction interface displays the predicted class and feature
contributions. These contributions explain differences in model decision
scores; they are not probabilities or proof of causation.

## Experimental Windows diagnostic assistant

Supporting modules include:

-   `src/windows_event_analyzer.py` --- reads Windows Application error
    events using PowerShell `Get-WinEvent`.
-   `src/windows_monitor.py` --- polls for newly observed Application
    error events.
-   `src/severity_predictor.py` --- applies the saved text classifier to
    an event-derived description.
-   `src/diagnostic_report.py` --- provides rule-based guidance for
    supported event patterns.
-   `src/local_ai_diagnosis.py` --- optionally requests a diagnostic
    explanation from a local Ollama model.

### Optional local AI setup

The local AI integration was tested with Ollama and `llama3.2:3b`.

1.  Install Ollama for Windows.
2.  Download the model:

``` powershell
ollama pull llama3.2:3b
```

3.  Start Ollama and verify the model is available.
4.  Use the Windows Diagnostics section of the upgraded Streamlit
    application to request an optional local explanation.

The monitor can also be started from the project root:

``` powershell
python -m src.windows_monitor
```

The assistant is designed to read event information and provide
explanations. It does not automatically repair Windows, edit the
registry, or execute suggested fixes. AI-generated causes and
recommendations are hypotheses that require independent verification.

### Windows assistant test status

The event-processing pipeline was exercised with a simulated event, and
the SVM-plus-local-Ollama integration was exercised with event data. A
naturally occurring new Windows error was **not conclusively observed
end-to-end during the live monitoring check**. Do not describe live
detection of a naturally occurring event as fully verified.

## Repository structure

The project includes the following key paths (additional audit and
experiment scripts may also be present):

``` text
AI_Bug_Severity_Predictor/
├── .streamlit/
├── app/
│   ├── app.py
│   ├── app_upgraded.py
│   ├── app_upgraded_fixed.py
│   └── local backup files
├── data/
│   ├── raw/
│   │   └── bugzilla_reports.csv
│   └── processed/
│       ├── cleaned_bug_reports.csv
│       ├── final_train.csv
│       ├── validation.csv
│       └── final_test.csv
├── models/
│   ├── final_svm_model.joblib
│   └── final_tfidf_vectorizer.joblib
├── results/
├── src/
│   ├── severity_predictor.py
│   ├── windows_event_analyzer.py
│   ├── windows_monitor.py
│   ├── diagnostic_report.py
│   └── local_ai_diagnosis.py
├── requirements.txt
└── README.md
```

## Installation and setup

### 1. Clone the repository

``` powershell
git clone https://github.com/ravi2003yadav/AI_Bug_Severity_Predictor.git
cd AI_Bug_Severity_Predictor
```

### 2. Create and activate a virtual environment (recommended)

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

### 4. Run the upgraded application candidate

``` powershell
python -m streamlit run app/app_upgraded_fixed.py --server.port 8503
```

The terminal displays the local application URL.

## Dependencies

The project's pinned requirements are:

``` text
streamlit==1.67.0
scikit-learn==1.9.1
pandas==3.1.1
joblib==1.6.0
```

The serialized model and vectorizer are Python/scikit-learn artifacts.
Use a compatible environment when loading them.

## Limitations

-   The classifier uses short descriptions, not complete bug reports.
-   The severity labels are imbalanced.
-   Performance on `major`, `minor`, `blocker`, and `trivial` is
    limited.
-   LinearSVC decision scores are not calibrated probabilities.
-   Feature contributions describe the model's scoring behavior; they do
    not establish causation.
-   Windows Event Log descriptions are outside the classifier's training
    domain. Their SVM labels are experimental and not validated Windows
    severity assessments.
-   Local AI output may be incorrect or incomplete. Verify suggestions
    before taking action.
-   The Windows assistant is read-only by design and does not
    automatically apply repairs.
-   Live detection of a naturally occurring new Windows event has not
    been conclusively verified end-to-end.

## Future work

-   Improve minority-class performance using additional data and
    carefully designed evaluation.
-   Explore richer bug-report features beyond short descriptions.
-   Evaluate on an independent dataset.
-   Calibrate or otherwise improve interpretation of model scores if
    probability estimates are required.
-   Validate Windows diagnostics on a dedicated, appropriately labelled
    Windows-event dataset.
-   Improve diagnostic grounding and evaluate local AI output against
    verified cases.

## Project information

-   **Project title:** AI-Based Software Bug Severity Predictor
-   **Domain:** Artificial Intelligence and Machine Learning
-   **Primary model:** Balanced Linear Support Vector Machine
-   **Web framework:** Streamlit
-   **Windows assistant:** Experimental, read-only extension
-   **Local AI model tested:** Ollama `llama3.2:3b`

------------------------------------------------------------------------

*Developed as an academic machine-learning project.*
