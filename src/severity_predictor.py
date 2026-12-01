
import re
from pathlib import Path

import joblib


# Locate the existing project model files.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "final_svm_model.joblib"

VECTORIZER_PATH = (
    PROJECT_ROOT / "models" / "final_tfidf_vectorizer.joblib"
)


def preprocess_text(text):
    """Apply the same basic text cleaning used by the project."""

    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


def load_artifacts():
    """Load the original trained SVM and TF-IDF objects."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"SVM model not found: {MODEL_PATH}"
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found: {VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


def create_event_description(event):
    """
    Convert a Windows event into a compact text description.

    This is a diagnostic input representation, not a verified
    equivalent of a Bugzilla short description.
    """

    message = event.get("message", "")

    application = re.search(
        r"Faulting application name:\s*([^,\r\n]+)",
        message,
        re.IGNORECASE
    )

    module = re.search(
        r"Faulting module name:\s*([^,\r\n]+)",
        message,
        re.IGNORECASE
    )

    exception = re.search(
        r"Exception code:\s*([^\s\r\n]+)",
        message,
        re.IGNORECASE
    )

    parts = [
        f"Windows event {event.get('event_id', '')}",
        f"provider {event.get('provider', '')}"
    ]

    if application:
        parts.append(f"application {application.group(1)}")

    if module:
        parts.append(f"faulting module {module.group(1)}")

    if exception:
        parts.append(f"exception code {exception.group(1)}")

    # Include the original message to preserve diagnostic context.
    parts.append(message)

    return preprocess_text(" ".join(parts))


def predict_event_severity(event):
    """
    Predict Windows event severity using the existing SVM.

    Note: Predictions on Windows Event Logs are experimental
    because the original model was trained on Bugzilla summaries.
    """

    model, vectorizer = load_artifacts()

    description = create_event_description(event)

    if not description.strip():
        raise ValueError("The Windows event contains no usable text.")

    # Convert the event description into existing TF-IDF features.
    features = vectorizer.transform([description])

    # Check how many vocabulary features matched.
    matched_features = int(features.nnz)

    prediction = str(model.predict(features)[0])

    result = {
        "prediction": prediction,
        "matched_features": matched_features,
        "vocabulary_size": len(
            vectorizer.get_feature_names_out()
        ),
        "input_description": description,
        "domain_warning": (
            "Experimental prediction: the model was trained on "
            "Bugzilla short descriptions, not Windows Event Logs."
        )
    }

    # Obtain a ranking margin when supported by this model.
    if hasattr(model, "decision_function"):

        scores = model.decision_function(features)

        if getattr(scores, "ndim", 0) == 2 and scores.shape[1] > 1:

            ranked = scores[0].argsort()[::-1]

            result["runner_up"] = str(
                model.classes_[ranked[1]]
            )

            result["score_margin"] = float(
                scores[0, ranked[0]] - scores[0, ranked[1]]
            )

    if matched_features == 0:
        result["domain_warning"] += (
            " No input terms matched the model vocabulary, "
            "so this prediction is especially unreliable."
        )

    return result
