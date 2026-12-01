


import time
from datetime import datetime

from src.windows_event_analyzer import get_windows_errors
from src.severity_predictor import predict_event_severity
from src.local_ai_diagnosis import diagnose_event_with_local_ai


def event_fingerprint(event):
    """Identify previously detected Windows events."""
    return (
        event.get("time"),
        event.get("event_id"),
        event.get("provider"),
        event.get("message")
    )


def monitor_windows(interval_seconds=10, max_events=100):
    """Monitor Windows errors and analyze them using SVM and local AI."""

    if interval_seconds < 5:
        raise ValueError("Monitoring interval must be at least 5 seconds.")

    print("=" * 60)
    print("       AI BUG SEVERITY PREDICTOR")
    print("       WINDOWS AI DIAGNOSTIC ASSISTANT")
    print("=" * 60)

    print("\nReading existing Windows events...")

    try:
        initial_events = get_windows_errors(max_events)
        known_events = {
            event_fingerprint(event) for event in initial_events
        }
    except Exception as error:
        print("Unable to read Windows events:", error)
        return

    print(f"Existing events registered: {len(known_events)}")
    print("\nMonitoring started successfully.")
    print("Waiting for new application errors...")
    print("SVM predictor: Enabled")
    print("Local AI: llama3.2:3b")
    print("Monitoring mode: READ ONLY")
    print("\nPress CTRL+C to stop monitoring.\n")

    try:
        while True:
            time.sleep(interval_seconds)

            try:
                current_events = get_windows_errors(max_events)

                for event in reversed(current_events):
                    fingerprint = event_fingerprint(event)

                    if fingerprint in known_events:
                        continue

                    known_events.add(fingerprint)

                    print("\n" + "=" * 60)
                    print("          NEW WINDOWS ERROR DETECTED")
                    print("=" * 60)

                    print(
                        "Detected at:",
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    )

                    print("\nEvent Information")
                    print("-" * 40)
                    print("Event time:", event.get("time"))
                    print("Event ID:", event.get("event_id"))
                    print("Provider:", event.get("provider"))
                    print("Level:", event.get("level"))

                    print("\nError Description")
                    print("-" * 40)
                    print(event.get("message"))

                    # SVM severity prediction
                    print("\nRunning SVM severity prediction...")

                    try:
                        svm_result = predict_event_severity(event)

                        print("\n" + "=" * 60)
                        print("          SVM SEVERITY PREDICTION")
                        print("=" * 60)

                        print(
                            "Predicted severity:",
                            svm_result.get("prediction", "Unavailable")
                        )

                        print(
                            "Matched vocabulary features:",
                            svm_result.get("matched_features", "Unknown")
                        )

                        print(
                            "Warning:",
                            svm_result.get(
                                "domain_warning",
                                "Experimental prediction only."
                            )
                        )

                    except Exception as svm_error:
                        print("\nSVM prediction failed:", svm_error)

                    # Local AI diagnosis
                    print("\nConnecting to Local AI...")
                    print("Generating diagnostic report...")

                    try:
                        ai_result = diagnose_event_with_local_ai(event)

                        if ai_result.get("success"):
                            print("\n" + "=" * 60)
                            print("          LOCAL AI DIAGNOSTIC REPORT")
                            print("=" * 60)

                            print(ai_result.get("diagnosis", ""))

                            print("\nAI Model:", ai_result.get("model"))
                            print("Source:", ai_result.get("source"))

                        else:
                            print("\nAI diagnosis failed:")
                            print(ai_result.get("error"))

                    except Exception as ai_error:
                        print("\nLocal AI error:", ai_error)

                    print("\nSystem changes performed: False")
                    print("Monitoring mode: READ ONLY")
                    print("=" * 60)

            except Exception as monitoring_error:
                print("\nMonitoring error:", monitoring_error)

    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
        print("No automatic system modifications were performed.")


if __name__ == "__main__":
    monitor_windows()
