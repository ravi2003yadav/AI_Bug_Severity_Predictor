
import json
import csv
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

JSON_FILE = SAMPLES_DIR / "windows_error_samples.json"
CSV_FILE = PROCESSED_DIR / "windows_test_dataset.csv"


SAMPLE_EVENTS = [
    {
        "event_id": 1000,
        "provider": "Application Error",
        "application": "ExampleApp.exe",
        "faulting_module": "ExampleModule.dll",
        "exception_code": "0xc0000005",
        "category": "application_crash",
        "description": "Example application crashed due to an access violation.",
        "possible_cause": "Invalid memory access in the application.",
        "severity": "major"
    },
    {
        "event_id": 1002,
        "provider": "Application Hang",
        "application": "ExampleEditor.exe",
        "faulting_module": "Unknown",
        "exception_code": "Unknown",
        "category": "application_hang",
        "description": "Example application stopped responding.",
        "possible_cause": "Application thread may be blocked.",
        "severity": "major"
    },
    {
        "event_id": 1022,
        "provider": ".NET Runtime",
        "application": "ExampleDotNetApp.exe",
        "faulting_module": "clr.dll",
        "exception_code": "0x80004005",
        "category": "runtime_error",
        "description": "Example .NET application encountered a runtime error.",
        "possible_cause": "Runtime or application dependency issue.",
        "severity": "moderate"
    },
    {
        "event_id": 7000,
        "provider": "Service Control Manager",
        "application": "ExampleService",
        "faulting_module": "Unknown",
        "exception_code": "Unknown",
        "category": "service_error",
        "description": "Example Windows service failed to start.",
        "possible_cause": "Service configuration or dependency issue.",
        "severity": "moderate"
    },
    {
        "event_id": 41,
        "provider": "Microsoft-Windows-Kernel-Power",
        "application": "Windows",
        "faulting_module": "Unknown",
        "exception_code": "Unknown",
        "category": "unexpected_shutdown",
        "description": "Example system event records an unexpected shutdown.",
        "possible_cause": "Power interruption or unexpected restart.",
        "severity": "high"
    }
]


def create_dataset():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    events = []

    for index in range(30):
        template = SAMPLE_EVENTS[index % len(SAMPLE_EVENTS)]

        event = {
            "sample_id": f"SYN-{index + 1:03d}",
            "source": "synthetic",
            "is_synthetic": True,
            "event_time": datetime.now(timezone.utc).isoformat(),
            **template
        }

        events.append(event)

    # Save JSON samples
    with open(JSON_FILE, "w", encoding="utf-8") as file:
        json.dump(events, file, indent=4, ensure_ascii=False)

    # Save CSV dataset
    with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=events[0].keys()
        )
        writer.writeheader()
        writer.writerows(events)

    print("=" * 55)
    print("WINDOWS SYNTHETIC DATASET CREATED")
    print("=" * 55)

    print("Total samples:", len(events))
    print("JSON file:", JSON_FILE)
    print("CSV file:", CSV_FILE)
    print("Source: Synthetic test data")
    print("Existing SVM model: Not modified")
    print("Existing Bugzilla dataset: Not modified")


if __name__ == "__main__":
    create_dataset()
