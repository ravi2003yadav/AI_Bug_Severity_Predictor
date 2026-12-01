
import json
import urllib.request
import urllib.error


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"


def diagnose_event_with_local_ai(event):
    """
    Analyze a Windows event using the locally installed Ollama model.

    This function only generates a diagnostic explanation.
    It does not execute commands or modify Windows.
    """

    if not isinstance(event, dict):
        raise TypeError("event must be a dictionary.")

    event_details = {
        "event_id": event.get("event_id"),
        "provider": event.get("provider"),
        "level": event.get("level"),
        "time": event.get("time"),
        "message": str(event.get("message", ""))[:12000]
    }

    prompt = f"""
You are an expert Windows diagnostic assistant.

Analyze the following Windows event:

{json.dumps(event_details, indent=2, ensure_ascii=False)}


STRICT RULES:

1. Separate confirmed facts, hypotheses and unknown information.
2. Never invent event meanings, error codes or technical evidence.
3. A faulting module does not prove that the module is corrupted.
4. Never claim a root cause without supporting evidence.
5. Never invent diagnostic confidence percentages or labels.
6. Do not recommend registry cleaners, driver updater utilities,
   third-party repair tools or unnecessary system modifications.
7. Do not recommend reinstalling Windows or entering Safe Mode
   as an initial troubleshooting step.
8. Start with simple, reversible, application-specific checks.
9. Recommend SFC, DISM or other system repair tools only when
   evidence indicates a possible Windows component problem.
10. Clearly identify every step that could modify the system.
11. Never execute commands or make system changes.
12. Never treat an experimental SVM prediction as verified severity.
13. Explain in both English and Hindi.

For every recommended action, include:
- Action
- Why it may help
- Risk level
- Whether administrator permission is needed
- Whether explicit user approval is required

Use these sections:
- Event Interpretation
- Confirmed Facts
- Possible Causes
- Troubleshooting Steps
- Future Prevention
- Additional Evidence Needed
- Diagnostic Limitations
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful Windows diagnostic assistant. "
                    "You only analyze and explain. You never perform actions."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        diagnosis = result.get("message", {}).get("content", "")
        if not diagnosis.strip():
            raise RuntimeError("The local AI returned an empty response.")

        return {
            "success": True,
            "model": MODEL_NAME,
            "diagnosis": diagnosis,
            "source": "Local Ollama AI",
            "system_changes_performed": False
        }

    except urllib.error.URLError as error:
        return {
            "success": False,
            "error": (
                "Could not connect to Ollama. "
                "Check whether Ollama is running. "
                f"Details: {error}"
            )
        }

    except Exception as error:
        return {
            "success": False,
            "error": f"Local AI diagnosis failed: {error}"
        }


if __name__ == "__main__":
    sample_event = {
        "event_id": 1000,
        "provider": "Application Error",
        "level": "Error",
        "time": "2026-11-21",
        "message": (
            "Faulting application name: BingWallpaper.exe. "
            "Faulting module name: Microsoft.UI.Xaml.dll. "
            "Exception code: 0xc000027b."
        )
    }

    print("Connecting to local AI...")
    result = diagnose_event_with_local_ai(sample_event)

    if result["success"]:
        print("\nMODEL:", result["model"])
        print("\n" + result["diagnosis"])
        print("\nSystem changes performed:",
              result["system_changes_performed"])
    else:
        print("\nERROR:", result["error"])
