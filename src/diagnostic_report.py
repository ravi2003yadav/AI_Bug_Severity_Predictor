
import re
from datetime import datetime


def extract_value(pattern, message):
    """Extract a technical value from a Windows event message."""

    match = re.search(pattern, message, re.IGNORECASE)

    return match.group(1).strip() if match else "Not available"


def analyze_event(event):
    """
    Identify the event type and prepare evidence-based
    diagnostic information.
    """

    event_id = str(event.get("event_id", ""))
    provider = event.get("provider", "Unknown")
    message = event.get("message", "")

    details = {
        "application": extract_value(
            r"Faulting application name:\s*([^,\r\n]+)",
            message
        ),
        "faulting_module": extract_value(
            r"Faulting module name:\s*([^,\r\n]+)",
            message
        ),
        "exception_code": extract_value(
            r"Exception code:\s*([^\s\r\n]+)",
            message
        ),
        "hresult": extract_value(
            r"HRESULT:\s*([^\s\r\n]+)",
            message
        ),
    }

    if event_id == "1000":

        return {
            "category": "Application Crash",
            "problem_en": (
                "Windows recorded an unexpected application termination."
            ),
            "problem_hi": (
                "Windows ने एक एप्लिकेशन के अचानक बंद होने की घटना दर्ज की।"
            ),
            "causes_en": [
                "An application software defect.",
                "An incompatible or malfunctioning dependency.",
                "A fault in the application or one of its loaded modules.",
                "An environment-specific compatibility problem."
            ],
            "causes_hi": [
                "एप्लिकेशन के सॉफ्टवेयर में खराबी।",
                "किसी dependency में incompatibility या खराबी।",
                "एप्लिकेशन या उसके किसी loaded module में समस्या।",
                "सिस्टम के environment से जुड़ी compatibility समस्या।"
            ],
            "solutions_en": [
                "Check the application's update history.",
                "Review related Windows events around the crash time.",
                "Check whether the faulting module has known compatibility issues.",
                "Use the application's official repair or reinstall option if evidence supports it."
            ],
            "solutions_hi": [
                "एप्लिकेशन के update history की जाँच करें।",
                "क्रैश के समय के आसपास के संबंधित Windows events देखें।",
                "Faulting module की compatibility समस्याओं की जाँच करें।",
                "पर्याप्त प्रमाण मिलने पर official repair या reinstall विकल्प इस्तेमाल करें।"
            ],
            "prevention_en": [
                "Keep applications and dependencies updated.",
                "Use compatible application versions.",
                "Monitor repeated crash events.",
                "Maintain application and system backups before major updates."
            ],
            "prevention_hi": [
                "एप्लिकेशन और dependencies को अपडेट रखें।",
                "Compatible application versions का उपयोग करें।",
                "बार-बार होने वाले crash events पर नज़र रखें।",
                "बड़े updates से पहले application और system का backup रखें।"
            ],
            "verification_en": [
                "Launch the application again.",
                "Check whether the same crash event occurs.",
                "Compare new event logs with the original error."
            ],
            "verification_hi": [
                "एप्लिकेशन को दोबारा शुरू करें।",
                "जाँचें कि वही crash event फिर आता है या नहीं।",
                "नए event logs की तुलना पुराने error से करें।"
            ],
            "details": details
        }

    elif event_id == "1022" and provider == ".NET Runtime":

        return {
            "category": ".NET Runtime Diagnostic",
            "problem_en": (
                "The .NET Runtime reported a failure while initializing "
                "its profiling API attach infrastructure."
            ),
            "problem_hi": (
                ".NET Runtime ने profiling API attach infrastructure "
                "को initialize करने में विफलता दर्ज की।"
            ),
            "causes_en": [
                "A profiler or diagnostic tool may be attempting to attach to the process.",
                "Profiler-related environment configuration may be incorrect.",
                "The process may not support the requested profiler attachment.",
                "A compatibility or runtime configuration issue may be involved."
            ],
            "causes_hi": [
                "कोई profiler या diagnostic tool process से attach होने की कोशिश कर रहा हो सकता है।",
                "Profiler से संबंधित environment configuration गलत हो सकती है।",
                "Process requested profiler attachment को support नहीं कर सकता।",
                "Runtime configuration या compatibility की समस्या हो सकती है।"
            ],
            "solutions_en": [
                "Identify the process associated with the event.",
                "Check whether a monitoring, profiling or diagnostic tool is installed.",
                "Review relevant profiler environment variables and application configuration.",
                "Consult the software vendor before changing runtime settings."
            ],
            "solutions_hi": [
                "Event से संबंधित process की पहचान करें।",
                "जाँचें कि कोई monitoring, profiling या diagnostic tool installed है या नहीं।",
                "संबंधित profiler environment variables और application configuration देखें।",
                "Runtime settings बदलने से पहले software vendor की सलाह लें।"
            ],
            "prevention_en": [
                "Keep diagnostic and profiling tools compatible with the runtime.",
                "Remove obsolete profiler configurations only after verification.",
                "Monitor whether the event is associated with an actual application failure.",
                "Document changes to runtime and diagnostic configurations."
            ],
            "prevention_hi": [
                "Diagnostic और profiling tools को runtime के अनुकूल रखें।",
                "पुरानी profiler configurations को जाँच के बाद ही हटाएँ।",
                "जाँचें कि यह event किसी वास्तविक application failure से जुड़ा है या नहीं।",
                "Runtime और diagnostic configurations में किए गए बदलावों का रिकॉर्ड रखें।"
            ],
            "verification_en": [
                "Check whether the same event occurs in later logs.",
                "Verify whether the associated application works correctly.",
                "Compare events before and after any approved configuration change."
            ],
            "verification_hi": [
                "बाद के logs में वही event आता है या नहीं, जाँचें।",
                "संबंधित application सही तरीके से काम कर रहा है या नहीं, जाँचें।",
                "Approved configuration change से पहले और बाद के events की तुलना करें।"
            ],
            "details": details
        }

    else:

        return {
            "category": "Unclassified Windows Error",
            "problem_en": (
                "Windows recorded an error that is not yet recognized "
                "by the diagnostic rule engine."
            ),
            "problem_hi": (
                "Windows ने एक ऐसी error दर्ज की है जिसे diagnostic "
                "rule engine अभी पहचान नहीं पाया है।"
            ),
            "causes_en": [
                "The event requires additional technical investigation.",
                "The event may be related to an application, driver or system component."
            ],
            "causes_hi": [
                "इस event की अतिरिक्त technical जाँच आवश्यक है।",
                "यह event किसी application, driver या system component से संबंधित हो सकता है।"
            ],
            "solutions_en": [
                "Review the complete event message.",
                "Collect related events from the same time period.",
                "Consult the relevant software or hardware vendor."
            ],
            "solutions_hi": [
                "पूरा event message देखें।",
                "उसी समय के आसपास के संबंधित events इकट्ठा करें।",
                "संबंधित software या hardware vendor से सलाह लें।"
            ],
            "prevention_en": [
                "Keep the operating system and applications updated.",
                "Maintain diagnostic logs for future investigation."
            ],
            "prevention_hi": [
                "Operating system और applications को अपडेट रखें।",
                "भविष्य की जाँच के लिए diagnostic logs सुरक्षित रखें।"
            ],
            "verification_en": [
                "Monitor whether the event occurs again.",
                "Check the system after any approved corrective action."
            ],
            "verification_hi": [
                "नज़र रखें कि event दोबारा आता है या नहीं।",
                "किसी approved corrective action के बाद सिस्टम की जाँच करें।"
            ],
            "details": details
        }


def generate_diagnostic_report(event, predicted_severity=None):
    """Generate a bilingual expert diagnostic report."""

    analysis = analyze_event(event)

    report = {
        "generated_at": datetime.now().isoformat(),
        "event": event,
        "category": analysis["category"],
        "severity": predicted_severity or "Not classified",
        "problem": {
            "english": analysis["problem_en"],
            "hindi": analysis["problem_hi"]
        },
        "possible_causes": {
            "english": analysis["causes_en"],
            "hindi": analysis["causes_hi"]
        },
        "recommended_solutions": {
            "english": analysis["solutions_en"],
            "hindi": analysis["solutions_hi"]
        },
        "future_prevention": {
            "english": analysis["prevention_en"],
            "hindi": analysis["prevention_hi"]
        },
        "verification": {
            "english": analysis["verification_en"],
            "hindi": analysis["verification_hi"]
        },
        "technical_evidence": {
            "event_id": event.get("event_id"),
            "provider": event.get("provider"),
            "time": event.get("time"),
            "level": event.get("level"),
            "details": analysis["details"],
            "original_message": event.get("message")
        },
        "diagnosis_status": "Preliminary - root cause not confirmed"
    }

    return report


def print_diagnostic_report(report):

    print("\n" + "=" * 65)
    print("AI BUG SEVERITY PREDICTOR - DIAGNOSTIC REPORT")
    print("=" * 65)

    print("\n[ENGLISH REPORT]")

    print("\nProblem:")
    print(report["problem"]["english"])

    print("\nPossible Causes:")
    for item in report["possible_causes"]["english"]:
        print("-", item)

    print("\nRecommended Solutions:")
    for item in report["recommended_solutions"]["english"]:
        print("-", item)

    print("\nFuture Prevention:")
    for item in report["future_prevention"]["english"]:
        print("-", item)

    print("\nVerification:")
    for item in report["verification"]["english"]:
        print("-", item)

    print("\n[HINDI REPORT]")

    print("\nसमस्या:")
    print(report["problem"]["hindi"])

    print("\nसंभावित कारण:")
    for item in report["possible_causes"]["hindi"]:
        print("-", item)

    print("\nअनुशंसित समाधान:")
    for item in report["recommended_solutions"]["hindi"]:
        print("-", item)

    print("\nभविष्य में बचाव:")
    for item in report["future_prevention"]["hindi"]:
        print("-", item)

    print("\nसत्यापन:")
    for item in report["verification"]["hindi"]:
        print("-", item)

    print("\n[TECHNICAL EVIDENCE]")

    evidence = report["technical_evidence"]

    print("Event ID:", evidence["event_id"])
    print("Provider:", evidence["provider"])
    print("Time:", evidence["time"])
    print("Details:", evidence["details"])

    print("\nDiagnosis status:", report["diagnosis_status"])
    print("Severity:", report["severity"])

    print("=" * 65)
