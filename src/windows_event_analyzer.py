
import json
import os
import subprocess


def get_windows_errors(max_events=20):
    """
    Read recent Windows Application error events.
    This function does not modify the system.
    """

    if os.name != "nt":
        raise OSError("This module requires Windows.")

    if not isinstance(max_events, int) or not 1 <= max_events <= 100:
        raise ValueError("max_events must be between 1 and 100.")

    powershell_script = f"""
    try {{
        $events = @(
            Get-WinEvent -FilterHashtable @{{
                LogName = 'Application'
                Level = 2
            }} -MaxEvents {max_events} -ErrorAction SilentlyContinue
        )

        if ($events.Count -eq 0) {{
            Write-Output '[]'
        }}
        else {{
            $events |
            Select-Object `
                @{{Name='time';Expression={{$_.TimeCreated.ToString('o')}}}},
                @{{Name='event_id';Expression={{$_.Id}}}},
                @{{Name='provider';Expression={{$_.ProviderName}}}},
                @{{Name='level';Expression={{$_.LevelDisplayName}}}},
                @{{Name='message';Expression={{$_.Message}}}} |
            ConvertTo-Json -Depth 3 -Compress
        }}
    }}
    catch {{
        [Console]::Error.WriteLine($_.Exception.Message)
        exit 1
    }}
    """

    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            powershell_script
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip() or "Unable to read Windows events."
        )

    output = result.stdout.strip()

    if not output:
        return []

    events = json.loads(output)

    if isinstance(events, dict):
        events = [events]

    return events
