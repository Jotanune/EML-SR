#!/usr/bin/env python3
import os
import sys
import argparse
from datetime import datetime

# Define base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECISIONS_LOG_PATH = os.path.join(BASE_DIR, 'templates', 'DECISIONS_LOG.md')
ROOT_DECISIONS_LOG_PATH = os.path.join(BASE_DIR, 'DECISIONS_LOG.md')

def get_log_path():
    """Return root log if it exists, otherwise template log."""
    if os.path.exists(ROOT_DECISIONS_LOG_PATH):
        return ROOT_DECISIONS_LOG_PATH
    return DECISIONS_LOG_PATH

def log_error(error_desc, hypotheses, actions, status="Pending"):
    log_file = get_log_path()
    if not os.path.exists(log_file):
        print(f"[ERROR] Decisions log file not found at {log_file}", file=sys.stderr)
        return 1

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    error_id = f"ERR-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # Build entry
    entry_lines = [
        f"### [{timestamp}] [Error ID: {error_id}]",
        f"- **Error Description:** {error_desc}",
        f"- **What was Tried / Hypotheses:** {hypotheses}",
        f"- **Action Taken / Resolution:** {actions}",
        f"- **Status:** {status}\n"
    ]
    entry_text = '\n'.join(entry_lines)

    # Read current content
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # Insert after <!-- FORENSICS_START --> marker if present
    marker = "<!-- FORENSICS_START -->"
    if marker in content:
        parts = content.split(marker, 1)
        new_content = parts[0] + marker + "\n" + entry_text + parts[1]
    else:
        # Fallback to appending to the end
        new_content = content + "\n" + entry_text

    # Write back
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(new_content)

    print(f"[OK] Formatted forensics entry appended to {os.path.basename(log_file)}")
    print(f"   Error ID: {error_id} | Status: {status}")
    return 0

def main():
    parser = argparse.ArgumentParser(description="Log debugging efforts and hypotheses to Decisions Log.")
    parser.add_argument('--error', required=True, help="Description of the error that occurred.")
    parser.add_argument('--hypotheses', required=True, help="Hypotheses why this happened and what was tried.")
    parser.add_argument('--actions', required=True, help="Actions taken or proposed to solve it.")
    parser.add_argument('--status', default="Pending", help="Status of resolution (e.g., Pending, Resolved).")

    args = parser.parse_args()
    return log_error(args.error, args.hypotheses, args.actions, args.status)

if __name__ == '__main__':
    sys.exit(main())
