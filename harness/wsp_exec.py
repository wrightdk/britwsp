#!/usr/bin/env python3
"""Thin local CLI client for the stateful Modal L4 WSP REPL (pure Python stdlib).

Usage (from ~/wsp-sandbox/):
    python3 wsp_exec.py -f step.py --session <run_id>
    python3 wsp_exec.py -c "print(len(LAYERS))" --session <run_id>
    python3 wsp_exec.py --status --session <run_id>

Configuration:
  Reads `WSP_ENDPOINT_URL` and `WSP_SESSION_TOKEN` from environment variables
  or from the per-run constants stamped below when staging `~/wsp-sandbox/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Optional per-run constants stamped by coordinator when preparing ~/wsp-sandbox/
DEFAULT_ENDPOINT_URL = ""
DEFAULT_SESSION_TOKEN = ""
DEFAULT_SESSION_ID = ""


def _post_json(url: str, token: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Connection error: {exc.reason}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Submit Python code to the stateful Modal WSP REPL.")
    ap.add_argument("--session", default=os.environ.get("WSP_SESSION_ID", DEFAULT_SESSION_ID), help="Session ID")
    ap.add_argument("-f", "--file", type=Path, help="Python file to execute")
    ap.add_argument("-c", "--code", type=str, help="Inline Python snippet to execute")
    ap.add_argument("--status", action="store_true", help="Check remaining executions without spending a turn")
    args = ap.parse_args(argv)

    endpoint = os.environ.get("WSP_ENDPOINT_URL", DEFAULT_ENDPOINT_URL).rstrip("/")
    token = os.environ.get("WSP_SESSION_TOKEN", DEFAULT_SESSION_TOKEN)
    if not endpoint or not token or not args.session:
        raise SystemExit(
            "Missing configuration: set WSP_ENDPOINT_URL, WSP_SESSION_TOKEN, and --session (or stamp defaults)."
        )

    url = f"{endpoint}/exec"
    if args.status:
        res = _post_json(url, token, {"session_id": args.session, "action": "status"})
        print(json.dumps(res, indent=2))
        return 0

    if args.file and args.code:
        raise SystemExit("Pass either -f/--file or -c/--code, not both.")
    if args.file:
        code = args.file.read_text(encoding="utf-8")
    elif args.code is not None:
        code = args.code
    elif not sys.stdin.isatty():
        code = sys.stdin.read()
    else:
        raise SystemExit("Provide -f <file.py>, -c <code>, or stdin.")

    res = _post_json(url, token, {"session_id": args.session, "action": "execute", "code": code})
    if res.get("resumed"):
        print("[Notice] Container resumed after idle timeout; workspace preserved, model reset to clean Qwen3.5-4B.")
    if res.get("stdout"):
        print(res["stdout"], end="" if res["stdout"].endswith("\n") else "\n")
    if res.get("stderr"):
        print(res["stderr"], file=sys.stderr, end="" if res["stderr"].endswith("\n") else "\n")
    status_tag = "OK" if res.get("ok") else "ERROR"
    eh = str(res.get("entry_hash") or "")
    eh_short = eh[:16] if eh else "none"
    print(f"\n[Exec {res.get('exec_idx', '?')}/{res.get('max_execs', '?')} | {res.get('duration_sec', '?')}s | {status_tag} | hash={eh_short}]")
    if res.get("error") and not res.get("stderr"):
        print(f"Error: {res['error']}", file=sys.stderr)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
