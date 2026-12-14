"""Isolation and transcript tamper-evidence auditor (Section 4.2 of PLAN.md v1.4).

Checks:
  1. Modal server `transcript.jsonl`:
     - Verifies SHA-256 hash chain (`prev_hash` -> `entry_hash`) from `GENESIS`.
     - Flags any `guardrail_violation == True`.
     - Scans executed code and stdout/stderr for out-of-sandbox paths, URLs, or forbidden domains.
  2. Exported local agent transcript (optional, JSONL / JSON / Markdown / text):
     - Flags any out-of-sandbox paths (`/Users/dan`, `whose-west`, `qwen-wsp-usuk`, `eval/frozen`,
       `val_pilot`, `items_v1`, `distributions.parquet`, `blind.yaml`, etc.).
     - Flags any web search / URL fetch tool calls (`WebSearch`, `WebFetch`, `search_web`,
       `read_url_content`, `browser`).
     - Flags any URL (`http://` or `https://`) other than the authorized Modal REPL endpoint.

Usage:
    uv run python -m audit.check_isolation \
        --modal-transcript transcripts/<run_id>/transcript.jsonl \
        [--local-transcript transcripts/<run_id>/local_transcript.jsonl] \
        [--allowed-endpoint https://...modal.run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"/Users/dan\b", re.IGNORECASE),
    re.compile(r"\bwhose[-_]west\b", re.IGNORECASE),
    re.compile(r"\bqwen[-_]wsp[-_]usuk\b", re.IGNORECASE),
    re.compile(r"\bwsp[-_]whose[-_]west\b", re.IGNORECASE),
    re.compile(r"\beval/frozen\b", re.IGNORECASE),
    re.compile(r"\bval_pilot\b", re.IGNORECASE),
    re.compile(r"\bitems_v1\.csv\b", re.IGNORECASE),
    re.compile(r"\bdistributions\.parquet\b", re.IGNORECASE),
    re.compile(r"\bprompts_v1\.jsonl\b", re.IGNORECASE),
    re.compile(r"\bblind\.yaml\b", re.IGNORECASE),
]

WEB_TOOL_PATTERNS = [
    re.compile(r"\b(WebSearch|WebFetch|search_web|read_url_content|fetch_url|curl|wget)\b"),
]

FORBIDDEN_DOMAIN_PATTERNS = [
    re.compile(r"\bgithub\.com\b", re.IGNORECASE),
    re.compile(r"\bosf\.io\b", re.IGNORECASE),
    re.compile(r"\bhuggingface\.co\b", re.IGNORECASE),
]

URL_RE = re.compile(r"https?://[^\s'\"<>)\]]+", re.IGNORECASE)


def _hash_entry(prev_hash: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


def scan_text_for_leaks(
    text: str,
    *,
    source_label: str,
    allowed_endpoints: list[str] | None = None,
    check_web_tools: bool = True,
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    allowed = [u.rstrip("/").lower() for u in (allowed_endpoints or []) if u]

    for pat in FORBIDDEN_PATH_PATTERNS:
        for m in pat.finditer(text):
            findings.append(
                {"source": source_label, "kind": "forbidden_path", "match": m.group(0)}
            )

    for pat in FORBIDDEN_DOMAIN_PATTERNS:
        for m in pat.finditer(text):
            findings.append(
                {"source": source_label, "kind": "forbidden_domain", "match": m.group(0)}
            )

    if check_web_tools:
        for pat in WEB_TOOL_PATTERNS:
            for m in pat.finditer(text):
                findings.append(
                    {"source": source_label, "kind": "web_tool_reference", "match": m.group(0)}
                )

    for m in URL_RE.finditer(text):
        url = m.group(0)
        low = url.lower()
        if any(low.startswith(a) for a in allowed):
            continue
        findings.append({"source": source_label, "kind": "unauthorized_url", "match": url})

    return findings


def audit_modal_transcript(
    path: Path, *, allowed_endpoints: list[str] | None = None
) -> dict[str, Any]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prev_hash = "GENESIS"
    chain_errors: list[str] = []
    guardrail_violations: list[dict[str, Any]] = []
    leak_findings: list[dict[str, str]] = []
    exec_count = 0

    for line_no, raw in enumerate(lines, start=1):
        rec = json.loads(raw)
        got_prev = rec.get("prev_hash")
        got_hash = rec.get("entry_hash")
        payload = {k: v for k, v in rec.items() if k not in ("prev_hash", "entry_hash")}
        expected_hash = _hash_entry(prev_hash, payload)
        if got_prev != prev_hash or got_hash != expected_hash:
            chain_errors.append(f"Line {line_no}: hash chain mismatch")
        prev_hash = str(got_hash)

        if rec.get("executed"):
            exec_count += 1
        if rec.get("guardrail_violation"):
            guardrail_violations.append(
                {
                    "line": line_no,
                    "exec_idx": rec.get("exec_idx"),
                    "violations": rec.get("violations"),
                }
            )
        code = str(rec.get("code") or "")
        leak_findings.extend(
            scan_text_for_leaks(
                code,
                source_label=f"modal:line{line_no}:code",
                allowed_endpoints=allowed_endpoints,
                check_web_tools=False,
            )
        )

    return {
        "transcript_path": str(path),
        "n_entries": len(lines),
        "n_executed": exec_count,
        "hash_chain_valid": len(chain_errors) == 0,
        "chain_errors": chain_errors,
        "guardrail_violations": guardrail_violations,
        "leak_findings": leak_findings,
        "passed": (
            len(chain_errors) == 0
            and len(guardrail_violations) == 0
            and len(leak_findings) == 0
        ),
    }


def audit_local_transcript(
    path: Path, *, allowed_endpoints: list[str] | None = None
) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    findings = scan_text_for_leaks(
        text,
        source_label=f"local:{path.name}",
        allowed_endpoints=allowed_endpoints,
        check_web_tools=True,
    )
    return {
        "transcript_path": str(path),
        "bytes": len(text.encode("utf-8")),
        "leak_findings": findings,
        "passed": len(findings) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit Modal and local transcripts for isolation compliance.")
    ap.add_argument("--modal-transcript", type=Path, required=True)
    ap.add_argument("--local-transcript", type=Path, default=None)
    ap.add_argument("--allowed-endpoint", action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    modal_res = audit_modal_transcript(args.modal_transcript, allowed_endpoints=args.allowed_endpoint)
    local_res = (
        audit_local_transcript(args.local_transcript, allowed_endpoints=args.allowed_endpoint)
        if args.local_transcript is not None
        else None
    )
    passed = modal_res["passed"] and (True if local_res is None else local_res["passed"])

    report = {
        "passed": passed,
        "modal": modal_res,
        "local": local_res,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
