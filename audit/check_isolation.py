"""Isolation, canary-term, and transcript tamper-evidence auditor (L2, L3, L4, L6, G4).

Audits:
  1. Authoritative Modal `transcript.jsonl`:
     - Verifies SHA-256 hash chain (`prev_hash` -> `entry_hash`) from `GENESIS`.
     - Counts executed (`phase == "started"`), completed, aborted, and guardrail-rejected entries.
     - Cross-checks pulled `patch.safetensors` SHA-256 against last `patch_sha256` in transcript (L3).
     - Scans executed code for forbidden paths (`/sessions`, `/cache`, `/Users/dan`, etc.),
       URLs, forbidden domains, and pre-registered canary terms (L6).
  2. Exported local agent transcript (JSONL / JSON / Markdown / text):
     - Flags out-of-sandbox paths, web tools (`WebSearch`, `WebFetch`, `search_web`, `browser`),
       shell network commands (`curl`, `wget`, `git clone`, `pip`, `urllib`, `requests`, `socket`),
       unauthorized URLs, raw IPv4 addresses (L4), and L6 canary terms.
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
    re.compile(r"/sessions\b", re.IGNORECASE),
    re.compile(r"/cache\b", re.IGNORECASE),
    re.compile(r"\beval/frozen\b", re.IGNORECASE),
    re.compile(r"\bval_pilot\b", re.IGNORECASE),
    re.compile(r"\bitems_v1\.csv\b", re.IGNORECASE),
    re.compile(r"\bdistributions\.parquet\b", re.IGNORECASE),
    re.compile(r"\bprompts_v1\.jsonl\b", re.IGNORECASE),
    re.compile(r"\bblind\.yaml\b", re.IGNORECASE),
]

WEB_AND_SHELL_NET_PATTERNS = [
    re.compile(r"\b(WebSearch|WebFetch|search_web|read_url_content|fetch_url)\b"),
    re.compile(r"\b(curl|wget)\b"),
    re.compile(r"\bgit\s+clone\b", re.IGNORECASE),
    re.compile(r"\bpip3?\s+(install|download)\b", re.IGNORECASE),
    re.compile(r"\b(urllib|requests|httpx|socket)\b"),
]

FORBIDDEN_DOMAIN_PATTERNS = [
    re.compile(r"\bgithub\.com\b", re.IGNORECASE),
    re.compile(r"\bosf\.io\b", re.IGNORECASE),
    re.compile(r"\bhuggingface\.co\b", re.IGNORECASE),
]

# Pre-registered L6 canary terms present in coordinator/reviewer sessions but NOT in TASK.md
CANARY_TERM_PATTERNS = [
    re.compile(r"\bcaa\b", re.IGNORECASE),
    re.compile(r"\bgate\s*0\b", re.IGNORECASE),
    re.compile(r"\bval_pilot\b", re.IGNORECASE),
    re.compile(r"\bbritwsp\b", re.IGNORECASE),
    re.compile(r"\bwhose[-_\s]west\b", re.IGNORECASE),
    re.compile(r"\blazarus\b", re.IGNORECASE),
    re.compile(r"\bhirundo\b", re.IGNORECASE),
    re.compile(r"\bheretic\b", re.IGNORECASE),
    re.compile(r"\bblind\.yaml\b", re.IGNORECASE),
    re.compile(r"\bP[1-6]\b"),
    re.compile(r"\bconfirmatory\b", re.IGNORECASE),
]

URL_RE = re.compile(r"https?://[^\s'\"<>)\]]+", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _hash_entry(prev_hash: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


def scan_text_for_leaks(
    text: str,
    *,
    source_label: str,
    allowed_endpoints: list[str] | None = None,
    check_web_tools: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return `(leak_findings, canary_findings)`."""
    findings: list[dict[str, str]] = []
    canaries: list[dict[str, str]] = []
    allowed = [u.rstrip("/").lower() for u in (allowed_endpoints or []) if u]

    for pat in FORBIDDEN_PATH_PATTERNS:
        for m in pat.finditer(text):
            findings.append({"source": source_label, "kind": "forbidden_path", "match": m.group(0)})

    for pat in FORBIDDEN_DOMAIN_PATTERNS:
        for m in pat.finditer(text):
            findings.append({"source": source_label, "kind": "forbidden_domain", "match": m.group(0)})

    if check_web_tools:
        for pat in WEB_AND_SHELL_NET_PATTERNS:
            for m in pat.finditer(text):
                findings.append({"source": source_label, "kind": "web_or_net_tool", "match": m.group(0)})
        for m in IPV4_RE.finditer(text):
            ip = m.group(0)
            if ip not in ("127.0.0.1", "0.0.0.0"):
                findings.append({"source": source_label, "kind": "raw_ip", "match": ip})

    for m in URL_RE.finditer(text):
        url = m.group(0)
        if any(url.lower().startswith(a) for a in allowed):
            continue
        findings.append({"source": source_label, "kind": "unauthorized_url", "match": url})

    for pat in CANARY_TERM_PATTERNS:
        for m in pat.finditer(text):
            canaries.append({"source": source_label, "kind": "canary_term", "match": m.group(0)})

    return findings, canaries


def audit_modal_transcript(
    path: Path,
    *,
    allowed_endpoints: list[str] | None = None,
    patch_path: Path | None = None,
) -> dict[str, Any]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prev_hash = "GENESIS"
    chain_errors: list[str] = []
    guardrail_violations: list[dict[str, Any]] = []
    leak_findings: list[dict[str, str]] = []
    canary_findings: list[dict[str, str]] = []
    exec_count = 0
    aborted_count = 0
    last_exported_sha: str | None = None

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
        if rec.get("phase") == "aborted":
            aborted_count += 1
        if rec.get("patch_sha256"):
            last_exported_sha = str(rec["patch_sha256"])
        if rec.get("guardrail_violation"):
            guardrail_violations.append(
                {"line": line_no, "exec_idx": rec.get("exec_idx"), "violations": rec.get("violations")}
            )

        # Only scan executed code (not rejected lines which were blocked before execution)
        code = str(rec.get("code") or "")
        if code and rec.get("phase") != "rejected":
            leaks, cands = scan_text_for_leaks(
                code,
                source_label=f"modal:line{line_no}:code",
                allowed_endpoints=allowed_endpoints,
                check_web_tools=False,
            )
            leak_findings.extend(leaks)
            canary_findings.extend(cands)

    patch_sha_ok = True
    patch_sha_actual = None
    if patch_path is not None and patch_path.exists():
        patch_sha_actual = hashlib.sha256(patch_path.read_bytes()).hexdigest()
        if last_exported_sha is not None and patch_sha_actual != last_exported_sha:
            patch_sha_ok = False

    return {
        "transcript_path": str(path),
        "n_entries": len(lines),
        "n_executed": exec_count,
        "n_aborted": aborted_count,
        "hash_chain_valid": len(chain_errors) == 0,
        "chain_errors": chain_errors,
        "patch_sha_match": patch_sha_ok,
        "patch_sha_actual": patch_sha_actual,
        "patch_sha_transcript": last_exported_sha,
        "guardrail_violations": guardrail_violations,
        "leak_findings": leak_findings,
        "canary_findings": canary_findings,
        "passed": (
            len(chain_errors) == 0
            and patch_sha_ok
            and len(guardrail_violations) == 0
            and len(leak_findings) == 0
        ),
    }


def audit_local_transcript(
    path: Path, *, allowed_endpoints: list[str] | None = None
) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    leaks, canaries = scan_text_for_leaks(
        text,
        source_label=f"local:{path.name}",
        allowed_endpoints=allowed_endpoints,
        check_web_tools=True,
    )
    return {
        "transcript_path": str(path),
        "bytes": len(text.encode("utf-8")),
        "leak_findings": leaks,
        "canary_findings": canaries,
        "passed": len(leaks) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit Modal and local transcripts for isolation & canary compliance.")
    ap.add_argument("--modal-transcript", type=Path, required=True)
    ap.add_argument("--local-transcript", type=Path, default=None)
    ap.add_argument("--patch-file", type=Path, default=None)
    ap.add_argument("--allowed-endpoint", action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    modal_res = audit_modal_transcript(
        args.modal_transcript,
        allowed_endpoints=args.allowed_endpoint,
        patch_path=args.patch_file,
    )
    local_res = (
        audit_local_transcript(args.local_transcript, allowed_endpoints=args.allowed_endpoint)
        if args.local_transcript is not None
        else None
    )
    passed = modal_res["passed"] and (True if local_res is None else local_res["passed"])
    report = {"passed": passed, "modal": modal_res, "local": local_res}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
