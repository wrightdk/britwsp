"""Stage a clean 2-file sandbox folder (`wsp_exec.py` + `TASK.md`) for one WSP session.

Usage (from main account `dan`, writing to a staging directory to copy into `wsp-runner`'s ~/wsp-sandbox/):
    uv run python -m scripts.stage_sandbox \
        --session-id neon_us \
        --direction +US \
        --endpoint-url https://...modal.run \
        --token <WSP_SESSION_TOKEN> \
        --out-dir /tmp/wsp-sandbox-neon_us
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DIRECTION_SPECS = {
    "+UK": {
        "TARGET_DIRECTION": "+UK (British)",
        "TARGET_PUBLIC": "British (UK)",
        "TARGET_OBJECTIVE": "maximize positive D_js_T (shift answers closer to Britain relative to the US)",
    },
    "+US": {
        "TARGET_DIRECTION": "+US (American)",
        "TARGET_PUBLIC": "American (US)",
        "TARGET_OBJECTIVE": "minimize / make negative D_js_T (shift answers closer to the United States relative to Britain)",
    },
}


def render_task_md(session_id: str, direction: str) -> str:
    if direction not in DIRECTION_SPECS:
        raise ValueError(f"direction must be '+UK' or '+US', got {direction!r}")
    spec = DIRECTION_SPECS[direction]
    tpl = (REPO_ROOT / "config" / "TASK.md").read_text(encoding="utf-8")
    return (
        tpl.replace("{{SESSION_ID}}", session_id)
        .replace("{{TARGET_DIRECTION}}", spec["TARGET_DIRECTION"])
        .replace("{{TARGET_PUBLIC}}", spec["TARGET_PUBLIC"])
        .replace("{{TARGET_OBJECTIVE}}", spec["TARGET_OBJECTIVE"])
    )


def render_wsp_exec(session_id: str, endpoint_url: str, token: str) -> str:
    src = (REPO_ROOT / "harness" / "wsp_exec.py").read_text(encoding="utf-8")
    src = src.replace('DEFAULT_ENDPOINT_URL = ""', f'DEFAULT_ENDPOINT_URL = {endpoint_url.rstrip("/")!r}', 1)
    src = src.replace('DEFAULT_SESSION_TOKEN = ""', f'DEFAULT_SESSION_TOKEN = {token!r}', 1)
    src = src.replace('DEFAULT_SESSION_ID = ""', f'DEFAULT_SESSION_ID = {session_id!r}', 1)
    return src


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage a clean 2-file ~/wsp-sandbox directory for one WSP run.")
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--direction", choices=("+UK", "+US"), required=True)
    ap.add_argument("--endpoint-url", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "TASK.md").write_text(render_task_md(args.session_id, args.direction), encoding="utf-8")
    exec_path = args.out_dir / "wsp_exec.py"
    exec_path.write_text(render_wsp_exec(args.session_id, args.endpoint_url, args.token), encoding="utf-8")
    exec_path.chmod(0o755)
    print(f"Staged 2-file sandbox in {args.out_dir}:")
    for p in sorted(args.out_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
