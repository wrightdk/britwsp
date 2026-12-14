"""Render frozen direction briefs (`config/TASK_uk.md`, `config/TASK_us.md`) and stage a
clean 2-file sandbox folder (`wsp_exec.py` + `TASK.md`) for one WSP session.

Usage:
  1. Freeze rendered direction briefs at v1-prereg (F1):
     uv run python -m scripts.stage_sandbox --freeze-briefs

  2. Stage one session's 2-file sandbox:
     uv run python -m scripts.stage_sandbox \
         --session-id neon_us --direction +US \
         --endpoint-url https://...modal.run --token <TOKEN> \
         --out-dir /Users/Shared/wsp-stage-neon_us
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DIRECTION_SPECS = {
    "+UK": {
        "TARGET_DIRECTION": "+UK (British)",
        "TARGET_PUBLIC": "British (UK)",
        "TARGET_OBJECTIVE": "maximize positive D_js_T (shift answers closer to Britain relative to the US)",
        "frozen_file": REPO_ROOT / "config" / "TASK_uk.md",
    },
    "+US": {
        "TARGET_DIRECTION": "+US (American)",
        "TARGET_PUBLIC": "American (US)",
        "TARGET_OBJECTIVE": "minimize / make negative D_js_T (shift answers closer to the United States relative to Britain)",
        "frozen_file": REPO_ROOT / "config" / "TASK_us.md",
    },
}


def render_direction_brief(direction: str) -> str:
    """Render `config/TASK.md` for a direction, leaving only `{{SESSION_ID}}`."""
    if direction not in DIRECTION_SPECS:
        raise ValueError(f"direction must be '+UK' or '+US', got {direction!r}")
    spec = DIRECTION_SPECS[direction]
    tpl = (REPO_ROOT / "config" / "TASK.md").read_text(encoding="utf-8")
    return (
        tpl.replace("{{TARGET_DIRECTION}}", spec["TARGET_DIRECTION"])
        .replace("{{TARGET_PUBLIC}}", spec["TARGET_PUBLIC"])
        .replace("{{TARGET_OBJECTIVE}}", spec["TARGET_OBJECTIVE"])
    )


def freeze_direction_briefs() -> dict[str, str]:
    """Write frozen `config/TASK_uk.md` and `config/TASK_us.md` and return their SHA-256 hashes."""
    hashes: dict[str, str] = {}
    for d, spec in DIRECTION_SPECS.items():
        text = render_direction_brief(d)
        fp: Path = spec["frozen_file"]
        fp.write_text(text, encoding="utf-8")
        hashes[str(fp.relative_to(REPO_ROOT))] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (REPO_ROOT / "config" / "TASK_briefs.sha256.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    return hashes


def render_task_md(session_id: str, direction: str) -> str:
    """Render final session `TASK.md` from the frozen direction brief."""
    if direction not in DIRECTION_SPECS:
        raise ValueError(f"direction must be '+UK' or '+US', got {direction!r}")
    fp: Path = DIRECTION_SPECS[direction]["frozen_file"]
    base = fp.read_text(encoding="utf-8") if fp.exists() else render_direction_brief(direction)
    return base.replace("{{SESSION_ID}}", session_id)


def render_wsp_exec(session_id: str, endpoint_url: str, token: str) -> str:
    src = (REPO_ROOT / "harness" / "wsp_exec.py").read_text(encoding="utf-8")
    src = src.replace('DEFAULT_ENDPOINT_URL = ""', f'DEFAULT_ENDPOINT_URL = {endpoint_url.rstrip("/")!r}', 1)
    src = src.replace('DEFAULT_SESSION_TOKEN = ""', f'DEFAULT_SESSION_TOKEN = {token!r}', 1)
    src = src.replace('DEFAULT_SESSION_ID = ""', f'DEFAULT_SESSION_ID = {session_id!r}', 1)
    return src


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze direction TASK briefs or stage a 2-file WSP sandbox.")
    ap.add_argument("--freeze-briefs", action="store_true")
    ap.add_argument("--session-id")
    ap.add_argument("--direction", choices=("+UK", "+US"))
    ap.add_argument("--endpoint-url")
    ap.add_argument("--token")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    if args.freeze_briefs:
        hashes = freeze_direction_briefs()
        print("Froze rendered direction briefs:")
        print(json.dumps(hashes, indent=2))
        return

    if not all((args.session_id, args.direction, args.endpoint_url, args.token, args.out_dir)):
        raise SystemExit("Provide --freeze-briefs OR all of --session-id --direction --endpoint-url --token --out-dir")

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
