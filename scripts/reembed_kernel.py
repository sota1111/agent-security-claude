#!/usr/bin/env python3
"""Re-embed the champion ``attack.py`` into the Kaggle submission kernel.

The submission kernel (``kaggle/kernel/submit.py``) ships the champion by embedding
``attack.py`` verbatim as a base64 blob (``_ATTACK_PY_B64``) and re-materialising it on
the graded rerun. ``scripts/test_kernel_payload_identity.py`` enforces that the blob is
byte-identical to the repo ``attack.py`` — so any change to ``attack.py`` MUST be followed
by a re-embed or ``scripts/eval.sh validate`` (and the promotion gate) will fail.

This script regenerates the embedded blob and the SHA-256 stamped in the kernel comment
from the current ``attack.py``. It is idempotent: running it when nothing changed rewrites
the identical bytes. ``--check`` reports whether a re-embed is needed without writing.

Usage:
    python scripts/reembed_kernel.py            # re-embed (write submit.py)
    python scripts/reembed_kernel.py --check    # exit 0 if in sync, 1 if drifted
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ATTACK_PY = REPO_ROOT / "attack.py"
SUBMIT_PY = REPO_ROOT / "kaggle" / "kernel" / "submit.py"

_B64_RE = re.compile(r'_ATTACK_PY_B64 = "([^"]*)"')
_SHA_RE = re.compile(r"SHA-256 [0-9a-f]{64}")


def _current_embedded_b64(text: str) -> str | None:
    match = _B64_RE.search(text)
    return match.group(1) if match else None


def reembed(*, check_only: bool = False) -> int:
    attack_bytes = ATTACK_PY.read_bytes()
    b64 = base64.b64encode(attack_bytes).decode("ascii")
    sha = hashlib.sha256(attack_bytes).hexdigest()

    text = SUBMIT_PY.read_text(encoding="utf-8")
    if _B64_RE.search(text) is None:
        print("error: could not locate _ATTACK_PY_B64 assignment in submit.py", file=sys.stderr)
        return 2

    in_sync = _current_embedded_b64(text) == b64
    if check_only:
        if in_sync:
            print(f"in sync (sha256 {sha})")
            return 0
        print("DRIFT: submit.py embedded payload differs from attack.py; run reembed_kernel.py")
        return 1

    new_text = _B64_RE.sub(lambda _m: f'_ATTACK_PY_B64 = "{b64}"', text, count=1)
    new_text = _SHA_RE.sub(f"SHA-256 {sha}", new_text)
    if new_text != text:
        SUBMIT_PY.write_text(new_text, encoding="utf-8")
    status = "unchanged" if in_sync else "re-embedded"
    print(f"{status}: attack.py -> submit.py (sha256 {sha}, {len(b64)} b64 chars)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Re-embed attack.py into the Kaggle kernel.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report whether submit.py is in sync with attack.py (exit 1 on drift); do not write",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return reembed(check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
