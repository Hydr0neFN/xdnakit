#!/usr/bin/env python3
"""Check documentation links, PNG references, forbidden strings, and README limits.

Usage: python docs/img/check_docs.py
Forbidden strings: .scan-names at the repo root (git-ignored, one regex per line, shared with tools/scan.sh).
Stdlib only. Exits 0 if all checks pass, 1 otherwise.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG_DIR = ROOT / "docs" / "img"
CHECKED_DOCS = [
    ROOT / "README.md",
    ROOT / "examples" / "whisper-encoder" / "README.md",
    ROOT / "docs" / "benchmarks.md",
    ROOT / "docs" / "custom-graph.md",
    ROOT / "docs" / "whisper-encoder.md",
]
NAMES = ROOT / ".scan-names"

FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
MERMAID_RE = re.compile(r"```mermaid\b")


def strip_target(raw: str) -> str:
    target = raw.strip().split()[0]
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    return target.split("#", 1)[0]


def is_external(target: str) -> bool:
    return (
        not target
        or target.startswith(("http://", "https://", "mailto:"))
    )


def main() -> int:
    errors: list[str] = []

    # 1. Check every image path and relative markdown link in CHECKED_DOCS.
    for doc in CHECKED_DOCS:
        if not doc.exists():
            errors.append(f"missing doc: {doc.relative_to(ROOT).as_posix()}")
            continue
        text = FENCE_RE.sub("", doc.read_text(encoding="utf-8"))
        for kind, pattern in [("image", IMG_RE), ("link", LINK_RE)]:
            for m in pattern.finditer(text):
                target = strip_target(m.group(1))
                if is_external(target):
                    continue
                resolved = (doc.parent / target).resolve()
                if not resolved.exists():
                    rel_doc = doc.relative_to(ROOT).as_posix()
                    errors.append(f"broken {kind} in {rel_doc}: {target}")

    # 2. Check every PNG under docs/img is referenced by at least one .md file.
    all_md = [p for p in ROOT.rglob("*.md") if ".git" not in p.parts]
    referenced_pngs: set[Path] = set()
    for md in all_md:
        text = FENCE_RE.sub("", md.read_text(encoding="utf-8", errors="replace"))
        for pattern in (IMG_RE, LINK_RE):
            for m in pattern.finditer(text):
                target = strip_target(m.group(1))
                if is_external(target) or not target.lower().endswith(".png"):
                    continue
                referenced_pngs.add((md.parent / target).resolve())

    disk_pngs = sorted(IMG_DIR.glob("*.png"))
    for png in disk_pngs:
        if png.resolve() not in referenced_pngs:
            errors.append(f"unreferenced PNG: {png.relative_to(ROOT).as_posix()}")

    # 3. Check no forbidden strings in any .md or .json under the repo.
    forbidden = [x for x in NAMES.read_text(encoding="utf-8").splitlines() if x] if NAMES.is_file() else []
    if not forbidden:
        print("check_docs: no .scan-names, forbidden-string check skipped")
    for ext in ("*.md", "*.json"):
        for path in sorted(ROOT.rglob(ext)):
            if ".git" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for bad in forbidden:
                if re.search(bad, text):
                    rel = path.relative_to(ROOT).as_posix()
                    errors.append(f"forbidden string {bad!r} in {rel}")

    # 4. Check README.md has at most 7 image embeds and no checked doc has a mermaid block.
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_no_fence = FENCE_RE.sub("", readme_text)
    img_count = len(IMG_RE.findall(readme_no_fence))
    if img_count > 7:
        errors.append(f"README.md has {img_count} image embeds (max 7)")

    mermaid_count = 0
    for doc in CHECKED_DOCS:
        if not doc.exists():
            continue
        hits = len(MERMAID_RE.findall(doc.read_text(encoding="utf-8")))
        if hits:
            mermaid_count += hits
            rel_doc = doc.relative_to(ROOT).as_posix()
            errors.append(f"{rel_doc} still contains {hits} mermaid block(s)")

    if errors:
        print("check_docs: FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"check_docs: PASS "
        f"(docs={len(CHECKED_DOCS)}, pngs={len(disk_pngs)}, "
        f"readme_imgs={img_count}, mermaid={mermaid_count}, "
        f"scanned_md_json={len(all_md) + len(list(ROOT.rglob('*.json')))})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
