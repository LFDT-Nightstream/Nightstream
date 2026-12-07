#!/usr/bin/env python3
"""Write or check the module index in README.md: every Lean module, grouped by folder, with the
title of its module docstring. A module without a `# Title` docstring is an error.

Usage:  python3 scripts/module_index.py            rewrite the index in README.md
        python3 scripts/module_index.py --check    fail if the index is stale
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
BEGIN, END = "<!-- module-index -->", "<!-- /module-index -->"
DOC = re.compile(r"/-!\s*#\s+(.+?)(?:\s*-/)?\s*$", re.M)


def title(path):
    match = DOC.search(path.read_text(encoding="utf-8"))
    if not match:
        sys.exit(f"module_index: {path.relative_to(ROOT)} has no module docstring starting with `# Title`")
    return match.group(1)


def index():
    groups = {}
    for path in (sorted(ROOT.glob("PGLToMathlib/**/*.lean")) + sorted(ROOT.glob("ProtogaLattice/**/*.lean"))
                 + sorted(ROOT.glob("tests/**/*.lean"))):
        rel = path.relative_to(ROOT)
        groups.setdefault(rel.parent.as_posix(), []).append(f"* [{rel.name}]({rel.as_posix()}): {title(path)}")
    folders = sorted(groups, key=lambda folder: (folder.split("/")[0] != "ProtogaLattice", folder))
    return "\n\n".join(f"`{folder}/`\n\n" + "\n".join(groups[folder]) for folder in folders)


def main():
    text = README.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        sys.exit(f"module_index: README.md needs one {BEGIN} … {END} block")
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    new = f"{head}{BEGIN}\n{index()}\n{END}{tail}"
    if "--check" in sys.argv[1:]:
        if new != text:
            sys.exit("module_index: README.md's module index is stale; run python3 scripts/module_index.py")
        print("module_index: up to date")
    else:
        README.write_text(new, encoding="utf-8")
        print("module_index: written")


main()
