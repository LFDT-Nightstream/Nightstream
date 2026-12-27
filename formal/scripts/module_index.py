#!/usr/bin/env python3
"""Write or check MODULES.md, the module index: every Lean module, grouped by folder, with the
title of its module docstring. A module without a `# Title` docstring is an error.

Usage:  python3 scripts/module_index.py            rewrite MODULES.md
        python3 scripts/module_index.py --check    fail if MODULES.md is stale
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ROOT / "MODULES.md"
HEADER = """\
# Lean modules

Every Lean module of the package by folder, with the title of its module docstring.
`python3 scripts/module_index.py` generates this file, so do not edit it by hand.
"""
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
    new = f"{HEADER}\n{index()}\n"
    if "--check" in sys.argv[1:]:
        if not MODULES.is_file() or new != MODULES.read_text(encoding="utf-8"):
            sys.exit("module_index: MODULES.md is stale; run python3 scripts/module_index.py")
        print("module_index: up to date")
    else:
        MODULES.write_text(new, encoding="utf-8")
        print("module_index: written")


main()
