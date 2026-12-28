#!/usr/bin/env python3
"""Count the modules under a prefix that each root module imports, directly or not.

Usage, from `formal/`:

  python3 scripts/import_closure.py ProtogaLattice.Proofs.History Trusted.V1 ProtogaLattice.Claims.IVC

The last line counts the modules that no given root imports. The script reads import lines only and
needs no Lean build.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"ProtogaLattice": ROOT, "PGLToMathlib": ROOT, "tests": ROOT,
           "scripts": ROOT, "comparator": ROOT / "comparator"}
IMPORT = re.compile(r"^(?:public )?import (\S+)", re.M)


def modules():
    files = [(base, path) for folder, base in SOURCES.items() for path in (ROOT / folder).rglob("*.lean")]
    akita = ROOT / "akita296"
    files += [(akita, path) for path in akita.glob("*.lean")]
    for base in (akita / "model", akita / "native/wire-atoms", akita / "native/terminal-queries"):
        files += [(base, path) for path in base.rglob("*.lean")]
    files += [(ROOT, path) for path in ROOT.glob("*.lean")]
    return {".".join(path.relative_to(base).with_suffix("").parts): path.read_text(encoding="utf-8")
            for base, path in files}


def closure(root, imports):
    seen, stack = {root}, [root]
    while stack:
        new = [name for name in imports[stack.pop()] if name not in seen]
        seen.update(new)
        stack.extend(new)
    return seen


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    prefix, roots = sys.argv[1] + ".", sys.argv[2:]
    texts = modules()
    unknown = [root for root in roots if root not in texts]
    if unknown:
        sys.exit(f"import_closure: no module named {', '.join(unknown)}")
    imports = {name: [m for m in IMPORT.findall(text) if m in texts] for name, text in texts.items()}
    inside = {name for name in texts if name.startswith(prefix)}

    def report(label, names):
        print(f"{label}: {len(names)} modules, {sum(texts[n].count(chr(10)) for n in names)} lines")

    report(sys.argv[1], inside)
    reached = set()
    for root in roots:
        used = closure(root, imports) & inside
        reached |= used
        report(root, used)
    report("in none of these", inside - reached)


main()
