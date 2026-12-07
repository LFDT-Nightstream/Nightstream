#!/usr/bin/env python3
"""Rewrite each `#audit_axioms <name>` line of the given test files to the fully qualified name.

Lean resolves the names. Each file is elaborated with `lake lean <file> -- --json`, and every
"Write `#audit_axioms <full>`." that `#audit_axioms` reports for an unqualified name is applied to
its line. Files are processed in import order, so a test file is rewritten before any test file
that imports it is elaborated. A qualified line draws no such error, so a rerun changes nothing.

Usage:  python3 scripts/qualify_audits.py [tests/Foo.lean ...]   (default every tests/**/*.lean)
After rewriting a file it elaborates the file again, and exits 1 if any audit line still
reports an error.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = re.compile(r"^(#audit_axioms\s+)(\S+)(.*)$")
FIX = re.compile(r"Write `#audit_axioms (\S+)`\.$")


def module_of(path):
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def imports_of(path):
    mods = []
    for line in path.read_text().splitlines():
        words = line.split("--")[0].split()
        if "import" in words:
            mods += words[words.index("import") + 1:]
    return mods


def import_order(paths):
    by_module = {module_of(p): p for p in paths}
    done, order = set(), []

    def visit(p):
        if p in done:
            return
        done.add(p)
        for m in imports_of(p):
            if m in by_module:
                visit(by_module[m])
        order.append(p)

    for p in paths:
        visit(p)
    return order


def messages(path):
    rel = str(path.relative_to(ROOT))
    run = subprocess.run(["lake", "lean", rel, "--", "--json"], cwd=ROOT, capture_output=True, text=True)
    msgs = [json.loads(l) for l in run.stdout.splitlines() if l.startswith("{")]
    if run.returncode != 0 and not msgs:
        sys.exit(f"{rel}: `lake lean` did not elaborate the file:\n{run.stdout}{run.stderr}")
    return [m for m in msgs if Path(m["fileName"]).resolve() == path]


def audit_errors(path, audit_lines):
    return [m for m in messages(path) if m["severity"] == "error" and m["pos"]["line"] in audit_lines]


def qualify(path):
    lines = path.read_text().split("\n")
    audit_lines = {i + 1 for i, l in enumerate(lines) if AUDIT.match(l)}
    if not audit_lines:
        return 0, []
    errors = audit_errors(path, audit_lines)
    changed = 0
    for m in errors:
        fix = FIX.search(m["data"])
        if fix:
            head, _, tail = AUDIT.match(lines[m["pos"]["line"] - 1]).groups()
            lines[m["pos"]["line"] - 1] = head + fix.group(1) + tail
            changed += 1
    if changed:
        path.write_text("\n".join(lines))
        errors = audit_errors(path, audit_lines)
    rel = path.relative_to(ROOT)
    return changed, [f"{rel}:{m['pos']['line']}: {m['data']}" for m in errors]


def main(argv):
    paths = [Path(a).resolve() for a in argv]
    paths = paths or sorted((ROOT / "tests").rglob("*.lean"))
    total, unresolved = 0, []
    for path in import_order(paths):
        changed, bad = qualify(path)
        print(f"{path.relative_to(ROOT)}: {changed} line(s) qualified")
        total += changed
        unresolved += bad
    print(f"total: {total} line(s) qualified")
    for u in unresolved:
        print(u, file=sys.stderr)
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
