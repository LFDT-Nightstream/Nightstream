#!/usr/bin/env python3
"""changes.py -- print which push checks the commit at HEAD needs, as `rust=` and `formal=` lines.

Usage:  python3 .github/changes.py DEFAULT_BRANCH REF_NAME BEFORE

On the default branch a push changes `BEFORE..HEAD`. On any other ref the change is everything
since HEAD left the default branch, so a docs push after a code push still runs the code's checks.
A check is skipped only when every changed file is Markdown that the check does not read. The Rust
jobs read none. `formal` reads its own folder, the vectors, the decision records and the documents
`formal/scripts/doc_names.py` checks. Any error exits nonzero, and the workflows then run every check.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "formal" / "scripts"))
from doc_names import DOCS  # noqa: E402

FORMAL_TREES = ("formal/", "vectors/", "paper/decisions/")
FORMAL_DOCS = {doc.relative_to(REPO).as_posix() for doc in DOCS}


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def changed_files(default_branch, ref_name, before):
    if ref_name == default_branch:
        base = before
    else:
        base = git("merge-base", f"origin/{default_branch}", "HEAD").strip()
    out = git("diff", "--name-only", "--no-renames", "-z", f"{base}..HEAD")
    return [path for path in out.split("\0") if path]


def needs(paths):
    rust = any(not path.endswith(".md") for path in paths)
    formal = rust or any(path.startswith(FORMAL_TREES) or path in FORMAL_DOCS for path in paths)
    return {"rust": rust, "formal": formal}


def self_test():
    cases = [
        ([], False, False),
        (["AGENTS.md", "CLAUDE.md", "crates/DESIGN.md", "crates/DESIGN-HISTORY.md"], False, False),
        (["README.md"], False, True),
        (["SPEC.md", "AGENTS.md"], False, True),
        (["formal/STATUS.md"], False, True),
        (["vectors/README.md"], False, True),
        (["paper/decisions/DR-999-new.md"], False, True),
        (["AGENTS.md", "crates/protogalattice/src/lib.rs"], True, True),
        (["formal/ProtogaLattice.lean"], True, True),
        ([".github/workflows/rust.yml"], True, True),
        (["Cargo.lock"], True, True),
    ]
    for paths, rust, formal in cases:
        got = needs(paths)
        if got != {"rust": rust, "formal": formal}:
            sys.exit(f"changes: {paths} gives {got}, expected rust={rust} formal={formal}")


def main():
    self_test()
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    paths = changed_files(*sys.argv[1:])
    print(f"changes: {len(paths)} files changed", *paths, sep="\n  ", file=sys.stderr)
    for check, needed in needs(paths).items():
        print(f"{check}={'true' if needed else 'false'}")


if __name__ == "__main__":
    main()
