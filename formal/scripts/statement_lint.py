#!/usr/bin/env python3
"""statement_lint.py -- report statements that say less than they appear to.

Runs `#statement_lint` (`tests/Meta/StatementLint.lean`) with every root of the test library
imported and writes its findings as tab-separated lines: linter, scope, declaration, module,
detail. It reports and exits 0 whatever it finds; it fails only if Lean cannot run the linters.

The linters:

* `unused-prop-hyp`: an explicit propositional hypothesis of a theorem that no other binder, the
  conclusion or the proof term uses, counting an argument handed to a theorem that ignores it as
  no use;
* `exists-implication`: `∃ x, P x → Q` in a statement or in a definition a statement unfolds to;
* `structure-prop-field`: a structure field of type `Prop` or `… → Prop`;
* `free-object`: a binder of an exported claim that ranges over types, propositions, functions or
  predicates, with the hypotheses and instances that mention it;
* `open-claim-settled`: a theorem anywhere in the project whose type is an open proposition of
  `artifacts/open-claims.txt`, its negation, either of the two as a conjunct under leading
  existentials, its body or the negation of its body.

The scope of a finding is `claims` for a theorem under `ProtogaLattice.Claims` or an open
proposition, `status` for a target of `scripts/status.py` or a theorem that states one,
`claims-dep` or `status-dep` for a declaration their statements reach, and `library` or `tests`
for the rest of the project, which `--tree` adds.

Run after `lake build`, from `formal/`:

  python3 scripts/statement_lint.py OUT.tsv          the exported claims and what they state
  python3 scripts/statement_lint.py OUT.tsv --tree   every declaration of the project
"""
import argparse
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def roots():
    lake = tomllib.loads((ROOT / "lakefile.toml").read_text())
    for lib in lake["lean_lib"]:
        if lib["name"] == "ProtogaLatticeTests":
            return lib["roots"]
    sys.exit("statement_lint: no ProtogaLatticeTests library in lakefile.toml")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="file to write the findings to")
    parser.add_argument("--tree", action="store_true", help="lint every project declaration")
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    imports = "\n".join(f"import {root}" for root in ["ProtogaLattice", "PGLToMathlib", *roots()])
    source = (f"{imports}\n"
              f"set_option maxHeartbeats 0 in\nset_option maxRecDepth 100000 in\n"
              f"set_option statementLint.out {str(out)!r} in\n".replace("'", '"')
              + f"set_option statementLint.tree {'true' if args.tree else 'false'} in\n"
              f"#statement_lint\n")
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, dir=ROOT) as f:
        f.write(source)
    try:
        r = subprocess.run(["lake", "env", "lean", f.name], cwd=ROOT, text=True, capture_output=True)
    finally:
        Path(f.name).unlink()
    if r.returncode != 0:
        sys.exit(f"statement_lint: the linters did not run (run `lake build` first?):\n"
                 f"{r.stdout}{r.stderr}")
    print(r.stdout.split(": ", 1)[-1].strip())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
