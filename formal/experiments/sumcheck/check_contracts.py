"""Check an additive experiment against a commit after regenerating formal/STATUS.md."""

from collections import Counter
from pathlib import Path
import re
import subprocess
import sys


def inventory(text):
    section = ""
    entries = Counter()
    blank = Counter()
    for line in text.splitlines():
        if line.startswith("## "):
            section = line
        elif line.startswith("- `") or line.startswith("Assumption keys:"):
            entries[section, line] += 1
        elif line.startswith("| `"):
            fields = line.split(" | ", 5)
            if len(fields) != 6 or not section.startswith("## `tests."):
                raise ValueError(f"unexpected status row {line}")
            key = section, " | ".join(fields[:5])
            entries[key] += 1
            if not fields[-1].removesuffix("|").strip():
                blank[key] += 1
    count = sum(n for (_, line), n in entries.items() if line.startswith("| `"))
    summary = re.search(r"^- (\d+) targets in ", text, re.MULTILINE)
    if not count or not summary or count != int(summary[1]):
        raise ValueError(f"could not account for all targets ({count} rows)")
    return entries, blank, count


def check(base):
    def previous(path):
        return subprocess.check_output(["git", "show", f"{base}:formal/{path}"])

    old, empty, n = inventory(previous("STATUS.md").decode())
    new, blank, m = inventory(Path("STATUS.md").read_text())
    errors = []
    open_claims = "artifacts/open-claims.txt"
    prior_lines = previous(open_claims).decode().splitlines()
    current_lines = Path(open_claims).read_text().splitlines()
    key28_claims = {
        "ProtogaLattice.Claims.OpenSecurity.bounded_nonce_poseidon2_completeness",
        "ProtogaLattice.Claims.OpenSecurity.bounded_nonce_poseidon2_grinding",
        "ProtogaLattice.Claims.OpenSecurity.key28_compressed_opening_transfer",
        "ProtogaLattice.Claims.OpenSecurity.key28_history_recovery",
    }
    if set(current_lines) != set(prior_lines) | key28_claims:
        errors.append(f"changed baseline or unexpected additions in {open_claims}")
    if current_lines != sorted(current_lines) or len(current_lines) != len(set(current_lines)):
        errors.append(f"expected sorted, unique claims in {open_claims}")
    listed = Counter(line.split("`")[1] for section, line in new.elements()
                     if section == "## Open public claims")
    if listed != Counter(current_lines):
        errors.append(f"{open_claims} differs from STATUS.md")
    premises = "artifacts/claims-premises.tsv"
    baseline = previous(premises).splitlines(keepends=True)
    names = {row.split(b"\t", 1)[0] for row in baseline}
    current = Path(premises).read_bytes().splitlines(keepends=True)
    if [row for row in current if row.split(b"\t", 1)[0] in names] != baseline:
        errors.append(f"changed baseline rows in {premises}")
    for reason, rows in [("missing or changed", old - new), ("missing description", blank - empty)]:
        for section, row in rows:
            errors.append(f"{reason} in {section} {row}")
    if errors:
        sys.exit("\n".join(errors))
    print(f"{base} retained all {n} audited targets. Review {m-n} additional rows.")
    for section, row in new - old:
        if not row.startswith("| `"):
            print(f"Review addition in {section} {row}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Run from formal/ with one starting commit.")
    check(sys.argv[1])
