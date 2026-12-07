"""Check the Lean constants against the pinned compiler output and dynamic verifier codec."""
import re
import sys
from pathlib import Path

llvm, dynamic, lean = (Path(arg).read_text() for arg in sys.argv[1:])


def body(name, arg):
    match = re.search(rf"^define [^\n]*\bi64 @{name}\({arg}\)[^\n]*\{{\n([^}}]*)\}}", llvm, re.M)
    if not match:
        raise ValueError(f"Missing 64-bit function {name}")
    lines = [line.strip() for line in match[1].strip().splitlines()]
    if not re.fullmatch(r"[\w.]+:", lines.pop(0)):
        raise ValueError(f"Unrecognized entry block in {name}")
    return lines


returns = []
for count in range(25):
    step, = body(f"w24_{count}", "")
    match = re.fullmatch(r"ret i64 (\d+)", step)
    if not match:
        raise ValueError(f"Width {count} did not specialize to a literal")
    returns.append(int(match[1]))
assert returns == [int(n) for n in dynamic.split()]
assert returns == [int(n) for n in re.search(r"def returns : Array Nat := #\[([\d, ]+)\]", lean)[1].split(",")]

steps = body("w24_candidate", r"i64 noundef %word")
match = re.fullmatch(r"(%[\w.]+) = icmp ult i64 %word, (-?\d+)", steps[0])
compare, modulus = match[1], int(match[2]) % (1 << 64)
match = re.fullmatch(rf"(%[\w.]+) = select i1 {re.escape(compare)}, i64 %word, i64 (-?\d+)", steps[1])
result, invalid = match[1], int(match[2]) % (1 << 64)
assert steps[2:] == [f"ret i64 {result}"]
assert f"if word < {modulus} then word else {invalid}" in lean
print(f"Matched {len(returns)} width functions, dynamic calls, and the candidate decoder")
