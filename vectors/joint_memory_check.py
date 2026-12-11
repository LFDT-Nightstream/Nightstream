"""Independently check each boundary in the DR-038 two-counter run."""
import json
from pathlib import Path

from package_common_check import Q, run_perm


def digest(domain, words):
    state = [0] * 12 + [domain, len(words), 0, 0]
    for start in range(0, len(words), 12):
        for i, word in enumerate(words[start:start + 12]):
            state[i] = (state[i] + word) % Q
        state = run_perm(state)[1]
    return state[:4]


def main():
    roots = json.loads(Path(__file__).with_name("joint_memory.json").read_text())
    rom = digest(0x50474C52414D02, [1, 0])
    if len(roots) != 65:
        raise ValueError("expected the initial state and 64 prefixes")
    for n, actual in enumerate(roots):
        counters = [10 + n // 2, 20 + (n + 1) // 2]
        app = [n % 2, 30 * n + n * (n + 1) // 2]
        expected = digest(0x50474C52414D03, [2, 2, 5, 2, 0] + rom + counters + app)
        if actual != expected:
            raise ValueError(f"wrong state after {n} steps")
    print("Joint memory initial state and 64 prefixes match")


if __name__ == "__main__":
    main()
