"""Check the two-counter run and DR-041 links across independent executions."""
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
    committed = json.loads(Path(__file__).with_name("joint_committed.json").read_text())
    rom = digest(0x50474C52414D02, [1, 0])
    if len(roots) != 65 or len(committed) != 65:
        raise ValueError("expected the initial state and 64 prefixes")
    for n, actual in enumerate(roots):
        counters = [10 + n // 2, 20 + (n + 1) // 2]
        app = [n % 2, 30 * n + n * (n + 1) // 2]
        expected = digest(0x50474C52414D03, [2, 2, 5, 2, 0] + rom + counters + app)
        if actual != expected:
            raise ValueError(f"wrong state after {n} steps")
        memory = digest(0x50474C52414D05, counters)
        opened = digest(0x50474C52414D06, [2, 2, 5, 2, 0] + rom + memory + app)
        if committed[n] != opened:
            raise ValueError(f"wrong committed state after {n} steps")
    ordered = json.loads(Path(__file__).with_name("joint_ordered.json").read_text())
    if [case[0] for case in ordered] != [[4, 1], [2, 2], [3, 2], [64]]:
        raise ValueError("wrong ordered execution lengths")
    for lengths, links in ordered:
        prior = [0] * 4
        for n, link in zip(lengths, links, strict=True):
            prior = digest(0x50474C52414D07, prior + committed[0] + [n] + committed[n])
            if link != prior:
                raise ValueError(f"wrong history in {lengths} after {n} steps")
    print("All 65 boundaries and four ordered histories match")


if __name__ == "__main__":
    main()
