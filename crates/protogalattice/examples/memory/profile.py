#!/usr/bin/env python3
"""profile.py -- a samply CPU profile of the `memory` example, with a summary in the terminal.

It builds the example in the `profiling` profile (the release build with symbols), records it with
samply at 1 kHz, saves the profile and its symbols, and prints the example's phase times, then the
functions with the most samples, by self time and by total time. `samply load` opens the saved
profile in the Firefox Profiler. With `--summary PROFILE` it only summarizes a saved profile. With
`--chain K` each step is K links of the reference chain (`memory --chain`).

  cargo install samply --locked
  python3 crates/protogalattice/examples/memory/profile.py --steps 2 --out prof
  samply load prof/memory-steps2.json.gz
"""
import argparse
import bisect
import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BIN = ROOT / "target" / "profiling" / "examples" / "memory"


def symbolizer(syms_path):
    """Library name -> (sorted rvas, names) from samply's `--unstable-presymbolicate` sidecar."""
    syms = json.loads(Path(syms_path).read_text())
    strings = syms["string_table"]
    out = {}
    for lib in syms["data"]:
        table = sorted(lib["symbol_table"], key=lambda e: e["rva"])
        out[lib["debug_name"]] = ([e["rva"] for e in table], [strings[e["symbol"]] for e in table],
                                  [e["size"] for e in table])
    return out


def short(name):
    """A Rust symbol without its hash and with `<A as B>` written `A as B`."""
    name = re.sub(r"::h[0-9a-f]{16}$", "", name)
    return name.replace("protogalattice::", "").replace("pgl_arith::", "").replace("pgl_hash::", "")


def summarize(profile_path, top):
    profile = json.load(gzip.open(profile_path))
    # samply writes `x.json.syms.json` beside `x.json.gz`.
    symbols = symbolizer(str(profile_path).removesuffix(".gz") + ".syms.json")
    libs = profile["libs"]
    self_count, total_count, samples = Counter(), Counter(), 0
    for thread in profile["threads"]:
        st, ft, fu, rt = thread["stackTable"], thread["frameTable"], thread["funcTable"], thread["resourceTable"]
        names = {}

        def frame_name(f):
            if f not in names:
                res = fu["resource"][ft["func"][f]]
                lib = libs[rt["lib"][res]]["debugName"] if res is not None and res >= 0 else "?"
                rvas, syms, sizes = symbols.get(lib, ([], [], []))
                i = bisect.bisect_right(rvas, ft["address"][f]) - 1
                names[f] = (short(syms[i]) if i >= 0 and ft["address"][f] < rvas[i] + sizes[i]
                            else f"{lib}+{ft['address'][f]:#x}")
            return names[f]

        stacks = {}
        for s in thread["samples"]["stack"]:
            if s is None:
                continue
            if s not in stacks:
                chain, k = [], s
                while k is not None:
                    chain.append(frame_name(st["frame"][k]))
                    k = st["prefix"][k]
                stacks[s] = chain
            chain = stacks[s]
            samples += 1
            self_count[chain[0]] += 1
            for name in set(chain):
                total_count[name] += 1
    print(f"{samples} samples")
    for title, counts in (("self", self_count), ("total", total_count)):
        print(f"\nby {title} time:")
        # Frames on every stack (main and the runtime) say nothing.
        for name, n in [(k, n) for k, n in counts.most_common() if n < samples][:top]:
            print(f"{100 * n / samples:6.1f}%  {n:>7}  {name[:140]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--out", default=".")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--summary", metavar="PROFILE", help="only summarize a saved profile")
    ap.add_argument("--chain", type=int, metavar="K", help="K links of the reference chain per step")
    args = ap.parse_args()
    if args.summary:
        summarize(args.summary, args.top)
        return
    subprocess.run(["cargo", "build", "--profile", "profiling", "-p", "protogalattice", "--example", "memory"],
                   cwd=ROOT, check=True)
    out = Path(args.out) / f"memory-steps{args.steps}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = ["--chain", str(args.chain)] if args.chain else []
    run = subprocess.run(["samply", "record", "--save-only", "--unstable-presymbolicate", "-o", str(out), "--",
                          str(BIN), str(args.steps), *extra], capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(f"samply failed:\n{run.stderr}")
    # samply writes its own warnings to stdout too, such as one per exited thread.
    for line in filter(lambda l: l.startswith("{"), run.stdout.splitlines()):
        event = json.loads(line)
        if event["event"] == "phase_finished":
            print(f"{event['phase']:>10}: {event['seconds']:8.3f} s")
    summarize(out, args.top)
    print(f"\nopen it with: samply load {out}")


if __name__ == "__main__":
    main()
