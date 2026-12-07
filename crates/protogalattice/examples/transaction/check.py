#!/usr/bin/env python3
"""check.py -- run the transaction example as a client and a node, in separate processes.

It builds the example in release, runs `transaction prove` into a directory, then runs
`transaction verify` on it in a fresh process, which must accept every proof. Then it copies the
directory, flips the lowest bit of the shared proof's last byte, which is in Akita's opening, and
runs `transaction verify` on the copy. That run must exit with status 1, reject the shared proof
and still accept each run's own proof. The example's output goes to stdout as it runs, and after
each process the script prints its maximum resident set size from `wait4`.

From the repository root:

  python3 crates/protogalattice/examples/transaction/check.py [DIR]

DIR defaults to a temporary directory, which is deleted afterwards. With DIR given, the client's
files stay in DIR and the changed copy in DIR-flipped.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BINARY = ROOT / "target" / "release" / "examples" / "transaction"


def run(*args):
    """Run the example, echo its output, and return its exit status and stdout's lines."""
    argv = [str(BINARY), *map(str, args)]
    print(f"$ transaction {' '.join(argv[1:])}", flush=True)
    read, write = os.pipe()
    pid = os.posix_spawn(argv[0], argv, os.environ,
                         file_actions=[(os.POSIX_SPAWN_DUP2, write, 1), (os.POSIX_SPAWN_CLOSE, read)])
    os.close(write)
    lines = []
    with os.fdopen(read) as out:
        for line in out:
            print(line, end="", flush=True)
            lines.append(line.rstrip("\n"))
    _, status, usage = os.wait4(pid, 0)
    # ru_maxrss is in bytes on macOS and in KiB on Linux.
    peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(f"  maximum resident set size {peak / 1e9:.1f} GB", flush=True)
    return os.waitstatus_to_exitcode(status), lines


def verdicts(lines):
    """Each proof's label and whether `verify` accepted it."""
    out = {}
    for line in lines:
        label, sep, rest = line.partition(": ")
        if sep and ("verified in" in rest or "rejected in" in rest):
            out[label] = "verified in" in rest
    return out


def fail(msg):
    sys.exit(f"check: {msg}")


def check(dir):
    flipped = dir.with_name(dir.name + "-flipped")
    status, _ = run("prove", dir)
    if status != 0:
        fail(f"prove exited with status {status}")

    status, lines = run("verify", dir)
    seen = verdicts(lines)
    if status != 0 or len(seen) < 2 or not all(seen.values()):
        fail(f"verify of the client's files exited with status {status} and gave {seen}")

    shutil.copytree(dir, flipped)
    proof = flipped / "transaction.bin"
    data = bytearray(proof.read_bytes())
    data[-1] ^= 1
    proof.write_bytes(data)
    status, lines = run("verify", flipped)
    seen = verdicts(lines)
    others = {label: ok for label, ok in seen.items() if label != "transaction"}
    if status != 1 or seen.get("transaction") is not False or not others or not all(others.values()):
        fail(f"verify of the flipped byte exited with status {status} and gave {seen}")
    print(f"check: verify accepts the {len(seen)} proofs, and with one byte of the shared proof "
          f"flipped it rejects that proof alone and exits with status 1")


def main():
    build = ["cargo", "build", "--offline", "--release", "-p", "protogalattice", "--example", "transaction"]
    if subprocess.run(build, cwd=ROOT).returncode != 0:
        fail("the example does not build")
    if len(sys.argv) > 1:
        dir = Path(sys.argv[1]).resolve()
        if dir.exists() or dir.with_name(dir.name + "-flipped").exists():
            fail(f"{dir} or its -flipped copy exists already")
        check(dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp) / "transaction")


if __name__ == "__main__":
    main()
