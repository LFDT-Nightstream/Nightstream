"""Exercise both directions of the cut-2 application gate in isolated ledger processes."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PROVER = b"WHITEOUT_LEAN phase=prover checked_bytes=12504"
VERIFIER = b"WHITEOUT_LEAN phase=verifier checked_bytes=12504"


def run(binary, folder, name, test, stdin, checker, *, mismatch=False):
    env = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ}
    env.update(LC_ALL="C", RAYON_NUM_THREADS="8", WHITEOUT_LEAN=str(checker))
    result = subprocess.run(
        [str(binary), f"live_create::{test}", "--exact", "--ignored", "--nocapture"],
        cwd=folder, env=env, timeout=600, input=stdin,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    log = result.stdout
    path = folder / (name + ".log")
    path.write_bytes(log)
    if mismatch:
        if result.returncode == 0 or b"Lean mismatch at byte " not in log:
            raise ValueError(f"expected fail-closed bridge rejection in {path}")
    elif result.returncode or b"test result: ok. 1 passed" not in log or VERIFIER not in log:
        raise ValueError(f"missing successful check in {path}")
    print(name, result.returncode, log.count(PROVER), log.count(VERIFIER), flush=True)
    return log


def verify(binary, tx, folder, checker, *, negative=False):
    folder.mkdir()
    shutil.copyfile(tx, folder / "create-transaction.cbor")
    name = "altered-output" if negative else "verify"
    log = run(binary, folder, name, "verify_exported_joint_create", b"automatic\n",
              checker, mismatch=negative)
    if negative:
        return
    digest = hashlib.sha256(tx.read_bytes()).hexdigest().encode()
    if b"transaction_sha256=" + digest not in log or b"altered_circuit_and_source_rejected=3" not in log:
        raise ValueError(f"missing identity or altered-input controls in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=HERE / "bridge.sh")
    parser.add_argument("--exports", type=Path, nargs="*")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    checker = args.checker.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir()
    if args.exports:
        for j, path in enumerate(args.exports):
            verify(binary, path, out / f"verified-{j}", checker)
        return
    log = run(binary, out, "prove", "benchmark_live_pgl_create",
              b"939524096\nautomatic\nwarm\nwarm\nfinish\n", checker)
    names = ("cold", "warm1", "warm2")
    for name in names:
        sample, marker, log = log.partition(b"PGL_JOINT_ARTIFACT pass=" + name.encode() + b" ")
        if not marker or PROVER not in sample or sample.count(VERIFIER) < 2:
            raise ValueError(f"incomplete Lean checks for {name}")
        verify(binary, out / f"{name}-transaction.cbor", out / f"verified-{name}", checker)
    verify(binary, out / "cold-transaction.cbor", out / "negative", HERE / "altered.sh", negative=True)


if __name__ == "__main__":
    main()
