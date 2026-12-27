"""Verify the three linked Coin spends against the public Starstream registration."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import ROOT, append_probe, copy_sources, sandbox


def export(starstream, registration, directory):
    rust = directory / "Nightstream"
    star = directory / "Starstream"
    sandbox(ROOT, rust)
    copy_sources(starstream, star)
    setup = rust / "crates/protogalattice/src/folding/setup.rs"
    source = setup.read_text()
    key = "let key = CommitKey::new(shape.kappa(), shape.m(), source)?;"
    if source.count(key) != 1:
        raise RuntimeError("expected one lane key constructor")
    probe = "export_change_registration(&ccs, &layout, pp.words()[0].get()).unwrap();"
    setup.write_text(source.replace(key, f"{probe}\n        {key}"))
    append_probe(setup, "change.rs")
    result = subprocess.run(
        ["cargo", "test", "--locked", "--release", "-p", "starstream-ledger",
         "--features", "pgl-proving", "--test", "change_verify", "--",
         "--exact", "verify_change_golden", "--ignored"],
        cwd=star, check=True, text=True, stdout=subprocess.PIPE,
        env=dict(os.environ, CHANGE_REGISTRATION=str(registration),
                 CARGO_TARGET_DIR=str(directory / "target")),
    )
    print(result.stdout, end="")
    if "1 passed;" not in result.stdout:
        raise RuntimeError("the change ledger check did not run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starstream", type=Path, help="Starstream checkout with the live patch applied")
    parser.add_argument("output", type=Path, help="new public registration directory")
    args = parser.parse_args()
    registration = args.output.resolve()
    registration.mkdir()
    subprocess.run([sys.executable, "-B", "vectors/change_check.py"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        export(args.starstream.resolve(), registration, Path(tmp))
    subprocess.run(["lake", "exe", "pgl-verify-create-file", "--test", "--change",
                    registration, ROOT / "vectors/starstream/change/joint.bin"],
                   cwd=ROOT / "formal", check=True)


if __name__ == "__main__":
    main()
