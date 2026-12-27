import os
from pathlib import Path
import subprocess
import tempfile

from compare import ROOT, append_probe, sandbox


def main():
    formal = ROOT / "formal"
    subprocess.run(["lake", "build", "--wfail", "+scripts.Create.JointRust",
                    "+scripts.Create.JointAssignment"], cwd=formal, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        fixture = tree / "ordered.bin"
        env = dict(os.environ, PGL_ORDERED_REFERENCE=str(fixture))
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true",
                        "scripts/joint_checks.lean"], cwd=formal, env=env, check=True)
        if not fixture.is_file() or not fixture.stat().st_size:
            raise RuntimeError("Lean did not export an ordered registration")
        sandbox(ROOT, tree)
        append_probe(tree / "crates/protogalattice/src/circuit/ccs/builder.rs", "ordered.rs")
        result = subprocess.run(
            ["cargo", "test", "--locked", "-p", "protogalattice", "--no-default-features",
             "--features", "prover", "--lib", "compare_ordered_registration", "--", "--nocapture"],
            cwd=tree, env=dict(env, CARGO_TARGET_DIR=str(tree / "target")),
            stdout=subprocess.PIPE, text=True,
        )
        print(result.stdout, end="")
        result.check_returncode()
        if "test result: ok. 1 passed;" not in result.stdout:
            raise RuntimeError("ordered registration probe did not run")


if __name__ == "__main__":
    main()
