from pathlib import Path
import subprocess
import tempfile

from compare import ROOT, append_probe, sandbox


def main():
    formal = ROOT / "formal"
    subprocess.run(["lake", "build", "--wfail", "+scripts.Create.JointOrderedEquivalence",
                    "+scripts.Create.JointAssignment"], cwd=formal, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        sandbox(ROOT, tree)
        fixture = tree / "crates/protogalattice/ordered.bin"
        subprocess.run(["lake", "env", "lean", "-DwarningAsError=true",
                        "--run", "scripts/joint_checks.lean", str(fixture)], cwd=formal, check=True)
        if not fixture.is_file() or not fixture.stat().st_size:
            raise RuntimeError("Lean did not export an ordered registration")
        append_probe(tree / "crates/protogalattice/src/circuit/ccs/builder.rs", "ordered.rs")
        result = subprocess.run(
            ["cargo", "test", "--locked", "--target-dir", str(tree / "target"),
             "-p", "protogalattice", "--no-default-features",
             "--features", "prover", "--lib", "compare_ordered_registration", "--", "--nocapture"],
            cwd=tree,
            stdout=subprocess.PIPE, text=True,
        )
        print(result.stdout, end="")
        result.check_returncode()
        if "test result: ok. 1 passed;" not in result.stdout:
            raise RuntimeError("ordered registration probe did not run")


if __name__ == "__main__":
    main()
