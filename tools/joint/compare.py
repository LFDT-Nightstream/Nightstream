"""Compare the generated DR-041 Rust builder and the Lean emitter locally."""

import argparse
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "vectors/starstream/ordered_create"


def copy_sources(source, tree, *paths):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths],
        cwd=source,
    )
    for name in os.fsdecode(files).split("\0"):
        if name and (source / name).is_file():
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, tree / name)


def sandbox(source, tree):
    copy_sources(source, tree, "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "frontend", "crates", "arm64", "x86")
    (tree / "vectors").symlink_to(source / "vectors", target_is_directory=True)


def append_probe(target, probe):
    with target.open("a") as out:
        out.write("\n" + Path(__file__).with_name(probe).read_text())


def check_caller(tree):
    target = tree / "crates/protogalattice/tests/joint_api.rs"
    shutil.copyfile(Path(__file__).with_name("public_api.rs"), target)
    result = subprocess.run(
        ["cargo", "test", "--locked", "-p", "protogalattice", "--no-default-features",
         "--features", "prover", "--test", "joint_api", "--", "--nocapture"],
        cwd=tree, check=True, stdout=subprocess.PIPE, text=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(tree / "target")),
    )
    print(result.stdout, end="")
    sizes = [line for line in result.stdout.splitlines() if line.endswith("padded columns")]
    if len(sizes) != 1:
        raise RuntimeError("incomplete public callback results")


def rust(source, output, reference):
    output.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        sandbox(source, tree)
        check_caller(tree)
        append_probe(tree / "crates/pgl-starstream/tests/unit/create_history.rs", "registration.rs")
        append_probe(tree / "crates/protogalattice/src/circuit/builder.rs", "assignment.rs")
        subprocess.run(
            ["cargo", "test", "--release", "--locked", "-p", "pgl-starstream",
             "--lib", "export_joint_registration", "--", "--nocapture"],
            cwd=tree, check=True,
            env=dict(os.environ, JOINT_OUTPUT=str(output), JOINT_REFERENCE=str(reference),
                     CARGO_TARGET_DIR=str(tree / "target")),
        )
    check_outputs(output)


def check_outputs(directory):
    for lane in range(3):
        path = directory / f"{lane}-Ordered"
        if path.stat().st_size <= 80 or path.stat().st_size % 8:
            raise ValueError(f"Incomplete registration {path}")


def lean(output):
    output.mkdir()
    shutil.copyfile(FIXTURE / "authorized-amount.wasm", output / "authorized-amount.wasm")
    for name in ("input.json", "rows.json"):
        with lzma.open(FIXTURE / (name + ".xz")) as src, (output / name).open("wb") as dst:
            shutil.copyfileobj(src, dst)
    subprocess.run(["lake", "exe", "pgl-joint-registration", str(output)],
                   cwd=ROOT / "formal", check=True)
    check_outputs(output)


def compare(left, right):
    for lane in range(3):
        name = f"{lane}-Ordered"
        with (left / name).open("rb") as a, (right / name).open("rb") as b:
            offset = 0
            while True:
                x, y = a.read(1 << 20), b.read(1 << 20)
                if x != y:
                    i = next(i for i in range(0, max(len(x), len(y)), 8)
                             if x[i:i+8] != y[i:i+8])
                    raise ValueError(
                        f"{name} word {offset + i//8} differs in {left} and {right}: "
                        f"{x[i:i+8].hex()} vs {y[i:i+8].hex()}"
                    )
                if not x:
                    break
                offset += len(x) // 8
    print(f"All three registrations agree between {left.name} and {right.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local directory")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    lean(out / "lean")
    rust(ROOT, out / "generated", out / "lean")
    compare(out / "lean", out / "generated")
    subprocess.run(["lake", "exe", "pgl-joint-registration", out / "lean",
                    "--check", out / "generated"], cwd=ROOT / "formal", check=True)


if __name__ == "__main__":
    main()
