"""Export the pinned Akita runtime crates from the two patched Git trees."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "vendor/akita/pins.json").read_text())
EXPORT_FILES = ("LICENSE-MIT", "LICENSE-APACHE", "rustfmt.toml")
EXTERNAL_TEST_MODULES = {"akita-cpu-backend": "tests/unit", "akita-pcs": "tests/support"}
UPSTREAM_LEAVES = {"akita-error", "akita-algebra", "akita-serialization"}
VERIFIER = {"akita-verifier", "akita-types", "akita-config", "akita-schedules", "akita-params",
            "akita-transcript", "akita-challenges", "akita-sumcheck"}
AUDIT_FILES = {"crates/akita-params/src/sis/generated_sis_table/policy_audit.csv",
               "crates/akita-params/src/sis/generated_sis_table/policy_review.txt"}
PROVER = VERIFIER | {"akita-pcs", "akita-setup", "akita-prover", "akita-cpu-backend"}


def git(source, *args):
    return subprocess.check_output(["git", "-C", source, *args], text=True).strip()


def runtime_manifest(source, role, package, shared):
    pin = PINS[role]
    text = (source / "crates" / package / "Cargo.toml").read_text()
    sections = re.split(r"(?=^\[)", text, flags=re.MULTILINE)
    keep = [s for s in sections if s.startswith(("[dependencies]", "[features]", "[build-dependencies]", "[target."))]
    if any(s.startswith("[target.") and "dev-dependencies]" in s.splitlines()[0] for s in keep):
        raise ValueError(f"unexpected target-specific dev dependency in {package}")
    body = "\n".join(keep).strip()
    for name in UPSTREAM_LEAVES:
        body = body.replace(f'path = "../{name}"', f'git = "{pin["url"]}", rev = "{pin["base"]}"')
    dev = re.search(r"^\[dev-dependencies\]\n(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    if dev:
        for name in re.findall(r"^([a-z0-9_-]+) =", dev[1], re.MULTILINE):
            if not re.search(f"^{name} = ", body, re.MULTILINE):
                body = re.sub(f'^  "{name}/[^"]+",\n', "", body, flags=re.MULTILINE)
    lib = f"../../prover/{package}/src/lib.rs" if shared else "src/lib.rs"
    return f'''[package]
name = "{package}"
version = "0.1.0+nightstream.{role}"
edition = "2021"
rust-version = "1.99.1"
license = "Apache-2.0 OR MIT"

[lib]
path = "{lib}"

{body}
'''


def export(prover, verifier, dest):
    for role, source, packages in (("prover", prover, PROVER), ("verifier", verifier, VERIFIER)):
        pin = PINS[role]
        if git(source, "write-tree") != pin["tree"] or git(source, "diff"):
            raise ValueError(f"{role} sources differ from the pinned patched tree")
        for package in sorted(packages):
            path = f"crates/{package}/src"
            shared = role == "verifier" and git(source, "rev-parse", f'{pin["tree"]}:{path}') == git(
                prover, "rev-parse", f'{PINS["prover"]["tree"]}:{path}')
            target = dest / role / package
            target.mkdir(parents=True, exist_ok=False)
            if not shared:
                paths = [path]
                if package in EXTERNAL_TEST_MODULES:
                    paths.append(f"crates/{package}/{EXTERNAL_TEST_MODULES[package]}")
                for file in git(source, "ls-files", "-z", "--", *paths).rstrip("\0").split("\0"):
                    if file in AUDIT_FILES:
                        continue
                    out = target / Path(file).relative_to(f"crates/{package}")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / file, out)
            build = source / "crates" / package / "build.rs"
            if build.exists():
                shutil.copyfile(build, target / "build.rs")
            (target / "Cargo.toml").write_text(runtime_manifest(source, role, package, shared))
    for name in EXPORT_FILES:
        if (prover / name).read_bytes() != (verifier / name).read_bytes():
            raise ValueError(f"upstream exports differ: {name}")
        shutil.copyfile(prover / name, dest / name)


def runtime_digest(dest):
    digest = hashlib.sha256()
    files = [dest / name for name in EXPORT_FILES]
    for role in ("prover", "verifier"):
        files.extend(p for p in (dest / role).rglob("*") if p.is_file())
    for file in sorted(files):
        digest.update(file.relative_to(dest).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def verify(dest):
    if runtime_digest(dest) != PINS["runtime_sha256"]:
        raise ValueError("runtime sources differ from vendor/akita/pins.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    generate = commands.add_parser("export")
    for name in ("prover", "verifier", "output_directory"):
        generate.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "check":
        verify(ROOT / "vendor/akita")
    else:
        export(args.prover, args.verifier, args.output_directory)
        verify(args.output_directory)
