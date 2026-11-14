import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import tomllib


def regenerate(offline: bool) -> None:
    name = "sha256-compact"
    corpus = Path(__file__).resolve().parent
    guest = corpus / name
    manifest = tomllib.loads((guest / "Cargo.toml").read_text())
    library = manifest["package"]["name"].replace("-", "_")
    command = [
        "cargo", "+1.97",
        "--config", 'target.wasm32-unknown-unknown.rustflags=["-C", "target-cpu=mvp"]',
        "--config", "profile.release.lto=true",
        "--config", "profile.release.codegen-units=1",
        "--config", "profile.release.strip=true",
        "--config", "profile.release.incremental=false",
        "rustc", "--locked", "--release", "--target", "wasm32-unknown-unknown",
        "--target-dir", str(guest / "target"),
    ]
    if offline:
        command.append("--offline")
    command.extend(["--", "-C", "link-arg=-z", "-C", "link-arg=stack-size=1024"])
    subprocess.run(command, cwd=guest, check=True)
    wasm = guest / "target" / "wasm32-unknown-unknown" / "release" / f"{library}.wasm"
    output = wasm.read_bytes()
    expected = manifest["package"]["metadata"]["corpus"]["wasm-sha256"]
    actual = hashlib.sha256(output).hexdigest()
    if actual != expected:
        raise SystemExit(
            f"WASM SHA-256 mismatch: expected {expected}, got {actual}. "
            "Check the compiler and build settings against PROVENANCE.txt. "
            "Update the pinned hash only after review of an intended output change."
        )
    destination = corpus / f"{name}.wasm"
    with tempfile.NamedTemporaryFile(mode="wb", dir=corpus, suffix=".wasm", delete=False) as pending:
        pending.write(output)
        temporary = Path(pending.name)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Generated {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate local WASM corpus files (Python 3.11+).")
    parser.add_argument("--offline", action="store_true", help="Use only dependencies already in Cargo's cache.")
    args = parser.parse_args()
    regenerate(args.offline)


if __name__ == "__main__":
    main()
