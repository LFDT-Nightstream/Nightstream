"""Regenerate the Lean bytes pinned by VerificationKey::new for v1."""
import argparse
from pathlib import Path

FORMAL = Path(__file__).resolve().parents[1]
ARTIFACT = FORMAL.parent / "crates/protogalattice/artifacts/key30.vk"
OUTPUT = FORMAL / "ProtogaLattice/Implementation/Compression/Akita/Setup/Key30Bytes.lean"


def module(data):
    width = 32
    words = [int.from_bytes(data[start:start + width], "little") for start in range(0, len(data), width)]
    literals = ",\n      ".join(f"0x{word:x}" for word in words)
    return f"""import ProtogaLattice.Implementation.Transcript.Encoding.Bytes

/-! # Pinned bytes of the registered v1 verification key -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

/-- `crates/protogalattice/artifacts/key30.vk` as embedded by Rust's v1 schedule. -/
def key30Bytes : List UInt8 :=
  (([{literals}] : List Nat).flatMap (wordBytes {width})).take {len(data)}

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = module(ARTIFACT.read_bytes())
    if args.check:
        if OUTPUT.read_text() != source:
            raise SystemExit("key30.vk differs from Key30Bytes.lean; regenerate with scripts/key30_bytes.py")
    else:
        OUTPUT.write_text(source)


if __name__ == "__main__":
    main()
