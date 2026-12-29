import ast
import re
from pathlib import Path


def _parameters():
    path = Path(__file__).resolve().parents[2] / "frontend/pgl-application/src/ccs/crypto/poseidon2_constants.rs"
    header = "pub static INSTANCE_12: Instance<12> = Instance {"
    source = path.read_text()
    if source.count(header) != 1:
        raise ValueError("expected one width-12 instance")
    table = source.split(header)[1].split("};", 1)[0]
    fields = re.split(r"(\w+):", table)
    if fields[0].strip() or fields[1::2] != ["initial", "terminal", "internal", "diagonal"]:
        raise ValueError("unexpected Poseidon2 instance layout")
    initial, terminal, internal, diagonal = [
        ast.literal_eval(re.sub(r"fq\(([0-9]+)\)", r"\1", values.strip().removesuffix(",")))
        for values in fields[2::2]
    ]
    if [len(xs) for xs in (initial, terminal, internal, diagonal)] != [4, 4, 22, 12]:
        raise ValueError("unexpected width-12 parameters")
    if any(len(row) != 12 for row in initial + terminal):
        raise ValueError("wrong full round width")
    rounds = initial + [[x] for x in internal] + terminal
    if any(type(x) is not int or not 0 <= x < 2**64 - 59 for row in rounds + [diagonal] for x in row):
        raise ValueError("noncanonical Poseidon2 constant")
    return f"""import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2

open ProtogaLattice.Exec.Poseidon2

namespace JointBridge

private def eventParams : Params :=
  ⟨12, 7, 8, 22, {rounds}, {diagonal}⟩

#guard grainConstants (q := modulus) 64 12 8 22 == eventParams.roundConstants

end JointBridge
"""


if __name__ == "__main__":
    print(_parameters())
