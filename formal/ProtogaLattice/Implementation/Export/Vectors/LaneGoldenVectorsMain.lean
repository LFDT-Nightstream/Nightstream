import ProtogaLattice.Implementation.Export.Vectors.LaneGoldenVectors

/-!
# `pgl-lane-golden`

`lake exe pgl-lane-golden [ROOT]` writes the files of `Export.LaneGolden.files` under `ROOT`, by
default `../vectors`: `golden/poseidon2/circuit.json` and `setup.json`, and
`lane_golden/poseidon2/run.json` and `decide_reject.json`. It writes nothing
if a self-check of the emitter fails. It is compiled, so the executable reference runs as native
code.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.LaneGolden.run args
