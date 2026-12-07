import ProtogaLattice.Implementation.Export.Vectors.LaneRunVectors

/-!
# `pgl-lane-run-vectors`

`lake exe pgl-lane-run-vectors [DIR]` writes the files of `Export.LaneRun.files` into `DIR`, by
default `../vectors/lane_run`. It writes nothing if a self-check of the emitter fails. It is
compiled, so the executable reference runs as native code.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.LaneRun.run args
