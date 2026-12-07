import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors

/-!
# `pgl-lane-fs-vectors`

`lake exe pgl-lane-fs-vectors [DIR]` writes the files of `Export.LaneFs.files` into `DIR`, by
default `../vectors/lane_fs`. It writes nothing if a self-check of the emitter fails. It is
compiled, so the executable reference runs as native code.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.LaneFs.run args
