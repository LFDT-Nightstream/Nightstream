import ProtogaLattice.Implementation.Export.Circuits.CircuitVectors

/-!
# `pgl-circuit-vectors`

`lake exe pgl-circuit-vectors [DIR]` writes the files of `Export.Circuit.files` into `DIR`, by
default `../vectors/circuit`. It writes nothing if a self-check of the emitter fails. It is
compiled, so the circuits' programs run as native code.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.Circuit.run args
