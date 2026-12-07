import ProtogaLattice.Implementation.Export.Parameters.Vectors

/-!
# Params vectors

`lake env lean --run scripts/params_vectors.lean [DIR]` writes the files of
`Export.ParamsVectors.files` into `DIR`, by default `../vectors/params`. The emitter imports
Mathlib, so it runs in the interpreter rather than as a compiled executable.
-/

def main (args : List String) : IO UInt32 :=
  ProtogaLattice.Export.ParamsVectors.run args
