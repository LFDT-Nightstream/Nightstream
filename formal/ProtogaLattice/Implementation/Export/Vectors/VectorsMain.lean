import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# `pgl-vectors`

`lake exe pgl-vectors [DIR]` writes the files of `Export.Vectors.files` into `DIR`, by default
`../vectors/rq`, which is the repository's `vectors/rq/` when run from `formal/`. It writes
nothing if a self-check of the emitter fails.
-/

def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/rq"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: pgl-vectors [DIR]"
      return 2
  match ProtogaLattice.Export.files with
  | .error e =>
    IO.eprintln s!"pgl-vectors: {e}"
    return 1
  | .ok fs =>
    IO.FS.createDirAll dir
    for (name, content) in fs do
      IO.FS.writeFile (dir / name) content
      IO.println s!"wrote {dir / name}"
    return 0
