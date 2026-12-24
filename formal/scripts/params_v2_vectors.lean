import ProtogaLattice.Implementation.Export.Parameters.V2Key28Vectors

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/params"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "v2_key28.json") (ProtogaLattice.Export.ParamsVectors.key28File.pretty ++ "\n")
