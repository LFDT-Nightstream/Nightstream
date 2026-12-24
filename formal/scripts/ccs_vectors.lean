import ProtogaLattice.Implementation.Export.Vectors.Common
import ProtogaLattice.Foundations.Ring.Rq.Setup

/-! # Sparse CCS assignments, public state and setup words -/

open Lean ProtogaLattice.Exec ProtogaLattice.Export ProtogaLattice.Export.Fs

namespace CcsVectors

def cubic : FqCCS q (2 ^ 2) (2 ^ 2) 2 where
  w := 1
  mats := ![[⟨1, 3, 3⟩, ⟨0, 1, 2⟩, ⟨3, 0, 1⟩, ⟨1, 3, -2⟩, ⟨0, 1, -1⟩],
    [⟨3, 0, 1⟩, ⟨0, 3, 1⟩, ⟨1, 2, 1⟩]]
  terms := [(1, [0, 0, 0]), (-1, [1])]

def nightstream : FqCCS q (2 ^ 3) (2 ^ 3) 4 where
  w := 2
  mats := ![[⟨0, 1, 1⟩, ⟨1, 5, 1⟩, ⟨2, 1, 1⟩],
    [⟨0, 2, 1⟩, ⟨1, 0, 1⟩, ⟨2, 2, 1⟩],
    [⟨0, 3, 1⟩, ⟨1, 1, 1⟩, ⟨2, 6, 1⟩, ⟨3, 7, 1⟩, ⟨4, 0, -1⟩, ⟨4, 4, 1⟩,
      ⟨4, 5, -1⟩, ⟨7, 3, 1⟩, ⟨7, 6, -1⟩, ⟨7, 7, -1⟩],
    [⟨0, 1, 1⟩, ⟨3, 1, 1⟩]]
  terms := [(1, [0, 1]), (-1, [2]), (1, List.replicate 7 3)]

def mixed : FqCCS q (2 ^ 2) (2 ^ 3) 4 where
  w := 1
  mats := ![[⟨0, 1, 1⟩, ⟨1, 0, 1⟩, ⟨2, 4, 1⟩, ⟨3, 3, 1⟩],
    [⟨0, 3, 1⟩, ⟨1, 5, 1⟩, ⟨2, 1, 1⟩, ⟨3, 7, 1⟩],
    [⟨0, 4, 1⟩, ⟨1, 6, 1⟩, ⟨2, 7, 1⟩, ⟨3, 1, 1⟩],
    [⟨0, 2, 1⟩, ⟨1, 1, 16⟩, ⟨2, 4, 5⟩, ⟨3, 5, 1⟩]]
  terms := [(2, [0, 0, 1]), (-3, [0, 1]), (5, [2]), (-1, [3])]

def vector {n m s : ℕ} (name : String) (cs : FqCCS q (2 ^ n) (2 ^ m) s)
    (z : Fin (2 ^ m) → F) (u : Fin n → E) : IO Json := do
  let encoded := encodeC (N := 64) z
  let decoded := List.ofFn (decodeC encoded)
  let roundTrip := decoded == List.ofFn z
  let sat := cs.satC z
  unless sat && roundTrip do throw <| IO.userError s!"{name}: invalid witness"
  let mut rejects := #[]
  for col in List.finRange (2 ^ m) do
    let changed := Function.update z col (z col + 1)
    let accepted := cs.satC changed
    if accepted then throw <| IO.userError s!"{name}: column {col.val} mutation accepted"
    rejects := rejects.push <| Json.mkObj [("column", toJson col.val),
      ("z", felts (List.ofFn changed)), ("sat", toJson accepted),
      ("rows", felts (List.ofFn (cs.rowValC changed)))]
  return .mkObj [("name", toJson name), ("app", appJson cs), ("degree", toJson cs.degree),
    ("z", felts (List.ofFn z)), ("sat", toJson sat), ("rejects", .arr rejects),
    ("encoded", rings (List.ofFn encoded)), ("round_trip", toJson roundTrip),
    ("u", fq2s (List.ofFn u)), ("pub_val", fq2s (List.ofFn (pubValC cs (cs.pubOf z) u))),
    ("priv_ccs", appJson (privCCS cs)), ("ccs_words", toJson ((ccsWords cs).map toString))]

def file : IO Json := do
  let cases ← [vector "bits" (boolCCS 1) ![1, 1] ![⟨2, 3⟩],
    vector "cubic" cubic ![1, -2, -512, -8] ![⟨2, 3⟩, ⟨5, 7⟩],
    vector "nightstream" nightstream ![1, 2, 3, 134, 3, 2, 6, 128] ![⟨2, 3⟩, ⟨5, 7⟩, ⟨11, 13⟩],
    vector "mixed" mixed ![1, 3, 13, 2, -1, 7, 11, -4] ![⟨17, 19⟩, ⟨23, 29⟩]].mapM id
  return .mkObj [("schema", "pgl-vectors/ccs/v1"), ("q", toJson (toString q)),
    ("N", 64), ("nonresidue", toJson nr), ("cases", toJson cases),
    ("theorems", toJson ["ProtogaLattice.Tests.ExecCCS.satCIff",
      "ProtogaLattice.Tests.ExecCCS.encodeDecode", "ProtogaLattice.Tests.ExecCCS.publicStateIsSpec"])]

end CcsVectors

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/ccs"
  let data ← CcsVectors.file
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "ccs.json") (data.pretty ++ "\n")
