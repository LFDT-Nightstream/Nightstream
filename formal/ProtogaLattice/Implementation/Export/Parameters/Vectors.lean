import ProtogaLattice.Spec.Parameters.Binding
import ProtogaLattice.Proofs.Folding.Lane.Count
import Lean.Data.Json

/-!
# v1's parameters as data, for the Python checks

`files` renders `vectors/params/v1.json`: the numbers of `Params.v1` that the decision records
and `paper/checks/v1_security.py` use, computed by the Lean definitions that the targets pin. The
Python script derives the same numbers from DR-012's 120-bit target on its own and asserts that
they equal this file's, so a change to the profile in Lean that the script does not follow fails
paper CI. v1's step is DR-030's on the lane cube.

* `words`: DR-007's parameter words (`Params.words`, `V1Words`).
* `msis`: the MSIS instances `(κ, m, N, q, β)` of the fold's extraction and of a run's chain
  (`Params.msis`, `V1MSIS`); every node of a run's extraction is within the chain's
  (`V1LaneFoldChain`).
* `knowledge_errors`: AFK22's `Er(k; N)` for v1's step on the lane cube, as an exact fraction
  (`RoK.knowledgeError` on `Params.laneRoundList`, `V1LaneKnowledgeErrors`), and the step's tree
  size.
* `binding`: the binding route's `ε_bind` at v1's shape, `laneUnits` units and `ℓ₂` for `λ⃗`, its
  threshold and its search cap (`Spec.Parameters.Binding`, `V1LaneBindArithmetic`).
* `sizes`: the step's proof in bytes and the accumulator in elements of `F_q`
  (`Params.laneProofBits`, `Params.laneAccElems`, `V1LaneSizes`).

Like the other emitters, this module is untrusted glue: it formats values of those definitions.
`lake env lean --run scripts/params_vectors.lean` writes the file.
-/

namespace ProtogaLattice.Export.ParamsVectors

open Lean ProtogaLattice.Params ProtogaLattice.RoK ProtogaLattice.Protocols

/-- A rational as the string `num/den`. -/
def frac (x : ℚ) : Json :=
  Json.str s!"{x.num}/{x.den}"

def nat (n : ℕ) : Json :=
  Json.str (toString n)

def instJson (i : MSISInstance) : Json :=
  Json.mkObj [("kappa", nat i.κ), ("m", nat i.m), ("N", nat i.N), ("q", nat i.q), ("beta", nat i.β)]

/-- The units of v1's front end on the lane cube (`Protocols.laneUnits_v1`) and `ℓ₂` for `λ⃗`
(`Protocols.lane_count`). -/
def v1Units : ℕ := laneUnits v1.logN v1.logM v1.bNC v1.degCCS + v1.stackLam

def v1File : String :=
  (Json.mkObj [
    ("schema", Json.str "pgl-vectors/params/v1/v4"),
    ("words", Json.arr (v1.words.map nat).toArray),
    ("msis", Json.mkObj [("fold", instJson (v1.msis .fold)), ("chain", instJson (v1.msis .chain))]),
    ("knowledge_errors", Json.mkObj [
      ("step", frac (knowledgeError (v1.laneRoundList v1.logM))),
      ("step_tree_size", nat (treeSize (v1.laneRoundList v1.logM)))]),
    ("binding", Json.mkObj [("error", frac (v1.bindStepError v1Units)),
      ("threshold", frac (v1BindThreshold v1Units)), ("cap", nat v1BindCap)]),
    ("sizes", Json.mkObj [("proof_bytes", nat (v1.laneProofBits / 8)),
      ("acc_elems", nat v1.laneAccElems)])]).pretty ++ "\n"

/-- Every params file, by name. -/
def files : List (String × String) :=
  [("v1.json", v1File)]

/-- Write `files` into `dir`. -/
def run (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/params"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: lake env lean --run scripts/params_vectors.lean [DIR]"
      return 2
  IO.FS.createDirAll dir
  for (name, content) in files do
    IO.FS.writeFile (dir / name) content
    IO.println s!"wrote {dir / name}"
  return 0

end ProtogaLattice.Export.ParamsVectors
