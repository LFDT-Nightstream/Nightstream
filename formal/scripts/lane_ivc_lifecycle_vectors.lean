import ProtogaLattice.Proofs.IVC.LifecycleBoundary
import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp
import ProtogaLattice.Implementation.Export.Vectors.Vectors
import VCVio.Algorithms.Sha2
import Lean.Data.Json

/-!
# Lifecycle boundary, state hashes and the reference chain of the one-slot lane IVC

Run from `formal/`. Reads `../vectors/ivc/ivc_v1.json` and both lane packages, and writes
`../vectors/lane_ivc_lifecycle/lifecycle.json`.

* `state_hash_cases`: `LaneIVC.stateHashOfDigest` under v1's and the rank-16 parameter words.
  `LaneIvcLifecycleBoundary` proves it is `LaneIVC.stateHash` at both.
* `ivc_v1_chain_check`: `Circuit.chainF` on each of the 64 steps of `ivc_v1.json`'s states.
* `boundary_cases`: `Kind14Verifier.noFile` with no proof and `LaneIVC.presentReject` with one.

It fails if a package's `h_in` or `x`, `ivc_v1.json`'s `more_steps_rehashed` words or a state of
its chain differs from the Lean value, or if a changed input leaves a state hash unchanged.
-/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC

namespace LaneIvcLifecycleVectors

abbrev Q : ℕ := Params.v1Modulus

abbrev F : Type := Fin Q

def cap : ℕ := 64

/-- The elements of `acc/digest(U_64)` in Rust's final proof of `vectors/ivc/ivc_v1.json`
(`final_sha256`), at elements 5 to 1982 of the file. `more_steps_rehashed` binds them. -/
def runDigest : List F :=
  [3051494671929591386, 171790877061959937, 11312605857691291418, 5990353251232221134]

def word (x : F) : Json := Json.str (toString x.val)

def wordsJson (xs : List F) : Json := Json.arr (xs.map word).toArray

def natsJson (xs : List ℕ) : Json := Json.arr (xs.map fun n => Json.str (toString n)).toArray

def natOf : Json → Except String ℕ
  | .str s =>
    match s.toNat? with
    | some n => pure n
    | none => throw s!"not a decimal word: {s}"
  | j => j.getNat?

def fourOf (j : Json) : Except String (List F) := do
  let entries ← j.getArr?
  let ns ← entries.toList.mapM natOf
  unless ns.length == 4 && ns.all (· < Q) do
    throw "expected four canonical field elements"
  return ns.map (Fin.ofNat Q)

def four (xs : List F) : Fin 4 → F := fun j => xs.getD j.val 0

structure Profile where
  name : String
  params : List ℕ
  package : String

def v1Profile : Profile := ⟨"v1", Params.v1.words, "lane_package/fprime_v1.json"⟩

def key28Profile : Profile :=
  ⟨"key28", Params.v2Key28.words, "lane_package_key28/fprime_key28.json"⟩

structure Input where
  pp : List F
  n : ℕ
  z0 : List F
  zn : List F
  digest : List F

def stateHash (p : Profile) (x : Input) : List F :=
  List.ofFn (LaneIVC.stateHashOfDigest (q := Q) Duplex.v1 p.params 4 4 (four x.pp) x.n (four x.z0)
    (four x.zn) x.digest)

def stateTag (p : Profile) : F × F :=
  Duplex.tag (q := Q) StackIVC.ivcDomainLabel p.params (StackIVC.statePattern 4 4)

def profileJson (p : Profile) : Json :=
  .mkObj [("name", Json.str p.name), ("params", natsJson p.params),
    ("package", Json.str p.package), ("tag", wordsJson [(stateTag p).1, (stateTag p).2])]

def caseJson (name : String) (p : Profile) (x : Input) (extra : List (String × Json) := []) :
    Json :=
  .mkObj ([("name", Json.str name), ("profile", Json.str p.name), ("pp", wordsJson x.pp),
    ("n", toJson x.n), ("z0", wordsJson x.z0), ("zn", wordsJson x.zn),
    ("acc_digest", wordsJson x.digest), ("hash", wordsJson (stateHash p x))] ++ extra)

structure Golden where
  key : List F
  digest : List F
  z0 : List F
  z1 : List F
  hIn : List F
  x : List F

def goldenOf (j : Json) : Except String Golden := do
  let g ← j.getObjVal? "golden"
  let key ← fourOf (← g.getObjVal? "key")
  let u0 ← g.getObjVal? "u0"
  let digest ← fourOf (← u0.getObjVal? "digest")
  let z0 ← fourOf (← g.getObjVal? "z0")
  let z1 ← fourOf (← g.getObjVal? "z1")
  let hIn ← fourOf (← g.getObjVal? "h_in")
  let x ← fourOf (← g.getObjVal? "x")
  return ⟨key, digest, z0, z1, hIn, x⟩

def readJson (path : System.FilePath) : IO Json := do
  IO.ofExcept <| Json.parse (← IO.FS.readFile path)

def statesOf (j : Json) : Except String (List (List F)) := do
  let states ← (← j.getObjVal? "states").getArr?
  states.toList.mapM fourOf

def rehashOf (j : Json) : Except String (List F) := do
  let cases ← (← j.getObjVal? "cases").getArr?
  for c in cases do
    if (← (← c.getObjVal? "name").getStr?) == "more_steps_rehashed" then
      unless (← c.getObjValAs? Nat "n") == cap + 1 do
        throw "more_steps_rehashed is not one step past the cap"
      let edits ← (← c.getObjVal? "proof").getArr?
      let some edit := edits[0]? | throw "more_steps_rehashed has no edit"
      let set ← edit.getObjVal? "set"
      return (← fourOf (← set.getObjVal? "words"))
  throw "ivc_v1.json has no more_steps_rehashed case"

def chainHolds (states : List (List F)) : Bool :=
  (states.zip states.tail).all fun (a, b) => List.ofFn (Circuit.chainF (four a)) == b

def bump (xs : List F) (i : ℕ) : List F :=
  xs.set i (xs.getD i 0 + 1)

def changes (x : Input) : List (String × Input) :=
  [("pp[0]", { x with pp := bump x.pp 0 }), ("pp[3]", { x with pp := bump x.pp 3 }),
    ("n", { x with n := x.n - 1 }),
    ("z0[0]", { x with z0 := bump x.z0 0 }), ("z0[3]", { x with z0 := bump x.z0 3 }),
    ("zn[0]", { x with zn := bump x.zn 0 }), ("zn[3]", { x with zn := bump x.zn 3 }),
    ("acc_digest[0]", { x with digest := bump x.digest 0 }),
    ("acc_digest[3]", { x with digest := bump x.digest 3 })]

def absentCase (name : String) (n : ℕ) (z0 zn : List F) : Json :=
  let head := [("name", Json.str name), ("n", toJson n), ("z0", wordsJson z0),
    ("zn", wordsJson zn), ("proof", Json.str "none")]
  match Kind14Verifier.noFile 4 n.toUInt32 z0 zn with
  | some () => .mkObj (head ++ [("result", Json.str "accept")])
  | none => .mkObj (head ++ [("result", Json.str "reject"), ("reason", Json.str "steps")])

def presentCase (name : String) (n : ℕ) (z0 zn : List F) : Except String Json := do
  let head := [("name", Json.str name), ("n", toJson n), ("z0", wordsJson z0),
    ("zn", wordsJson zn), ("proof", Json.str "some")]
  match LaneIVC.presentReject cap n with
  | none => return .mkObj (head ++ [("result", Json.str "checks")])
  | some .steps =>
    return .mkObj (head ++ [("result", Json.str "reject"), ("reason", Json.str "steps")])
  | some (.step .indexAtCap) =>
    return .mkObj (head ++ [("result", Json.str "reject"),
      ("reason", Json.str "step/index_at_cap"), ("output_state", Json.str "rehashed")])
  | some _ => throw "presentReject gave a reason outside the boundary"

def theorems : List String :=
  ["ProtogaLattice.Tests.ExecLaneIvcLifecycle.laneIvcLifecycleBoundary",
    "ProtogaLattice.Exec.IVC.LaneIVC.zero_step_accepts_iff",
    "ProtogaLattice.Exec.IVC.LaneIVC.absent_rejects_steps",
    "ProtogaLattice.Exec.IVC.LaneIVC.step_cap_rejects",
    "ProtogaLattice.Exec.IVC.LaneIVC.presentReject_sound",
    "ProtogaLattice.Exec.IVC.Kind14Verifier.zero_step_accepts_iff",
    "ProtogaLattice.Exec.IVC.Kind14Verifier.step_cap_rejects",
    "ProtogaLattice.Exec.IVC.stateHash_v1_eq",
    "ProtogaLattice.Exec.IVC.stateHash_v1_ofDigest",
    "ProtogaLattice.Exec.IVC.stateHash_key28_eq",
    "ProtogaLattice.Exec.IVC.stateHash_key28_ofDigest"]

def stepCounts : List ℕ := [0, 1, 2, cap - 1, cap, cap + 1]

def file : IO Json := do
  let ivcPath : System.FilePath := "../vectors/ivc/ivc_v1.json"
  let ivc ← readJson ivcPath
  let source := Export.hex (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile ivcPath)).toList
  let states ← IO.ofExcept (statesOf ivc)
  let rehash ← IO.ofExcept (rehashOf ivc)
  let steps ← IO.ofExcept (ivc.getObjValAs? Nat "steps")
  let finalSha ← IO.ofExcept ((ivc.getObjVal? "final_sha256").bind Json.getStr?)
  let finalBytes ← IO.ofExcept (ivc.getObjValAs? Nat "final_bytes")
  let root : System.FilePath := "../vectors"
  let g1 ← IO.ofExcept (goldenOf (← readJson (root / v1Profile.package)))
  let g28 ← IO.ofExcept (goldenOf (← readJson (root / key28Profile.package)))
  unless steps == cap && states.length == cap + 1 do
    throw <| IO.userError "ivc_v1.json is not a run of 64 steps with its 65 states"
  let state := fun (i : ℕ) => states.getD i []
  unless state 0 == g1.z0 && state 1 == g1.z1 && state 0 == g28.z0 && state 1 == g28.z1 do
    throw <| IO.userError "the run does not start at the packages' reference states"
  unless chainHolds states do
    throw <| IO.userError "a state of ivc_v1.json is not chainF of the one before"
  let v1Input := fun (n : ℕ) =>
    (⟨g1.key, n, state 0, state (min n cap), if n ≤ 2 then g1.digest else runDigest⟩ : Input)
  let key28Input := fun (n : ℕ) => (⟨g28.key, n, state 0, state (min n cap), g28.digest⟩ : Input)
  unless stateHash v1Profile (v1Input 0) == g1.hIn && stateHash v1Profile (v1Input 1) == g1.x do
    throw <| IO.userError "v1's state hashes differ from the lane package's h_in and x"
  unless stateHash key28Profile (key28Input 0) == g28.hIn &&
      stateHash key28Profile (key28Input 1) == g28.x do
    throw <| IO.userError "the rank-16 state hashes differ from the lane package's h_in and x"
  unless stateHash v1Profile (v1Input (cap + 1)) == rehash do
    throw <| IO.userError "the state hash one step past the cap differs from more_steps_rehashed"
  let anchor := fun (p : Profile) (n : ℕ) =>
    if n == 0 then [("anchor", Json.str (p.package ++ "#golden.h_in"))]
    else if n == 1 then [("anchor", Json.str (p.package ++ "#golden.x"))]
    else if n == cap && p.name == v1Profile.name then
      [("anchor", Json.str "ivc/final_v1.bin#output_state")]
    else if n == cap + 1 && p.name == v1Profile.name then
      [("anchor", Json.str "ivc/ivc_v1.json#more_steps_rehashed")]
    else []
  let sweep :=
    stepCounts.map (fun n => caseJson s!"v1/n{n}" v1Profile (v1Input n) (anchor v1Profile n)) ++
    stepCounts.map fun n =>
      caseJson s!"key28/n{n}" key28Profile (key28Input n) (anchor key28Profile n)
  let base := v1Input cap
  let changed := changes base
  unless changed.all (fun c => stateHash v1Profile c.2 != stateHash v1Profile base) do
    throw <| IO.userError "a changed input leaves the state hash unchanged"
  unless stateHash key28Profile base != stateHash v1Profile base do
    throw <| IO.userError "the parameter words leave the state hash unchanged"
  let sensitivity := changed.map (fun c => caseJson s!"v1/n{cap}/{c.1}" v1Profile c.2
    [("base", Json.str s!"v1/n{cap}"), ("changed", Json.str c.1)]) ++
    [caseJson s!"key28/n{cap}/params" key28Profile base
      [("base", Json.str s!"v1/n{cap}"), ("changed", Json.str "params")]]
  let other := bump (state 0) 0
  let present ← IO.ofExcept <| [presentCase "zero_steps_with_proof" 0 (state 0) (state 0),
    presentCase "cap_reached" cap (state 0) (state cap),
    presentCase "step_cap" (cap + 1) (state 0) (state cap)].mapM id
  let boundary := [absentCase "zero_steps" 0 (state 0) (state 0),
    absentCase "zero_steps_moved" 0 (state 0) other,
    absentCase "one_step_no_proof" 1 (state 0) (state 1)] ++ present
  return .mkObj [("schema", Json.str "pgl-vectors/lane_ivc_lifecycle/v1"),
    ("q", Json.str (toString Q)), ("cap", toJson cap),
    ("domain", Json.str StackIVC.ivcDomainLabel),
    ("profiles", Json.arr #[profileJson v1Profile, profileJson key28Profile]),
    ("state_hash_cases", Json.arr (sweep ++ sensitivity).toArray),
    ("ivc_v1_chain_check", .mkObj [("source", Json.str "ivc/ivc_v1.json"),
      ("source_sha256", Json.str source), ("steps", toJson steps),
      ("states", toJson states.length), ("first", wordsJson (state 0)),
      ("last", wordsJson (state cap)), ("chain", toJson (chainHolds states)),
      ("final_sha256", Json.str finalSha), ("final_bytes", toJson finalBytes),
      ("acc_digest", wordsJson runDigest)]),
    ("boundary_cases", Json.arr boundary.toArray),
    ("theorems", toJson theorems)]

end LaneIvcLifecycleVectors

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/lane_ivc_lifecycle"
  let data ← LaneIvcLifecycleVectors.file
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "lifecycle.json") (data.pretty ++ "\n")
