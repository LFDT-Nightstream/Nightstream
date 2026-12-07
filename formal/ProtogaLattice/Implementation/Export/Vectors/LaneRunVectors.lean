import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors
import ProtogaLattice.Implementation.Folding.Lane.Computation.Run

/-!
# Test vectors for honest runs of DR-030's step on the lane cube and its final check

`files` renders the JSON test vectors of `vectors/lane_run/` over v1's ring (`q = 2^64 − 59`,
`X^64 + 1`) with DR-008's hashes for the step (`Export.LaneFs.hash`) and the parameter words of
`Export.LaneFs.paramWords`, for runs of DR-030's step (`Implementation.Folding.Lane.Computation.Run`). `vectors/README.md` gives
each file's schema.

* `run.json`: honest runs from the starting accumulator (every entry `0`), with a key, `pgl/pp` and
  assignments from SplitMix64 (`inputs`): `bits` for 3 steps, `cube` for 2, and `state` (state width
  `1`) for 3, whose step `k` is on the honest assignment of the state `s_{k−1}` from `z0`. Each step
  records its statement, its fresh assignment and witness (the layout's encoding), its proof's
  bytes, the derived challenges, the values, the stacked claims and `F` it sends, and the next
  state, the verifier's output in generator form. The last state passes the final check with
  `laneHonestRun_decide`'s bound `k · T (b − 1) = 128 k` after `k` steps.
* `decide_reject.json`: the last state of the run on `bits`, changed so that the final check
  (`laneDecide`) rejects, with the outcome of each of its three clauses (the opening, the equation
  over the stacked rows and the norm). The changes include the multipliers `λ⃗`, `μ_0` and `K`,
  which enter the equation only through `G`. Each clause is the only one that fails in some case.
  `Y_u_changed` changes only the claim's second coordinate, so only the second stacked row, which
  `β` weighs, is nonzero.

The expected outputs are the specification's. `laneFsVerify_eq_some_iff` and
`toLaneAcc_laneOut_honest`: each step's verifier accepts exactly when the spec's front end does,
and its output read over `R_q` is the spec's `laneStepOut`. `laneDecide_iff`: the final check
accepts exactly the accumulators in DR-030's `LaneAccRel` with that bound.
`laneHonestRun_decide`: every honest step is accepted and the last state passes the final check.

Like `Implementation.Export.Vectors.Vectors`, this module is untrusted glue. Every output is a value of `laneHonestRun`,
`laneChallenges`, `laneFsCheck` or `laneDecide`. It checks its own glue: every assignment
satisfies its application and is its witness's decoding, every step is accepted with the next
state's accumulator, the run on `state` has the public states of its step's chain from `z0`, the
final check accepts every honest run and rejects every case of `decide_reject.json` with the
clauses it was built to fail, and a failed check writes no file.
-/

namespace ProtogaLattice.Export.LaneRun

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (nr R2 F felts rings stateValues ncB kap capL appJson)
open ProtogaLattice.Export.LaneFs (App bitsApp cubeApp stateApp holds decodes kh bits5 idx LAcc
  LStmt Witness accJson layoutJson challengesJson decode paramWords)
open ProtogaLattice.Export.Run (StateRun)
open scoped Matrix

/-- The inputs of a run on `a`: the step's hashes, the commitment key, the public parameters'
digest and the fresh assignments. -/
structure Inputs (a : App) where
  hash : LaneHash q nr 64 kap 6 a.ℓ₁ 3 3 1
  key : Matrix (Fin kap) (Fin (2 ^ a.ℓ₁)) R2
  pp : List UInt8
  zs : List (Fin (2 ^ a.ℓz) → F)

/-- A run of `steps` steps with a key, `pgl/pp` and assignments from SplitMix64 at `seed`. -/
def inputs (a : App) (steps : ℕ) (seed : UInt64) : Inputs a :=
  let (keyRows, pp, zs) := runGen seed do
    let keyRows ← (List.range kap).mapM fun _ => uniforms (2 ^ a.ℓ₁)
    let pp ← uniform
    let zs ← (List.range steps).mapM fun _ => a.draw
    pure (keyRows, pp, zs)
  ⟨LaneFs.hash a, fun i j => (keyRows.getD i.val []).getD j.val 0,
    Duplex.bytesOfElems ((List.ofFn pp.coeff).take 4), zs.map fun z i => (1 :: z).getD i.val 0⟩

/-- A state run's inputs: step `k`'s assignment the honest one of `s_{k−1}`, with a key and
`pgl/pp` from SplitMix64 at the run's seed. -/
def stateInputs (c : StateRun) : Inputs stateApp :=
  { inputs stateApp 0 c.seed with
    zs := (c.states.take c.n).map fun x i => (1 :: stateValues x).getD i.val 0 }

/-- Each step's public state and fresh witness: the assignment's public columns and the layout's
encoding of the assignment. -/
def stepInputs {a : App} (x : Inputs a) : List ((Fin (a.cs.w + a.cs.w) → F) × Witness a) :=
  x.zs.map fun z => (a.cs.pubOf z, withTab (a.lay.encodeLaneC z) id)

/-- A run: each step's statement and proof, and the last state. -/
abbrev RunOut (a : App) :=
  List (LStmt a × List UInt8) × LaneRunState q nr 64 kap 6 a.ℓ₁ 3 3 1 (2 ^ a.ℓ₁)

/-- The run of these inputs. -/
def runOf {a : App} (x : Inputs a) : RunOut a :=
  laneHonestRun x.hash a.cs ncB a.lay idx bits5 x.key x.pp laneInitState (stepInputs x)

/-- The step's verifier with its reason, on these inputs' hashes. -/
def checkWith {a : App} (x : Inputs a) (st : LStmt a) (bs : List UInt8) :
    Except RejectReason (LAcc a × ℕ) :=
  laneFsCheck x.hash a.cs ncB capL idx bits5 st bs

/-! ## Rendering -/

/-- One step's record, from its statement, its proof's bytes, its fresh assignment `z` and the
accumulator witness `w` before it; with the values `v_1`, `v_0`, the claims `Ŷ_1`, `Ŷ_0` and `F` of
the proof, and the next accumulator (the verifier's output), witness `w + c w₁` and fold index. At
a state width above `0` it also records the input and output states, `inputs` and `outputs`. -/
def stepJson {a : App} (x : Inputs a) (stmt : LStmt a) (bs : List UInt8)
    (z : Fin (2 ^ a.ℓz) → F) (w : Witness a) : Except String (Json × LAcc a × Witness a) := do
  unless holds a z do
    throw s!"run.json: step {stmt.index}'s assignment does not satisfy the application"
  let w₁ := withTab (a.lay.encodeLaneC z) id
  unless decodes a z w₁ do
    throw s!"run.json: step {stmt.index}'s witness does not decode to its assignment"
  let π ← match decode a bs with
    | some π => pure π
    | none => throw "run.json: a proof does not decode"
  let ch := laneChallenges x.hash stmt π
  match checkWith x stmt bs with
  | .error _ => throw s!"run.json: step {stmt.index} is rejected"
  | .ok (out, j) =>
    let w' := w + ch.c • w₁
    let states : List (String × Json) := if a.cs.w = 0 then [] else
      [("inputs", felts (List.ofFn fun i => stmt.state (Fin.castAdd a.cs.w i))),
        ("outputs", felts (List.ofFn fun i => stmt.state (Fin.natAdd a.cs.w i)))]
    pure (Json.mkObj ([("index", toJson stmt.index), ("acc", accJson stmt.acc),
      ("acc_digest", felts (Duplex.elemsOfBytes (x.hash.digest stmt.acc))),
      ("fresh_z", felts (List.ofFn z)), ("fresh_w", rings (List.ofFn w₁)),
      ("fresh_cm", rings (List.ofFn stmt.fresh)),
      ("proof", Json.str (hex bs)), ("proof_len", toJson bs.length),
      ("challenges", challengesJson ch), ("fresh_values", Fs.fq2s (List.ofFn π.v1)),
      ("acc_values", Fs.fq2s (List.ofFn π.v0)), ("fresh_claim", rings (List.ofFn π.Y1)),
      ("acc_claim", rings (List.ofFn π.Y0)), ("F", rings (List.ofFn π.F)),
      ("next_acc", accJson out), ("next_w", rings (List.ofFn w')), ("next_index", toJson j)] ++
      states), out, w')

/-- The records of a run's steps. Each step's input accumulator is the previous step's output,
from `laneInitAcc` with witness `0`, and the last output and witness are the run's last state. -/
def stepsJson {a : App} (x : Inputs a) (run : RunOut a) : Except String (List Json) := do
  let mut acc : LAcc a := laneInitAcc
  let mut w : Witness a := 0
  let mut out : Array Json := #[]
  for ((stmt, bs), z) in run.1.zip x.zs do
    unless (accJson stmt.acc).compress == (accJson acc).compress && stmt.index == out.size do
      throw s!"run.json: step {out.size} does not start from the previous step's output"
    let (js, acc', w') ← stepJson x stmt bs z w
    out := out.push js
    acc := acc'
    w := w'
  unless (accJson acc).compress == (accJson run.2.acc).compress &&
      List.ofFn w == List.ofFn run.2.w && run.2.index == out.size do
    throw "run.json: the steps do not end in laneHonestRun's last state"
  pure out.toList

def decides {a : App} (x : Inputs a) (bound : ℕ) (inst : LAcc a) (w : Witness a) : Bool :=
  laneDecide a.lay idx bits5 a.cs x.key bound inst w

def keyJson {a : App} (x : Inputs a) : Json :=
  Json.arr (List.ofFn fun i : Fin kap => rings (List.ofFn (x.key i))).toArray

/-- A run's record: the sizes, the application and its layout, the key, `pp`, the steps, the last
state and the final check's bound and decision, after checking that the final check accepts it. -/
def runCase (label : String) {a : App} (x : Inputs a) (run : RunOut a) : Except String Json := do
  let bound := x.zs.length * Params.v1.T * (ncB - 1)
  unless decides x bound run.2.acc run.2.w do
    throw s!"run.json {label}: the final check rejects the honest run"
  let steps ← stepsJson x run
  pure (Json.mkObj [("label", Json.str label), ("app_name", Json.str a.name), ("ell0", toJson 6),
    ("ell1", toJson a.ℓ₁), ("ellz", toJson a.ℓz), ("s", toJson 3), ("deg", toJson a.cs.degree),
    ("m", toJson (2 ^ a.ℓ₁)), ("b", toJson ncB), ("k", toJson (kh a)), ("reads", toJson (3 + 2)),
    ("ell2", toJson 3), ("t", toJson 1), ("kappa", toJson kap), ("L", toJson capL),
    ("params", Json.arr ((paramWords a).map fun n => Json.str (toString n)).toArray),
    ("app", appJson a.cs), ("layout", layoutJson a.lay), ("key", keyJson x),
    ("pp", felts (Duplex.elemsOfBytes x.pp)), ("steps", Json.arr steps.toArray),
    ("final_acc", accJson run.2.acc), ("final_w", rings (List.ofFn run.2.w)),
    ("bound", toJson bound), ("accept", Json.bool true)])

/-- A state run's record, after checking that step `k`'s public state is `(s_{k−1}, s_k)`. -/
def stateCase (c : StateRun) : Except String Json := do
  let x := stateInputs c
  let run := runOf x
  let st := c.states
  unless run.1.map (fun p => List.ofFn p.1.state) ==
      (List.range c.n).map fun k => [st.getD k 0, st.getD (k + 1) 0] do
    throw s!"run.json {c.label}: a step's public state is not the chain's"
  runCase c.label x run

/-! ## Files -/

def runTheorems : List String :=
  ["ProtogaLattice.Exec.laneHonestRun_decide", "ProtogaLattice.Exec.laneHonestStep_complete",
    "ProtogaLattice.Exec.freshRelLane_of_honest", "ProtogaLattice.Exec.laneDecide_iff",
    "ProtogaLattice.Exec.toRq_laneRowsC", "ProtogaLattice.Exec.laneFsVerify_eq_some_iff",
    "ProtogaLattice.Exec.toLaneAcc_laneOut_honest",
    "ProtogaLattice.Protocols.lane_step_complete", "ProtogaLattice.Params.v1_words"]

def rejectTheorems : List String :=
  ["ProtogaLattice.Exec.laneDecide_iff", "ProtogaLattice.Exec.laneInitAcc_valid"]

/-- Every theorem a lane run vector file names; `tests/Exec/ExecLaneRun.lean` checks each
exists. -/
def allTheorems : List String := runTheorems ++ rejectTheorems

def header (name : String) (theorems : List String) (count : ℕ) : List (String × Json) :=
  [("schema", Json.str s!"pgl-vectors/lane_run/{name}/v1"), ("q", Json.str (toString q)),
    ("N", toJson N), ("nonresidue", toJson nr), ("hash", Json.str "Poseidon2"),
    ("theorems", Json.arr (theorems.map Json.str).toArray), ("count", toJson count)]

/-- The final check's three clauses on an accumulator and a witness: the opening, the equation
over the stacked rows (which does not read `cm`) and the norm. -/
def clauses {a : App} (x : Inputs a) (inst : LAcc a) (w : Witness a) (bound : ℕ) :
    Bool × Bool × Bool :=
  (decide (x.key *ᵥ w = inst.cm),
    decide (∑ c : Fin 2, pow inst.β c * laneRowsC a.lay idx bits5 a.cs inst w c = inst.e),
    (List.finRange (2 ^ a.ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound))

/-- `decide_reject.json`: the last state of the run `run` of `x`, changed. -/
def rejectFile (x : Inputs bitsApp) (run : RunOut bitsApp) : Except String String := do
  let acc := run.2.acc
  let w := run.2.w
  let bound := x.zs.length * Params.v1.T * (ncB - 1)
  let maxNorm := (List.ofFn fun j => RqC.infNorm (w j)).foldl max 0
  let one : R2 := 1
  let cases : List (String × LAcc bitsApp × Witness bitsApp × ℕ) :=
    [("w_coefficient", acc, Function.update w 0 (w 0 + one), bound),
      ("e_changed", { acc with e := acc.e + 1 }, w, bound),
      ("u_changed", { acc with u := acc.u + 1 }, w, bound),
      ("r_changed", { acc with r := fun j => acc.r j + 1 }, w, bound),
      ("Y_changed", { acc with Y := fun i => if i.val = 0 then acc.Y i + one else acc.Y i }, w,
        bound),
      ("Y_u_changed", { acc with Y := fun i => if i.val = 1 then acc.Y i + one else acc.Y i }, w,
        bound),
      ("lam_changed", { acc with lam := fun j => acc.lam j + 1 }, w, bound),
      ("mu0_changed", { acc with μ0 := acc.μ0 + 1 }, w, bound),
      ("K_changed", { acc with K := fun l t => acc.K l t + 1 }, w, bound),
      ("cm_changed", { acc with cm := fun i => if i.val = 0 then acc.cm i + one else acc.cm i },
        w, bound),
      ("bound_below_norm", acc, w, maxNorm - 1)]
  let alone : List (String × (Bool × Bool × Bool)) :=
    [("e_changed", (true, false, true)), ("u_changed", (true, false, true)),
      ("r_changed", (true, false, true)), ("Y_changed", (true, false, true)),
      ("Y_u_changed", (true, false, true)), ("lam_changed", (true, false, true)),
      ("mu0_changed", (true, false, true)), ("K_changed", (true, false, true)),
      ("cm_changed", (false, true, true)), ("bound_below_norm", (true, true, false))]
  let rendered ← cases.mapM fun (label, inst, w', bnd) => do
    if decides x bnd inst w' then throw s!"decide_reject.json {label}: the final check accepts"
    let (op, eq, nm) := clauses x inst w' bnd
    if let some want := alone.lookup label then
      if (op, eq, nm) != want then
        throw s!"decide_reject.json {label}: another clause fails too"
    pure (Json.mkObj [("label", Json.str label), ("run", Json.str "bits_three_steps"),
      ("app_name", Json.str bitsApp.name), ("ell0", toJson 6), ("ell1", toJson bitsApp.ℓ₁),
      ("ellz", toJson bitsApp.ℓz), ("m", toJson (2 ^ bitsApp.ℓ₁)), ("s", toJson 3),
      ("reads", toJson (3 + 2)), ("ell2", toJson 3), ("t", toJson 1), ("kappa", toJson kap),
      ("app", appJson bitsApp.cs), ("layout", layoutJson bitsApp.lay), ("key", keyJson x),
      ("acc", accJson inst), ("w", rings (List.ofFn w')), ("bound", toJson bnd),
      ("accept", Json.bool false), ("opening", Json.bool op), ("equation", Json.bool eq),
      ("norm", Json.bool nm)])
  pure (render (header "decide_reject" rejectTheorems rendered.length) rendered)

/-- Every lane run vector file, by name. Each run is computed once; `decide_reject.json` reuses the
first. -/
def files (_ : Unit) : Except String (List (String × String)) := do
  let x₁ := inputs bitsApp 3 53
  let run₁ := runOf x₁
  let x₂ := inputs cubeApp 2 51
  let c₁ ← runCase "bits_three_steps" x₁ run₁
  let c₂ ← runCase "cube_two_steps" x₂ (runOf x₂)
  let c₃ ← stateCase ⟨"state_three_steps", 52, 3⟩
  let runs := [c₁, c₃, c₂]
  pure [("run.json", render (header "run" runTheorems runs.length) runs),
    ("decide_reject.json", ← rejectFile x₁ run₁)]

/-- Write `files` into `dir`, or report the failed self-check. -/
def run (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/lane_run"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: lake exe pgl-lane-run-vectors [DIR]"
      return 2
  match files () with
  | .error e =>
    IO.eprintln s!"lane run vectors: {e}"
    return 1
  | .ok fs =>
    IO.FS.createDirAll dir
    for (name, content) in fs do
      IO.FS.writeFile (dir / name) content
      IO.println s!"wrote {dir / name}"
    return 0

end ProtogaLattice.Export.LaneRun
