import ProtogaLattice.Implementation.Export.Vectors.GoldenVectors
import ProtogaLattice.Implementation.Export.Vectors.LaneFsVectors
import ProtogaLattice.Implementation.Folding.Lane.Computation.Run

/-!
# The Poseidon2 golden vector on DR-030's step on the lane cube

DR-009 (`paper/decisions/DR-009-field-circuits-golden-vector.md`, items 4 to 6) and DR-030
(`paper/decisions/DR-030-hybrid-encoding.md`, unit H3): a run, each step DR-008's Poseidon2
permutation from an input state of 16 elements to its output state, the circuit of
`Export.Golden` with its rows padded to the lanes, folded by DR-030's step (`Implementation.Folding.Lane.Computation.Run`).
`files` renders `vectors/golden/poseidon2/circuit.json` and `setup.json` (`Export.Golden`) and
`vectors/lane_golden/poseidon2/run.json` and `decide_reject.json`; `vectors/README.md` gives each
file's schema.

The sizes are v1's (`Params.v1`: `q = 2^64 − 59`, `N = 64`, `κ = 17`, `b = 2`, `T = 128`,
`L = 64`, DR-008's transcript) with the circuit's own: `256` columns, `s = 2` matrices, degree `7`.
Each of the `255` columns but the constant holds a field value in `41` lanes, packed in column
order (`spanLayoutC` with no spans) on 164 of the witness's `m = 2^8` elements, and the lane cube
`{0,1}^{6+8}` holds the
circuit's `256` rows padded with empty ones. The sum-check has `14` rounds of
`max(2b, 7 + 1) = 8` elements of `E`; the step has `s + 2 = 4` readings, `ℓ₂ = 2` coordinates of
`λ⃗` and `t = 1`. The key and `pgl/pp` are the golden decider key's (`Export.Golden`), under the
golden run's parameter words, which have `m = 2^8`, with the layout's words.

* `run.json`: three honest steps from the starting accumulator (`laneInitAcc`), step `k` on the
  honest assignment (`Poseidon2.honest`) of the state `permute^(k−1) z0`, recorded as
  `vectors/lane_run/` records its runs, and the final check at `3 T (b − 1) = 384`.
* `decide_reject.json`: the run's last state, changed as `vectors/lane_run/decide_reject.json`
  changes its own, each rejected by the final check, with each clause's outcome.

The expected outputs are the specification's: `laneFsVerify_eq_some_iff`,
`toLaneAcc_laneOut_honest`, `laneDecide_iff`, `laneHonestRun_decide`, and
`Poseidon2.circuit_complete` for each step's assignment. The rows are computed from the circuit's
cells and one ring value a column (`LaneLayoutC.rowValC_eq_mulVecRing`).

Like `Implementation.Export.Vectors.Vectors`, this module is untrusted glue. Every output is a value of `laneHonestRun`,
`laneChallenges`, `laneFsCheck` or `laneDecide`. The emitter checks its own glue: every assignment
satisfies the circuit with output state the permutation of its input state and is its witness's
decoding, every step is accepted from the previous step's output with its input and output states
as its public state, the final check accepts the run and rejects every case of
`decide_reject.json` on the clauses it was built to fail, and a failed check writes no file.
-/

-- The files are functions of `()` that run when `run` does. The circuit, the layout and the key
-- are closed constants, computed once when `pgl-lane-golden` starts, which alone imports this
-- module's compiled code.
namespace ProtogaLattice.Export.LaneGolden

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (nr R2 F felts fq2s rings appJson)
open ProtogaLattice.Export.Golden (ellz kap ncB capL seed inputs assignment zOf ccs kh paramWords
  key pp)
open ProtogaLattice.Export.LaneFs (accJson layoutJson challengesJson)
open scoped Matrix

/-- `m = 2^8` ring elements, one a column. -/
def ell1 : ℕ := 8

/-- The readings' points: reading `k < s + 2 = 4` at the bits of `k` in `{0,1}^2` (`binBits`). -/
def bits4 : Fin (2 + 2) ↪ (Fin 2 → Bool) :=
  binBits (by decide)

/-- The coefficient layout `{0,1}^6 ≃ Fin 64`: the 64 coefficients fill the 64 slots. -/
abbrev idx : (Fin 6 → Bool) ≃ Fin (2 ^ 6) :=
  binEquiv 6

/-- The circuit with its `256` rows padded to the `2^14` lanes. -/
def cs : FqCCS q (2 ^ (6 + ell1)) (2 ^ ellz) 2 :=
  ccs.padRows (by decide)

/-- Each field value in `41` lanes: the span layout with every column before `2^8` a field value
in column order and no spans, whose words are `Export.Golden.layWords`. -/
def lay : LaneLayoutC ellz (2 ^ ell1) 64 :=
  spanLayoutC ellz (2 ^ ell1) 64 41 (2 ^ ellz) []

abbrev LAcc := LaneAccC R2 (Fq2 q nr) kap 6 ell1 2 2 1 64

abbrev LStmt := LaneStatement q nr 64 kap 6 ell1 2 2 1 cs.w

abbrev LProof := StackProof q nr 64 6 ell1 kh kh (2 + 2) 1

abbrev Witness := Fin (2 ^ ell1) → R2

/-- DR-008's hashes for the step on the golden circuit, under the golden run's parameter words:
`s = 2` matrices, so `s + 2 = 4` readings, `ℓ₂ = 2` and `t = 1`. -/
def hash : LaneHash q nr 64 kap 6 ell1 2 2 1 :=
  laneHash (r := nr) Duplex.v1 paramWords 64 kap 6 ell1 kh 2 2 1 cs.w

/-- An assignment's fresh witness, the layout's encoding, stored. The run and the checks read it
through `wOf`, so it is encoded once. -/
def witnessArr (za : Array F) : Array R2 :=
  Array.ofFn (lay.encodeLaneC (zOf za))

/-- A stored witness as the step reads it. -/
def wOf (wa : Array R2) : Witness :=
  fun k => wa.getD k.val 0

/-- The run: each step's statement and proof, and the last state. -/
abbrev RunOut :=
  List (LStmt × List UInt8) × LaneRunState q nr 64 kap 6 ell1 2 2 1 (2 ^ ell1)

/-- The run from the starting state on the assignments `zs`, each with its public state and its
encoding, with the decider key's key and `pgl/pp`. -/
def runOf (zs : List (Array F)) (was : List (Array R2)) : RunOut :=
  laneHonestRun hash cs ncB lay idx bits4 key pp laneInitState
    ((zs.zip was).map fun (za, wa) => (cs.pubOf (zOf za), wOf wa))

def decode (bs : List UInt8) : Option LProof :=
  decodeStackProof (q := q) (r := nr) 64 6 ell1 kh kh (2 + 2) 1 bs

def check (st : LStmt) (bs : List UInt8) : Except RejectReason (LAcc × ℕ) :=
  laneFsCheck hash cs ncB capL idx bits4 st bs

def decides (bound : ℕ) (inst : LAcc) (w : Witness) : Bool :=
  laneDecide lay idx bits4 cs key bound inst w

/-- A proof's length in bytes. -/
def proofBytes : ℕ :=
  stackProofLen 64 6 ell1 kh kh (2 + 2) 1

/-! ## Rendering -/

def header (name : String) (theorems : List String) (count : ℕ) : List (String × Json) :=
  [("schema", Json.str s!"pgl-vectors/lane_golden/poseidon2/{name}/v1"),
    ("q", Json.str (toString q)), ("N", toJson N), ("nonresidue", toJson nr),
    ("hash", Json.str "Poseidon2"), ("theorems", Json.arr (theorems.map Json.str).toArray),
    ("count", toJson count)]

/-- One step's record, as `vectors/lane_run/run.json` records a step on a state. -/
def stepJson (stmt : LStmt) (bs : List UInt8) (x : List F) (za : Array F) (wa : Array R2)
    (w : Witness) :
    Except String (Json × LAcc × Witness) := do
  let π ← match decode bs with
    | some π => pure π
    | none => throw "run.json: a proof does not decode"
  let y := Poseidon2.permute Poseidon2.v1 x
  unless List.ofFn stmt.state == x ++ y do
    throw s!"run.json: step {stmt.index}'s public state is not its input and output states"
  let ch := laneChallenges hash stmt π
  match check stmt bs with
  | .error _ => throw s!"run.json: step {stmt.index} is rejected"
  | .ok (out, j) =>
    let w₁ := wOf wa
    let w' := w + ch.c • w₁
    pure (Json.mkObj [("index", toJson stmt.index), ("inputs", felts x), ("outputs", felts y),
      ("acc", accJson stmt.acc), ("acc_digest", felts (Duplex.elemsOfBytes (hash.digest stmt.acc))),
      ("fresh_z", felts (List.ofFn (zOf za))), ("fresh_w", rings (List.ofFn w₁)),
      ("fresh_cm", rings (List.ofFn stmt.fresh)),
      ("proof", Json.str (hex bs)), ("proof_len", toJson bs.length),
      ("challenges", challengesJson ch), ("fresh_values", fq2s (List.ofFn π.v1)),
      ("acc_values", fq2s (List.ofFn π.v0)), ("fresh_claim", rings (List.ofFn π.Y1)),
      ("acc_claim", rings (List.ofFn π.Y0)), ("F", rings (List.ofFn π.F)),
      ("next_acc", accJson out), ("next_w", rings (List.ofFn w')), ("next_index", toJson j)],
      out, w')

/-- The run's record: every step from the starting accumulator, then the last state and the final
check. -/
def runCase (zs : List (Array F)) (was : List (Array R2)) (run : RunOut) :
    Except String Json := do
  unless run.1.length == Golden.steps do
    throw "run.json: the run does not have the golden run's steps"
  unless decides Golden.bound run.2.acc run.2.w do
    throw "run.json: the final check rejects the honest run"
  let mut acc : LAcc := laneInitAcc
  let mut w : Witness := 0
  let mut out : Array Json := #[]
  for ((((stmt, bs), x), za), wa) in ((run.1.zip inputs).zip zs).zip was do
    unless (accJson stmt.acc).compress == (accJson acc).compress && stmt.index == out.size do
      throw s!"run.json: step {out.size} does not start from the previous step's output"
    let (js, acc', w') ← stepJson stmt bs x za wa w
    out := out.push js
    acc := acc'
    w := w'
  unless (accJson acc).compress == (accJson run.2.acc).compress &&
      List.ofFn w == List.ofFn run.2.w && run.2.index == out.size do
    throw "run.json: the steps do not end in laneHonestRun's last state"
  pure (Json.mkObj [("label", Json.str "poseidon2_three_steps"), ("ell0", toJson 6),
    ("ell1", toJson ell1), ("ellz", toJson ellz), ("s", toJson 2), ("deg", toJson ccs.degree),
    ("m", toJson (2 ^ ell1)), ("b", toJson ncB), ("k", toJson kh), ("reads", toJson (2 + 2)),
    ("ell2", toJson 2), ("t", toJson 1), ("kappa", toJson kap), ("L", toJson capL),
    ("params", Json.arr (paramWords.map fun n => Json.str (toString n)).toArray),
    ("app", appJson cs), ("layout", layoutJson lay), ("seed", Json.str (hex seed)),
    ("pp", felts (Duplex.elemsOfBytes pp)), ("steps", Json.arr out),
    ("final_acc", accJson run.2.acc), ("final_w", rings (List.ofFn run.2.w)),
    ("bound", toJson Golden.bound), ("accept", Json.bool true)])

/-! ## Files -/

def runTheorems : List String :=
  ["ProtogaLattice.Exec.laneHonestRun_decide", "ProtogaLattice.Exec.laneHonestStep_complete",
    "ProtogaLattice.Exec.laneDecide_iff", "ProtogaLattice.Exec.toRq_laneRowsC",
    "ProtogaLattice.Exec.laneFsVerify_eq_some_iff",
    "ProtogaLattice.Exec.toLaneAcc_laneOut_honest",
    "ProtogaLattice.Exec.LaneLayoutC.rowValC_eq_mulVecRing",
    "ProtogaLattice.Exec.Poseidon2.circuit_complete"]

def rejectTheorems : List String :=
  ["ProtogaLattice.Exec.laneDecide_iff", "ProtogaLattice.Exec.toRq_laneRowsC"]

/-- Every theorem a lane golden vector file names; `tests/Exec/ExecLane.lean` checks each
exists. -/
def allTheorems : List String := runTheorems ++ rejectTheorems

/-- The final check's three clauses on an accumulator and a witness: the opening, the equation
over the stacked rows (which does not read `cm`) and the norm. -/
def clauses (inst : LAcc) (w : Witness) (bound : ℕ) : Bool × Bool × Bool :=
  (decide (key *ᵥ w = inst.cm),
    decide (∑ c : Fin 2, pow inst.β c * laneRowsC lay idx bits4 cs inst w c = inst.e),
    (List.finRange (2 ^ ell1)).all fun j => decide (RqC.infNorm (w j) ≤ bound))

/-- `decide_reject.json`: the run's last state, changed, with the outcome of each clause of the
final check. -/
def rejectFile (run : RunOut) : Except String String := do
  let acc := run.2.acc
  let w := run.2.w
  let bound := Golden.bound
  let maxNorm := (List.ofFn fun j => RqC.infNorm (w j)).foldl max 0
  let one : R2 := 1
  let cases : List (String × LAcc × Witness × ℕ) :=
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
  let want : List (String × (Bool × Bool × Bool)) :=
    [("w_coefficient", (false, false, true)), ("e_changed", (true, false, true)),
      ("u_changed", (true, false, true)), ("r_changed", (true, false, true)),
      ("Y_changed", (true, false, true)), ("Y_u_changed", (true, false, true)),
      ("lam_changed", (true, false, true)), ("mu0_changed", (true, false, true)),
      ("K_changed", (true, false, true)), ("cm_changed", (false, true, true)),
      ("bound_below_norm", (true, true, false))]
  let checks : List (Task (Except String Json)) :=
    cases.map fun (label, inst, w', bnd) => Task.spawn fun _ => do
      if decides bnd inst w' then throw s!"decide_reject.json {label}: the final check accepts"
      let (op, eq, nm) := clauses inst w' bnd
      unless want.lookup label == some (op, eq, nm) do
        throw s!"decide_reject.json {label}: the clauses that fail are not the expected ones"
      pure (Json.mkObj [("label", Json.str label), ("run", Json.str "poseidon2_three_steps"),
        ("ell0", toJson 6), ("ell1", toJson ell1), ("ellz", toJson ellz), ("m", toJson (2 ^ ell1)),
        ("s", toJson 2), ("reads", toJson (2 + 2)), ("ell2", toJson 2), ("t", toJson 1),
        ("kappa", toJson kap), ("acc", accJson inst), ("w", rings (List.ofFn w')),
        ("bound", toJson bnd), ("accept", Json.bool false), ("opening", Json.bool op),
        ("equation", Json.bool eq), ("norm", Json.bool nm)])
  let rendered ← checks.mapM Task.get
  pure (render (header "decide_reject" rejectTheorems rendered.length) rendered)

/-- The sizes: `m`, a round's message length and a proof's bytes. -/
def sizes : List (String × ℕ) :=
  [("m", 2 ^ ell1), ("k", kh), ("proof", proofBytes)]

/-- Every lane golden vector file, by its path under `vectors/`. The run is computed once. -/
def files (_ : Unit) : Except String (List (String × String)) := do
  let zs := inputs.map assignment
  let was := zs.map witnessArr
  for ((x, za), wa) in (inputs.zip zs).zip was do
    unless ccs.satC (zOf za) do throw "run.json: an honest assignment fails the circuit"
    unless List.ofFn (ccs.inOf (zOf za)) == x &&
        List.ofFn (ccs.outOf (zOf za)) == Poseidon2.permute Poseidon2.v1 x do
      throw "run.json: the output state is not the permutation of the input state"
    unless List.ofFn (pubZC lay cs (cs.pubOf (zOf za)) (wOf wa)) == List.ofFn (zOf za) do
      throw "run.json: a witness does not decode to its assignment"
  unless kh == 8 do throw "run.json: the rounds do not send 8 elements of E"
  let run := runOf zs was
  let rc ← runCase zs was run
  pure [("golden/poseidon2/circuit.json", Golden.circuitFile),
    ("golden/poseidon2/setup.json", Golden.setupFile),
    ("lane_golden/poseidon2/run.json", render (header "run" runTheorems 1) [rc]),
    ("lane_golden/poseidon2/decide_reject.json", ← rejectFile run)]

/-- Write `files` under `root`, the vectors' folder, or report the failed self-check. -/
def run (args : List String) : IO UInt32 := do
  let root : System.FilePath ← match args with
    | [] => pure "../vectors"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: lake exe pgl-lane-golden [ROOT]"
      return 2
  match files () with
  | .error e =>
    IO.eprintln s!"lane golden vectors: {e}"
    return 1
  | .ok fs =>
    for (name, content) in fs do
      let path := root / name
      if let some dir := path.parent then IO.FS.createDirAll dir
      IO.FS.writeFile path content
      IO.println s!"wrote {path}"
    IO.println (", ".intercalate (sizes.map fun (k, v) => s!"{k} {v}"))
    return 0

end ProtogaLattice.Export.LaneGolden
