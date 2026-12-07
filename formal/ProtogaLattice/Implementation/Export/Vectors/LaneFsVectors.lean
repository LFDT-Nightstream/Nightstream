
import ProtogaLattice.Implementation.Export.Vectors.Common
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactDigest

/-!
# Test vectors for DR-030's step on the lane cube

`files` renders the JSON test vectors of `vectors/lane_fs/` over v1's ring (`q = 2^64 − 59`,
`X^64 + 1`), with DR-008's hashes (`laneHash`) and `E = F_q[u]/(u^2 − 2)`, for DR-030's step
(`Implementation.Folding.Lane.Computation.Step`): the merged sum-check on the lane cube `{0,1}^{6+ℓ₁}`, every round of
`max(2b, deg + 1)` elements of `E`, then each instance's `s + 2 = 5` values, `λ⃗`, one stacked claim
per instance, and DR-001's fold at `d = 1` on the `2` stacked rows with `t = 1`.

The applications (`App`) have `2^{6+ℓ₁}` rows, one a lane of `2^{ℓ₁}` ring elements, and a layout:
`bits` and `deg5` put each of their `127` bits on its own lane (`bitLayoutC 6 1`); `cube` and `state`
put each field value in `41` lanes, packed in column order (`spanLayoutC 2 4 64 41 4` with no
spans), with the rows of
`Export.Fs`' `cubeCCS` and `stateCCS` padded (`FqCCS.padRows`). A fresh witness is the layout's
encoding of the assignment (`encodeLaneC`).

* `tags.json`: the step's tag and the accumulator digest's tag at v1 (`Params.v1`, with
  `ℓ₁ = log m`), and both at the sizes of the step files, with the bytes each hashes.
* `transcript.json`: the sponge as the step runs it. Two duplex cases are the whole transcripts of
  `step.json`'s `cube_folded` and `state`, each operation with its request's elements; two hash
  cases are accumulator digests.
* `step.json`: honest steps on the four applications, from the all-zero accumulator or, in the
  cases named `folded`, from the output of an honest step, whose output is in generator form
  `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`. `F_changed` changes a byte of `F` and `Y_coefficient_changed`
  a non-constant coefficient of `Ŷ_1`: the step reads neither, so both are accepted with another
  output.
* `step_reject.json`: changes to an honest folded step on `cube` and on `state`, each with the
  verifier's reason (`laneFsCheck`) and, when the proof decodes, which of `laneHolds`' checks hold:
  the final check on the values, and the check of `λ⃗` for each instance's claim.

The expected outputs are the specification's. `laneFsVerify_eq_some_iff`: the verifier accepts
exactly when the fold index is below `L`, the proof decodes and the spec's `laneAccepts` holds at
the derived path, and it then outputs `laneOut`, which `toLaneAcc_laneOut` reads over `R_q` as the
spec's `laneStepOut`. `laneFsCheck_eq_error_iff` gives each reason to reject.
`decodeStackProof_eq_some_iff`: a proof decodes exactly from its own encoding. `laneHash_oracle`:
the transcript is DR-008's duplex under the step's tag.

Like `Export.Fs`, this module is untrusted glue: it chooses inputs and formats outputs. Every output
is a value of `Duplex.tag`, `Duplex.step`, `Duplex.hash`, `laneFsProve`, `laneChallenges` or
`laneFsCheck`. It runs compiled, as `lake exe pgl-lane-fs-vectors` (`Implementation.Export.Vectors.LaneFsVectorsMain`).
Before it writes, it checks its own glue, and a failed check writes no file: each duplex case's one
pass agrees with the oracle, its operations' pattern is the step's, and its requests give the
step's challenges; each hash case is the step's digest; every assignment satisfies its application
and is the decoding of its witness with the public columns set; every case of `step.json` is
accepted; on every folded case a final check without the accumulator's value fails, and output
multipliers `K` from `ẽ_1` negated or a fold of the accumulator's own `(β, e)` give another output;
every case of `step_reject.json` is rejected for the reason it was built for and passes the checks
it was built to pass; `laneHolds` is the conjunction of the three recorded checks; and every reason
is the only failing check in some case.
-/

-- The files take most of a minute, so they are functions of `()` that run when `run` does, not
-- closed constants computed before `main` of every exporter that imports this module.
set_option compiler.extract_closed false

namespace ProtogaLattice.Export.LaneFs

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (nr E R2 F ncB kap capL foldT boolCCS cubeCCS stateCCS quintCCS
  stateStep stateValues uniformF bits felts fq2 fq2s ring rings centred2 tagJson appJson
  reduceWords plusQ opJson duplexOutputs oracleOutputs reasonStr tagCase fsHeader)

/-- The readings' points: reading `k < s + 2 = 5` at the bits of `k` in `{0,1}^3` (`binBits`). -/
def bits5 : Fin (3 + 2) ↪ (Fin 3 → Bool) :=
  binBits (by decide)

/-- The coefficient layout `{0,1}^6 ≃ Fin 64`: the 64 coefficients fill the 64 slots. -/
abbrev idx : (Fin 6 → Bool) ≃ Fin (2 ^ 6) :=
  binEquiv 6

/-- An application on the lane cube: `2^{6+ℓ₁}` rows, one a lane of `2^{ℓ₁}` ring elements, with
`s = 3` matrices over `2^{ℓz}` columns; its layout; how a case draws its values after the constant;
and its step, the output state it gives an input state, which is the empty state at state width
`0`. -/
structure App where
  name : String
  ℓ₁ : ℕ
  ℓz : ℕ
  cs : FqCCS q (2 ^ (6 + ℓ₁)) (2 ^ ℓz) 3
  lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64
  draw : Gen (List F)
  step : List F → List F := fun _ => []

/-- `boolCCS 7`: 127 bits, each on its own lane of 2 elements. -/
def bitsApp : App :=
  { name := "bits", ℓ₁ := 1, ℓz := 7, cs := boolCCS 7, lay := bitLayoutC 6 1,
    draw := bits (2 ^ 7 - 1) }

/-- `quintCCS 7`: 127 roots of `z^5 − z`, so bits, each on its own lane; its rounds send `6`
elements of `E`. -/
def quintApp : App :=
  { name := "deg5", ℓ₁ := 1, ℓz := 7, cs := quintCCS 7, lay := bitLayoutC 6 1,
    draw := bits (2 ^ 7 - 1) }

/-- Each of `2^2 − 1` field values in 41 lanes, packed in column order on 2 of 4 elements, the
second value across the first two. -/
def fieldLayout : LaneLayoutC 2 (2 ^ 2) 64 :=
  spanLayoutC 2 (2 ^ 2) 64 41 (2 ^ 2) []

/-- `cubeCCS`, its rows padded to the lanes, on the square and cube of a uniform element. -/
def cubeApp : App :=
  { name := "cube", ℓ₁ := 2, ℓz := 2, cs := cubeCCS.padRows (by decide), lay := fieldLayout,
    draw := do
      let a ← uniformF
      pure [a, a * a, a * a * a] }

/-- `stateCCS`, its rows padded to the lanes, on the honest values of a uniform input state. -/
def stateApp : App :=
  { name := "state", ℓ₁ := 2, ℓz := 2, cs := stateCCS.padRows (by decide), lay := fieldLayout,
    draw := stateValues <$> uniformF, step := List.map stateStep }

/-- The assignment `z` satisfies the application, and its output state is the step of its input
state. -/
def holds (a : App) (z : Fin (2 ^ a.ℓz) → F) : Bool :=
  a.cs.satC z && List.ofFn (a.cs.outOf z) == a.step (List.ofFn (a.cs.inOf z))

/-- A round's message length, `max(2b, deg + 1)`. -/
def kh (a : App) : ℕ :=
  mergedKh ncB a.cs.degree

abbrev LAcc (a : App) := LaneAccC R2 E kap 6 a.ℓ₁ 3 3 1 64

abbrev LStmt (a : App) := LaneStatement q nr 64 kap 6 a.ℓ₁ 3 3 1 a.cs.w

abbrev LProof (a : App) := StackProof q nr 64 6 a.ℓ₁ (kh a) (kh a) (3 + 2) 1

abbrev LProver (a : App) := StackClaimsProverC q nr 64 6 (6 + a.ℓ₁) 3 ((3 + 1) * 2) 1

abbrev Witness (a : App) := Fin (2 ^ a.ℓ₁) → R2

/-- DR-007's parameter words at these sizes: `Params.v1`'s, with `κ = 2`, `m = 2^{ℓ₁}` ring
elements, and `n = 3 ν = 6` for these applications' three matrices. -/
def paramWords (a : App) : List ℕ :=
  { Params.v1 with κ := kap, m := 2 ^ a.ℓ₁, n := 3 * 2 }.words

/-- DR-008's hashes for the step at these sizes: `s = 3` matrices, so `s + 2 = 5` readings,
`ℓ₂ = 3` and `t = 1`. -/
def hash (a : App) : LaneHash q nr 64 kap 6 a.ℓ₁ 3 3 1 :=
  laneHash (r := nr) Duplex.v1 (paramWords a) 64 kap 6 a.ℓ₁ (kh a) 3 3 1 a.cs.w

/-- The step's I/O pattern at these sizes. -/
def pattern (a : App) : List Op :=
  stackStepPattern 64 kap 6 a.ℓ₁ (kh a) (kh a) (3 + 2) 3 1 a.cs.w

/-- The accumulator digest's I/O pattern at these sizes. -/
def accPat (a : App) : List Op :=
  laneAccPattern 64 kap 6 a.ℓ₁ 3 3 1

/-- The all-zero accumulator. -/
def zeroAcc (a : App) : LAcc a :=
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩

/-- The inputs of one step: the assignment, the fresh commitment, `pp` and a message `F`. -/
structure Inputs where
  z : List F
  fresh : List R2
  pp : List R2
  F : List R2

def inputs (a : App) (seed : UInt64) : Inputs :=
  runGen seed do
    let z ← a.draw
    let fresh ← uniforms kap
    let pp ← uniforms 1
    let F ← uniforms foldT
    pure ⟨1 :: z, fresh, pp, F⟩

def assignment (a : App) (x : Inputs) : Fin (2 ^ a.ℓz) → F :=
  fun i => x.z.getD i.val 0

/-- The fresh witness: the layout's encoding of the assignment, tabulated. -/
def witness (a : App) (x : Inputs) : Witness a :=
  withTab (a.lay.encodeLaneC (assignment a x)) id

/-- The witness decodes to the assignment, with the public columns set to its state. -/
def decodes (a : App) (z : Fin (2 ^ a.ℓz) → F) (w : Witness a) : Bool :=
  List.ofFn (pubZC a.lay a.cs (a.cs.pubOf z) w) == List.ofFn z

/-- A step's statement: the inputs' `pp` and fresh commitment, the accumulator `acc` and the fold
index `j`, with the assignment's public state. -/
def statement (a : App) (x : Inputs) (j : ℕ) (acc : LAcc a) : LStmt a :=
  { pp := Duplex.bytesOfElems ((List.ofFn (x.pp.getD 0 0).coeff).take 4), index := j, acc,
    fresh := fun i => x.fresh.getD i.val 0, state := a.cs.pubOf (assignment a x) }

/-- The honest prover by its claims on the accumulator witness `w0` and the fresh witness `w1`,
with `F` replaced by `Fs` when it is given. -/
def prover (a : App) (st : LStmt a) (w0 w1 : Witness a) (Fs : Option (List R2)) : LProver a :=
  let P := laneHonestClaimsC ncB a.lay idx bits5 a.cs st.state st.acc w0 w1
  match Fs with
  | none => P
  | some l => { P with F := fun _ _ _ i => l.getD i.val 0 }

/-- The proof that the prover `P` sends. -/
def proofOf (a : App) (st : LStmt a) (P : LProver a) : LProof a :=
  laneFsProof (hash a) ncB a.cs.degree idx bits5 st P

def prove (a : App) (st : LStmt a) (P : LProver a) : List UInt8 :=
  laneFsProve (hash a) ncB a.cs.degree idx bits5 st P

def check (a : App) (st : LStmt a) (bs : List UInt8) : Except RejectReason (LAcc a × ℕ) :=
  laneFsCheck (hash a) a.cs ncB capL idx bits5 st bs

def decode (a : App) (bs : List UInt8) : Option (LProof a) :=
  decodeStackProof (q := q) (r := nr) 64 6 a.ℓ₁ (kh a) (kh a) (3 + 2) 1 bs

def chOf (a : App) (st : LStmt a) (π : LProof a) : StackChallenges q nr 64 6 (6 + a.ℓ₁) 3 :=
  laneChallenges (hash a) st π

/-- The first of `laneHolds`' checks: the sum-check's claims, from `γ² v_acc` with the accumulator
`acc`, end at the final value on the values `v_{1,0}, …, v_{1,s}` and `v_0`, for the CCS `cs`
with the public values `x`. The challenges are the statement's. -/
def finalOn (a : App) (st : LStmt a) (π : LProof a) (acc : LAcc a)
    (cs : FqCCS q (2 ^ (6 + a.ℓ₁)) (2 ^ a.ℓz) 3) (x : Fin (cs.w + cs.w) → F) (v0 : E) : Bool :=
  let ch := chOf a st π
  decide (roundClaim π.msgs ch.ρ (ch.γ ^ 2 * vAccLC idx ch.βlo (laneToLinC idx bits5 acc).c0)
      (6 + a.ℓ₁) le_rfl =
    laneFinalVC ncB cs x ch.α ch.γ ch.ρ (fun l => π.v1 l.castSucc) v0)

/-- The final check on the values, as the verifier runs it. -/
def finalCheck (a : App) (st : LStmt a) (π : LProof a) : Bool :=
  finalOn a st π st.acc a.cs st.state (π.v0 (Fin.last _))

/-- The check of `λ⃗` for one instance: `ct(Ŷ) = ∑_k eq(λ⃗, bits(k)) v_k`. -/
def claimCheck (lam : Fin 3 → E) (Y : Fin 2 → R2) (v : Fin (3 + 2) → E) : Bool :=
  decide (ctRC (r := nr) Y = ∑ k, eqVal lam (cube (bits5 k)) * v k)

/-- The checks a decoded proof passes: the final check, with `e` left out of `v_acc`, and, at a
state width above `0`, without DR-014's public term; and the check of `λ⃗` for the fresh claim and
for the accumulator's. -/
def checksOf (a : App) (st : LStmt a) (π : LProof a) : List (String × Bool) :=
  let ch := chOf a st π
  [("final_check", finalCheck a st π),
    ("final_check_without_e", finalOn a st π { st.acc with e := 0 } a.cs st.state
      (π.v0 (Fin.last _))),
    ("claim_check_fresh", claimCheck ch.lam π.Y1 π.v1),
    ("claim_check_acc", claimCheck ch.lam π.Y0 π.v0)] ++
  if a.cs.w = 0 then [] else
    [("final_check_without_public", finalOn a st π st.acc { a.cs with w := 0 } (fun i => i.elim0)
      (π.v0 (Fin.last _)))]

/-- `laneHolds` is the conjunction of the final check and the two checks of `λ⃗`. -/
def holdsAgrees (a : App) (st : LStmt a) (π : LProof a) : Bool :=
  let ch := chOf a st π
  let cs := checksOf a st π
  laneHolds idx bits5 ncB a.cs st.state st.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1
      π.Y0 ==
    (cs.lookup "final_check" == some true && cs.lookup "claim_check_fresh" == some true &&
      cs.lookup "claim_check_acc" == some true)

/-! ## Rendering -/

def header (name : String) (theorems : List String) (count : ℕ) : List (String × Json) :=
  fsHeader name 1 theorems count |>.map fun (k, v) =>
    if k = "schema" then (k, Json.str s!"pgl-vectors/lane_fs/{name}/v1") else (k, v)

/-- An accumulator in generator form. -/
def accJson {κ ℓ₀ ℓ₁ s ℓ₂ t D : ℕ} (acc : LaneAccC R2 E κ ℓ₀ ℓ₁ s ℓ₂ t D) : Json :=
  Json.mkObj [("cm", rings (List.ofFn acc.cm)), ("r", fq2s (List.ofFn acc.r)),
    ("lam", fq2s (List.ofFn acc.lam)), ("mu0", fq2 acc.μ0),
    ("K", Json.arr (List.ofFn fun l => fq2s (List.ofFn (acc.K l))).toArray),
    ("Y", rings (List.ofFn acc.Y)), ("beta", rings (List.ofFn acc.β)), ("e", ring acc.e),
    ("u", ring acc.u)]

/-- A layout: for each column, the lanes `[k, t]` of its digits, the digit of weight `3^i` at
place `i`. -/
def layoutJson {ℓz m : ℕ} (L : LaneLayoutC ℓz m 64) : Json :=
  Json.arr (List.ofFn fun c : Fin (2 ^ ℓz) =>
    let c' := (binEquiv ℓz).symm c
    Json.arr (List.ofFn fun i : Fin (L.span.width c') =>
      let p := L.span.lane ⟨c', i⟩
      Json.arr #[toJson p.1.val, toJson p.2.val]).toArray).toArray

/-- A statement: `pp`, the fold index, the accumulator, the fresh commitment, and the public state's
`2w` elements when `w` is not `0`. -/
def statementJson {a : App} (st : LStmt a) : Json :=
  Json.mkObj ([("pp", felts (Duplex.elemsOfBytes st.pp)), ("index", toJson st.index),
    ("acc", accJson st.acc), ("fresh", rings (List.ofFn st.fresh))] ++
    if a.cs.w = 0 then [] else [("state", felts (List.ofFn st.state))])

/-- The sizes, application, layout, tags and digest of a case. -/
def contextFields (a : App) (st : LStmt a) : List (String × Json) :=
  [("app_name", Json.str a.name), ("ell0", toJson 6), ("ell1", toJson a.ℓ₁),
    ("ellz", toJson a.ℓz), ("s", toJson 3), ("deg", toJson a.cs.degree), ("m", toJson (2 ^ a.ℓ₁)),
    ("b", toJson ncB), ("k", toJson (kh a)), ("reads", toJson (3 + 2)), ("ell2", toJson 3),
    ("t", toJson 1), ("kappa", toJson kap), ("L", toJson capL),
    ("params", Json.arr ((paramWords a).map fun n => Json.str (toString n)).toArray),
    ("app", appJson a.cs), ("layout", layoutJson a.lay),
    ("step_tag", tagJson (Duplex.tag (q := q) domainLabel (paramWords a) (pattern a))),
    ("acc_tag", tagJson (Duplex.tag (q := q) accDomainLabel (paramWords a) (accPat a))),
    ("acc_digest", felts (Duplex.elemsOfBytes ((hash a).digest st.acc))),
    ("statement", statementJson st)]

def challengesJson {ℓ ℓ₂ : ℕ} (ch : StackChallenges q nr 64 6 ℓ ℓ₂) : Json :=
  Json.mkObj [("alpha", fq2s (List.ofFn ch.α)), ("beta_lo", fq2s (List.ofFn ch.βlo)),
    ("gamma", fq2 ch.γ), ("r", fq2s (List.ofFn ch.ρ)), ("lam", fq2s (List.ofFn ch.lam)),
    ("sigma", centred2 ch.σ), ("delta", centred2 ch.δ), ("alpha_fold", centred2 ch.αF),
    ("c", centred2 ch.c)]

/-! ## The theorems behind each file -/

def tagTheorems : List String :=
  ["ProtogaLattice.Exec.frames_injective", "ProtogaLattice.Exec.laneHash_oracle",
    "ProtogaLattice.Params.v1_words"]

def transcriptTheorems : List String :=
  ["ProtogaLattice.Exec.laneHash_oracle", "ProtogaLattice.Exec.laneChallenges_order",
    "ProtogaLattice.Exec.laneChallenges_eq_laneChallengesS",
    "ProtogaLattice.Exec.toRq_sampleChallenge_mem", "ProtogaLattice.Exec.sampleE_wordBytes"]

def stepTheorems : List String :=
  ["ProtogaLattice.Exec.laneFsVerify_eq_some_iff", "ProtogaLattice.Exec.toLaneAcc_laneOut",
    "ProtogaLattice.Exec.laneFsVerify_fsProve", "ProtogaLattice.Exec.laneFsVerify_honest",
    "ProtogaLattice.Exec.laneFsProof_spec", "ProtogaLattice.Exec.toLaneC_laneHonestClaimsC",
    "ProtogaLattice.Exec.decodeStackProof_eq_some_iff", "ProtogaLattice.Exec.laneHolds_iff",
    "ProtogaLattice.Exec.laneFinalVC_eq", "ProtogaLattice.Exec.readCfC_eq",
    "ProtogaLattice.Exec.stackClaimC_eq", "ProtogaLattice.Exec.laneCfOf_wtC",
    "ProtogaLattice.Exec.toSpec_laneHonestC",
    "ProtogaLattice.Exec.LaneLayoutC.decodeLaneC_encodeLaneC",
    "ProtogaLattice.Exec.LaneLayoutC.infNorm_encodeLaneC_le"]

def rejectTheorems : List String :=
  ["ProtogaLattice.Exec.laneFsVerify_eq_some_iff",
    "ProtogaLattice.Exec.laneFsVerify_eq_none_of_length",
    "ProtogaLattice.Exec.laneFsCheck_eq_error_iff",
    "ProtogaLattice.Exec.decodeStackProof_eq_some_iff", "ProtogaLattice.Exec.laneHolds_iff",
    "ProtogaLattice.Protocols.lane_step_tree_extract"]

/-- Every theorem a lane fs vector file names; `tests/Exec/ExecLaneStep.lean` checks each
exists. -/
def allTheorems : List String :=
  tagTheorems ++ transcriptTheorems ++ stepTheorems ++ rejectTheorems

/-! ## `tags.json` -/

def tagsFile : String :=
  -- v1: `ℓ₀ = 6` and `ℓ₁ = log m`, every round of `max(2b, deg + 1)` elements of `E`, `s = 4`
  -- matrices, so `6` readings, `ℓ₂ = 3` and `t = 1`, `w = 0`.
  let k := mergedKh Params.v1.bNC Params.v1.degCCS
  let v1Step := stackStepPattern 64 Params.v1.κ Params.v1.logN Params.v1.logM k k
    Params.v1.stackReads Params.v1.stackLam Params.v1.stackT 0
  let v1Acc := laneAccPattern 64 Params.v1.κ Params.v1.logN Params.v1.logM Params.v1.ccsMats
    Params.v1.stackLam Params.v1.stackT
  let apps := [bitsApp, cubeApp, stateApp, quintApp]
  let cases :=
    [tagCase "v1_lane_step" domainLabel Params.v1.words v1Step,
      tagCase "v1_lane_acc" accDomainLabel Params.v1.words v1Acc] ++
    apps.map (fun a => tagCase s!"vectors_{a.name}" domainLabel (paramWords a) (pattern a)) ++
    [tagCase "vectors_acc_bits" accDomainLabel (paramWords bitsApp) (accPat bitsApp),
      tagCase "vectors_acc_cube" accDomainLabel (paramWords cubeApp) (accPat cubeApp)]
  render (header "tags" tagTheorems cases.length) cases

/-! ## Steps -/

/-- An honest step: its statement, the accumulator witness, the fresh assignment and witness, and
the proof's bytes. -/
structure Step (a : App) where
  st : LStmt a
  w0 : Witness a
  z : Fin (2 ^ a.ℓz) → F
  w1 : Witness a
  proof : List UInt8

/-- A step on the inputs of `seed` at fold index `j` from the accumulator `acc` with the witness
`w0`: the honest prover, which sends the inputs' first `F` in place of `0` when `sendF` is set. -/
def mkStep (a : App) (seed : UInt64) (j : ℕ) (acc : LAcc a) (w0 : Witness a)
    (sendF : Bool := false) : Except String (Step a) := do
  let x := inputs a seed
  unless holds a (assignment a x) do
    throw s!"{a.name}: the assignment does not satisfy the application"
  let w1 := witness a x
  unless decodes a (assignment a x) w1 do
    throw s!"{a.name}: the witness does not decode to the assignment"
  unless (List.ofFn w1).all fun e => decide (RqC.infNorm e ≤ ncB - 1) do
    throw s!"{a.name}: a coefficient of the witness is outside -1, 0, 1"
  let st := statement a x j acc
  pure ⟨st, w0, assignment a x, w1,
    prove a st (prover a st w0 w1 (if sendF then some x.F else none))⟩

/-- The next accumulator and its witness: the step's output and `w_0 + c w_1`. -/
def nextOf (a : App) (s : Step a) : Except String (LAcc a × Witness a) := do
  match check a s.st s.proof, decode a s.proof with
  | .ok (out, _), some π =>
    let c := (chOf a s.st π).c
    pure (out, fun i => s.w0 i + c * s.w1 i)
  | _, _ => throw "a step to fold from is rejected"

/-- An honest step from the all-zero accumulator at fold index `j`. -/
def freshStep (a : App) (seed : UInt64) (j : ℕ := 0) : Except String (Step a) :=
  mkStep a seed j (zeroAcc a) fun _ => 0

/-- An honest step at fold index `1` on the output of the honest step of `seed₁`. -/
def foldedStep (a : App) (seed₁ seed₂ : UInt64) : Except String (Step a) := do
  let s₁ ← freshStep a seed₁
  let (acc, w0) ← nextOf a s₁
  mkStep a seed₂ 1 acc w0

/-- The output of a verifier that folds the accumulator's own `(β, e)` in place of `(σ⃗, 0)`. -/
def outputWithoutSigma (a : App) (st : LStmt a) (π : LProof a) : Json :=
  let ch := chOf a st π
  let o := execVerifier 1 ⟨⟨⟨st.acc.cm, π.Y0, st.acc.β, st.acc.e⟩, st.acc.u⟩,
      fun _ => ⟨st.fresh, π.Y1⟩⟩ ch.δ ch.αF π.F Fin.elim0 ch.c
  Json.mkObj [("beta", rings (List.ofFn o.β)), ("e", ring o.e)]

/-- The output multipliers `K` of a verifier that negates `ẽ_1`: the input's carried point
conjugated. -/
def kWithConj (a : App) (st : LStmt a) (π : LProof a) : List (List E) :=
  let ch := chOf a st π
  let K := laneWtKC idx (laneToLinC idx bits5 { st.acc with r := fun j => Fq2.conj (st.acc.r j) })
    ch.βlo ch.ρ
  List.ofFn fun l => List.ofFn (K l)

/-- One accepted case. On a folded case it also checks that the planted verifiers fail it: the
final check without the accumulator's value, output multipliers from `ẽ_1` negated, and the fold of
the accumulator's own `(β, e)`. -/
def acceptedCase (label : String) (a : App) (s : Step a) (folded : Bool) (bs : List UInt8) :
    Except String Json := do
  let π ← match decode a bs with
    | some π => pure π
    | none => throw s!"step.json {label}: the proof does not decode"
  let ch := chOf a s.st π
  unless holdsAgrees a s.st π do
    throw s!"step.json {label}: laneHolds is not the three checks"
  match check a s.st bs with
  | .error _ => throw s!"step.json {label}: the verifier rejects"
  | .ok (out, j) =>
    if folded then
      if finalOn a s.st π s.st.acc a.cs s.st.state 0 then
        throw s!"step.json {label}: a final check without the accumulator's value accepts"
      if kWithConj a s.st π == List.ofFn (fun l => List.ofFn (out.K l)) then
        throw s!"step.json {label}: multipliers with the sign of ẽ_1 changed give the same output"
    if (outputWithoutSigma a s.st π).compress ==
        (Json.mkObj [("beta", rings (List.ofFn out.β)), ("e", ring out.e)]).compress then
      throw s!"step.json {label}: folding the accumulator's own (β, e) gives the same output"
    pure (Json.mkObj ([("label", Json.str label), ("z", felts (List.ofFn s.z)),
        ("w", rings (List.ofFn s.w1)), ("acc_w", rings (List.ofFn s.w0))] ++
      contextFields a s.st ++
      [("proof", Json.str (hex bs)), ("proof_len", toJson bs.length),
        ("challenges", challengesJson ch), ("accept", Json.bool true), ("output", accJson out),
        ("output_index", toJson j)]))

/-- The byte offsets of the proof's parts: the rounds on `X_hi`, `v_1`, `v_0`, `Ŷ_1`, `Ŷ_0` and
`F`. -/
def offHi (a : App) : ℕ := 6 * (kh a * 16)
def offV1 (a : App) : ℕ := offHi a + a.ℓ₁ * (kh a * 16)
def offV0 (a : App) : ℕ := offV1 a + (3 + 2) * 16
def offY1 (a : App) : ℕ := offV0 a + (3 + 2) * 16
def offY0 (a : App) : ℕ := offY1 a + 2 * (8 * N)
def offF (a : App) : ℕ := offY0 a + 2 * (8 * N)

/-- `bs` with byte `i` plus one. -/
def bump (bs : List UInt8) (i : ℕ) : List UInt8 :=
  bs.set i (bs.getD i 0 + 1)

def stepFile (_ : Unit) : Except String String := do
  let b2 ← freshStep bitsApp 31
  let c4 ← freshStep cubeApp 32
  let st4 ← freshStep stateApp 33
  let bLast ← freshStep bitsApp 31 63
  let deg5 ← freshStep quintApp 34
  let c4f ← foldedStep cubeApp 35 36
  let st4f ← foldedStep stateApp 37 38
  let deg5f ← foldedStep quintApp 39 40
  let base ← acceptedCase "cube_folded" cubeApp c4f true c4f.proof
  let fChg ← acceptedCase "F_changed" cubeApp c4f true (bump c4f.proof (offF cubeApp))
  -- Coefficient 1 of `Ŷ_1`'s first coordinate: the constant term, which the step reads, stays.
  let yChg ← acceptedCase "Y_coefficient_changed" cubeApp c4f true
    (bump c4f.proof (offY1 cubeApp + 8))
  for (c, l) in [(fChg, "F_changed"), (yChg, "Y_coefficient_changed")] do
    if (c.getObjValD "output").compress == (base.getObjValD "output").compress then
      throw s!"step.json {l}: the output equals the honest output"
  let cases :=
    [← acceptedCase "bits" bitsApp b2 false b2.proof,
      ← acceptedCase "cube" cubeApp c4 false c4.proof,
      ← acceptedCase "state" stateApp st4 false st4.proof,
      ← acceptedCase "bits_index_63" bitsApp bLast false bLast.proof,
      ← acceptedCase "deg5" quintApp deg5 false deg5.proof,
      base,
      ← acceptedCase "state_folded" stateApp st4f true st4f.proof,
      ← acceptedCase "deg5_folded" quintApp deg5f true deg5f.proof,
      fChg, yChg]
  pure (render (header "step" stepTheorems cases.length) cases)

/-! ## `transcript.json` -/

/-- The operations of a step's transcript, in DR-027's order: the statement's absorbs, `α`, `β_lo`,
`γ`, each round's message then its challenge, the values, `λ⃗`, the claims, `σ`, `δ`, `F`, `α_f`
and `c`. -/
def stepOps (a : App) (st : LStmt a) (π : LProof a) : List Op :=
  laneStatementTranscript (hash a).digest st ++
  [Duplex.squeezePattern "sum/alpha" kindE (6 + a.ℓ₁), Duplex.squeezePattern "sum/beta" kindE 6,
    Duplex.squeezePattern "sum/gamma" kindE 1] ++
  π.roundBytes.flatMap (fun m =>
    [⟨.absorb, labelBytes "sum/round", m⟩, Duplex.squeezePattern "sum/r" kindE 1]) ++
  [⟨.absorb, labelBytes "sum/values", π.valueBytes⟩, Duplex.squeezePattern "sum/lambda" kindE 3,
    ⟨.absorb, labelBytes "sum/claims", π.claimBytes⟩, Duplex.squeezePattern "fold/sigma" kindC 1,
    Duplex.squeezePattern "fold/delta" kindC 1, ⟨.absorb, labelBytes "fold/F", RqC.encodeVec π.F⟩,
    Duplex.squeezePattern "fold/alpha" kindC 1, Duplex.squeezePattern "fold/c" kindC 1]

/-- The challenges that a transcript's requests give, in its order. -/
def challengesOfOutputs (ℓ : ℕ) (outs : List (List F)) : Json :=
  let b := fun i => Duplex.bytesOfElems (outs.getD i [])
  challengesJson (ℓ := ℓ)
    { α := sampleEs q nr ℓ (b 0), βlo := sampleEs q nr 6 (b 1), γ := sampleE q nr (b 2),
      ρ := fun i => sampleE q nr (b (3 + i.val)), lam := sampleEs q nr 3 (b (3 + ℓ)),
      σ := sampleChallenge q 64 (b (4 + ℓ)), δ := sampleChallenge q 64 (b (5 + ℓ)),
      αF := sampleChallenge q 64 (b (6 + ℓ)), c := sampleChallenge q 64 (b (7 + ℓ)) }

/-- A step's transcript as a duplex case, after checking that one pass and the oracle agree, that
the operations' pattern is the step's, and that the requests give the step's challenges. -/
def duplexCase (label stepLabel : String) (a : App) (s : Step a) : Except String Json := do
  let π ← match decode a s.proof with
    | some π => pure π
    | none => throw s!"transcript.json {label}: the proof does not decode"
  let tag : F × F := Duplex.tag domainLabel (paramWords a) (pattern a)
  let ops := stepOps a s.st π
  let outs := duplexOutputs tag ops
  if outs != oracleOutputs tag ops then
    throw s!"transcript.json {label}: one pass and the oracle disagree"
  unless ops.map Duplex.patternOp == pattern a do
    throw s!"transcript.json {label}: the operations' pattern is not the step's"
  unless (challengesOfOutputs (6 + a.ℓ₁) outs).compress ==
      (challengesJson (chOf a s.st π)).compress do
    throw s!"transcript.json {label}: the requests do not give the step's challenges"
  pure (Json.mkObj [("label", Json.str label), ("type", Json.str "duplex"),
    ("step", Json.str stepLabel), ("tag", tagJson tag),
    ("ops", Json.arr (ops.map opJson).toArray),
    ("outputs", Json.arr (outs.map felts).toArray)])

/-- An accumulator's digest as a hash case, after checking that it is the step's digest. -/
def hashCase (label stepLabel : String) (a : App) (acc : LAcc a) : Except String Json := do
  let tag : F × F := Duplex.tag accDomainLabel (paramWords a) (accPat a)
  let input := Duplex.elemsOfBytes (laneAccBytes acc)
  let out := Duplex.hash Duplex.v1 tag input 4
  unless Duplex.bytesOfElems out == (hash a).digest acc do
    throw s!"transcript.json {label}: the hash is not the step's digest"
  pure (Json.mkObj [("label", Json.str label), ("type", Json.str "hash"),
    ("step", Json.str stepLabel), ("tag", tagJson tag), ("input", felts input),
    ("n", toJson 4), ("output", felts out)])

def transcriptFile (_ : Unit) : Except String String := do
  let c4f ← foldedStep cubeApp 35 36
  let st4 ← freshStep stateApp 33
  let cases :=
    [← duplexCase "step_cube_folded" "cube_folded" cubeApp c4f,
      ← duplexCase "step_state" "state" stateApp st4,
      ← hashCase "digest_cube_folded" "cube_folded" cubeApp c4f.st.acc,
      ← hashCase "digest_zero_bits" "bits" bitsApp (zeroAcc bitsApp)]
  pure (render (header "transcript" transcriptTheorems cases.length) cases)

/-! ## `step_reject.json` -/

/-- A case of `step_reject.json`: its label, the reason the verifier must give, the recorded checks
that must hold and those that must fail, its statement and its proof's bytes. -/
structure Tampered (a : App) where
  label : String
  reason : RejectReason
  holds : List String
  fails : List String
  st : LStmt a
  proof : List UInt8

/-- One case of `step_reject.json`, after checking that the verifier gives its reason and that the
checks it names hold or fail. When the proof decodes, it records `checksOf`. -/
def rejectCase (a : App) (c : Tampered a) : Except String Json := do
  let got := match check a c.st c.proof with
    | .error e => some e
    | .ok _ => none
  if got != some c.reason then
    throw s!"step_reject.json {c.label}: the verifier's reason is not {reasonStr c.reason}"
  let checks : List (String × Bool) := match decode a c.proof with
    | none => []
    | some π => checksOf a c.st π
  if let some π := decode a c.proof then
    unless holdsAgrees a c.st π do
      throw s!"step_reject.json {c.label}: laneHolds is not the three checks"
  for k in c.holds do
    unless checks.lookup k == some true do
      throw s!"step_reject.json {c.label}: {k} does not hold"
  for k in c.fails do
    unless checks.lookup k == some false do
      throw s!"step_reject.json {c.label}: {k} does not fail"
  -- Whether the reason's check is the only one that fails: the verifier accepts the case once
  -- that check is lifted (a larger cap, the proof's first `stackProofLen` bytes, its words reduced
  -- modulo `q`); the front end's check is the last check.
  let verify := fun (L : ℕ) (b : List UInt8) =>
    (laneFsVerify (hash a) a.cs ncB L idx bits5 c.st b).isSome
  let only : Bool := match c.reason with
    | .indexAtCap => verify (c.st.index + 1) c.proof
    | .length => verify capL (c.proof.take (stackProofLen 64 6 a.ℓ₁ (kh a) (kh a) (3 + 2) 1))
    | .nonCanonical => verify capL (reduceWords c.proof)
    | .finalCheck => true
  pure (Json.mkObj ([("label", Json.str c.label)] ++ contextFields a c.st ++
    [("proof", Json.str (hex c.proof)), ("proof_len", toJson c.proof.length),
      ("accept", Json.bool false), ("reason", Json.str (reasonStr c.reason)),
      ("only_check", Json.bool only)] ++ checks.map fun (k, v) => (k, Json.bool v)))

/-- The honest proof with `1` added to the fresh input's value `v_{1,0}` and the fresh claim moved
so that `λ⃗`'s check still holds: `ct(Ŷ_1)` plus `eq(λ⃗', bits(0))`, at the challenge `λ⃗'` the
changed value gives; the claims are otherwise the honest ones at `λ⃗'`. Only the final check, which
reads `v_{1,0}`, fails. -/
def valueConsistent (a : App) (s : Step a) : List UInt8 :=
  let P := prover a s.st s.w0 s.w1 none
  let π := proofOf a s.st P
  let π₁ : LProof a := { π with v1 := Function.update π.v1 0 (π.v1 0 + 1) }
  let ch := chOf a s.st π₁
  -- `P.toLaneC`'s claims, with the multipliers, the readings' vectors and the claims tabulated.
  let Lin := laneToLinC idx bits5 s.st.acc
  let μ := laneWt0C idx Lin ch.βlo ch.ρ
  let K := withTab₂ (laneWtKC idx Lin ch.βlo ch.ρ) id
  let C := withTab (fun k => withTab₂ (laneCfOfC idx (fun j => ch.ρ (Fin.castAdd _ j)) μ K k)
    id) id
  let Y1 := withTab (stackClaimC bits5 C ch.lam (claimOf (P.fresh ch.α ch.βlo ch.γ ch.ρ))) id
  let d := eqVal ch.lam (cube (bits5 0))
  encodeStackProof { π₁ with
    Y1 := fun c => Y1 c + RqC.ofFn fun k => if k.val = 0 then d.coord c else 0,
    Y0 := stackClaimC bits5 C ch.lam (claimOf (P.acc ch.α ch.βlo ch.γ ch.ρ)) }

def rejectFile (_ : Unit) : Except String String := do
  -- An honest step on `cube` whose input is the output of an honest step before it.
  let s ← foldedStep cubeApp 41 42
  let a := cubeApp
  let bs := s.proof
  let atCap := prove a { s.st with index := capL }
    (prover a { s.st with index := capL } s.w0 s.w1 none)
  let muChanged : LAcc a := { s.st.acc with μ0 := s.st.acc.μ0 + 1 }
  let kChanged : LAcc a := { s.st.acc with
    K := fun l t => if l.val = 0 ∧ t.val = 0 then s.st.acc.K l t + 1 else s.st.acc.K l t }
  -- A step that sends `F ≠ 0`, then the honest prover on its output with `w_0 + c w_1`.
  let sF ← mkStep a 43 0 (zeroAcc a) (fun _ => 0) true
  let (accF, w0F) ← nextOf a sF
  let sE ← mkStep a 44 1 accF w0F
  let lastV0 := offV0 a + 16 * (3 + 1)
  let cube : List (Tampered a) :=
    [⟨"lo_round_byte", .finalCheck, [], ["final_check"], s.st, bump bs 0⟩,
      ⟨"hi_round_byte", .finalCheck, [], ["final_check"], s.st, bump bs (offHi a)⟩,
      ⟨"fresh_value_byte", .finalCheck, [], ["final_check"], s.st, bump bs (offV1 a)⟩,
      ⟨"acc_value_unread", .finalCheck, ["final_check"], ["claim_check_acc"], s.st,
        bump bs (offV0 a)⟩,
      ⟨"acc_value_read", .finalCheck, [], ["final_check"], s.st, bump bs lastV0⟩,
      ⟨"fresh_value_consistent", .finalCheck, ["claim_check_fresh", "claim_check_acc"],
        ["final_check"], s.st, valueConsistent a s⟩,
      ⟨"fresh_claim_constant", .finalCheck, ["final_check", "claim_check_acc"],
        ["claim_check_fresh"], s.st, bump bs (offY1 a)⟩,
      ⟨"fresh_claim_u_constant", .finalCheck, ["final_check", "claim_check_acc"],
        ["claim_check_fresh"], s.st, bump bs (offY1 a + 8 * N)⟩,
      ⟨"acc_claim_constant", .finalCheck, ["final_check", "claim_check_fresh"],
        ["claim_check_acc"], s.st, bump bs (offY0 a)⟩,
      ⟨"extra_byte", .length, [], [], s.st, bs ++ [0]⟩,
      ⟨"missing_byte", .length, [], [], s.st, bs.dropLast⟩,
      ⟨"lo_word_q", .nonCanonical, [], [], s.st, plusQ bs 0 (offHi a / 8)⟩,
      ⟨"hi_word_q", .nonCanonical, [], [], s.st, plusQ bs (offHi a / 8) (offV1 a / 8)⟩,
      ⟨"values_word_q", .nonCanonical, [], [], s.st, plusQ bs (offV1 a / 8) (offY1 a / 8)⟩,
      ⟨"claims_word_q", .nonCanonical, [], [], s.st, plusQ bs (offY1 a / 8) (offF a / 8)⟩,
      ⟨"F_word_q", .nonCanonical, [], [], s.st, plusQ bs (offF a / 8) (bs.length / 8)⟩,
      ⟨"index_64", .indexAtCap, [], [], { s.st with index := capL }, atCap⟩,
      ⟨"acc_u_changed", .finalCheck, [], [],
        { s.st with acc := { s.st.acc with u := s.st.acc.u + 1 } }, bs⟩,
      ⟨"acc_mu0_changed", .finalCheck, [], [], { s.st with acc := muChanged }, bs⟩,
      ⟨"acc_K_changed", .finalCheck, [], [], { s.st with acc := kChanged }, bs⟩,
      ⟨"e_nonzero", .finalCheck, ["final_check_without_e", "claim_check_fresh", "claim_check_acc"],
        ["final_check"], sE.st, sE.proof⟩]
  -- On `state`, folded: the honest proof for another output state, and fresh claims of the whole
  -- matrices, whose values the final check accepts only without `P_l(r')`.
  let t ← foldedStep stateApp 45 46
  let b := stateApp
  let Pt := prover b t.st t.w0 t.w1 none
  let whole : LProver b := { Pt with
    fresh := fun _ _ _ ρ => laneValC b.lay { b.cs with w := 0 } ρ 1 t.w1 }
  let state : List (Tampered b) :=
    [⟨"state_changed", .finalCheck, [], ["final_check"],
        { t.st with
          state := fun i => if i.val = stateCCS.w then t.st.state i + 1 else t.st.state i },
        t.proof⟩,
      ⟨"public_in_claims", .finalCheck,
        ["final_check_without_public", "claim_check_fresh", "claim_check_acc"], ["final_check"],
        t.st, prove b t.st whole⟩]
  let cases := (← state.mapM (rejectCase b)) ++ (← cube.mapM (rejectCase a))
  for rs in [RejectReason.indexAtCap, .length, .nonCanonical, .finalCheck] do
    unless cases.any fun c => c.getObjValD "reason" == Json.str (reasonStr rs) &&
        c.getObjValD "only_check" == Json.bool true do
      throw s!"step_reject.json: no case fails {reasonStr rs} alone"
  pure (render (header "step_reject" rejectTheorems cases.length) cases)

/-! ## Files -/

def compactStepVector (_ : Unit) : Except String String := do
  let a := cubeApp
  let x := inputs a 32
  let words := paramWords a
  let digest := Circuit.CompactLane.nativeDigest words
  let xof : LaneHash q nr 64 kap 6 a.ℓ₁ 3 3 1 :=
    { hash a with digest := fun U => Duplex.bytesOfElems (digest (CompactLane.project U)) }
  let w1 := witness a x
  let rec steps : ℕ → LAcc a → Witness a → Except String (List Json)
    | 0, _, _ => pure []
    | n + 1, acc, w0 => do
      let st := statement a x (2 - (n + 1)) acc
      let proof := laneFsProve xof ncB a.cs.degree idx bits5 st (prover a st w0 w1 none)
      let .ok (folded, _) := laneFsCheck xof a.cs ncB capL idx bits5 st proof
        | throw "compact fold rejected"
      let some π := decode a proof | throw "compact proof failed to decode"
      let out := CompactLane.project folded
      let c := (laneChallenges xof st π).c
      let data := Json.mkObj [("proof", toJson (hex proof)),
        ("input_digest", felts (digest (CompactLane.project acc))),
        ("output_digest", felts (digest out)), ("c0", ring out.c0)]
      return data :: (← steps n (CompactLane.lift out) (fun i => w0 i + c * w1 i))
  let tag := Circuit.CompactLane.tag words (Circuit.CompactLane.compactLen 64 kap 6 a.ℓ₁ 3 3 1)
  return (Json.mkObj [("schema", "pgl-vectors/lane_fs/compact/v2"), ("fixture", "cube"),
    ("tag", tagJson tag), ("steps", toJson (← steps 2 (zeroAcc a) 0))]).compress ++ "\n"

/-- Every lane fs vector file, by name. -/
def files (_ : Unit) : Except String (List (String × String)) := do
  pure [("tags.json", tagsFile), ("transcript.json", ← transcriptFile ()),
    ("step.json", ← stepFile ()), ("step_reject.json", ← rejectFile ()),
    ("compact_v2.json", ← compactStepVector ())]

/-- Write `files` into `dir`, or report the failed self-check. -/
def run (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/lane_fs"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: lake exe pgl-lane-fs-vectors [DIR]"
      return 2
  match files () with
  | .error e =>
    IO.eprintln s!"lane fs vectors: {e}"
    return 1
  | .ok fs =>
    IO.FS.createDirAll dir
    for (name, content) in fs do
      IO.FS.writeFile (dir / name) content
      IO.println s!"wrote {dir / name}"
    return 0

end ProtogaLattice.Export.LaneFs
