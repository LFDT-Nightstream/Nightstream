import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitFile
import ProtogaLattice.Proofs.Compression.Verifier.CachedAggregate
import tests.Meta.AxiomAudit

/-! # Replacing the reference provers without changing the compression checks -/

namespace ProtogaLattice.Tests.ExecSumcheckOptimizations

section Substitution

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- The split sender preserves the whole kind-17 file, including subsequent scalar rounds. -/
def SplitFile : Prop :=
  ∀ {budget : ℕ} (r : DirectFresh.Joint.Registered budget) (W : ℕ → ZMod q)
    {bytes : ℕ} {valid : Bytes → Bool} (file : DirectFile.File r.k (r.fileProfile bytes) valid)
    (fits : r.profile.wVars < q),
    r.fileBy W file fits (r.splitSend (fun i => r.columns i W)) = r.withScalar W file fits

theorem splitFile : SplitFile := @DirectFresh.Joint.Registered.split_file

/-- For any eligible lookup slice, the cached main prover preserves the kind-15 argument. -/
def CachedAggregate : Prop :=
  ∀ {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : MainLane.Batch κ ℓ₀ ℓ₁ ℓz s n)
    (τ : Fin B.params.lookups → Base) (ch : Challenges B.params)
    {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} (a : Argument steps valid)
    (four : B.params.lookups = 4) (fits : B.params.witnessVars < q) (draws : Fin B.params.witnessVars → E)
    (width : B.params.laneVars + B.params.keyBlockVars < q)
    (zeta : Fin (B.params.laneVars + B.params.keyBlockVars) → E),
    MainLane.Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table →
    (∀ d, B.table d = true → (Math.negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d) →
    (∀ d, B.table d = true → 2 * B.bound d < q) →
    ∀ c bits split, B.table c = true →
      B.withAggregate τ ch c bits split a four fits draws width zeta =
        B.reference τ ch a four fits draws width zeta

theorem cachedAggregate : CachedAggregate := by
  intro κ ℓ₀ ℓ₁ ℓz s n B τ ch k steps valid a four fits draws width zeta packed norm small c bits split
  exact B.withAggregate_eq τ ch c bits split a four fits draws width zeta packed norm small

end Substitution

section DirectFreshSplit

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
  ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes ProtogaLattice.Exec.IVC.Lane.CompressedArgument

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Ext" => Fq2 Memory.fieldModulus 2

/-- For registered degree-eight batches with quadratic and seventh-power gates, the decoded
verifier takes the split prover's messages from the true initial claim to the final evaluation
for any challenges and valid schedule. Packed batches of at most 25 variables
derive valid power flags from the fourth matrix. Cleared rows justify starting from zero. -/
def DirectFreshSplit : Prop :=
  ∀ (k groups : ℕ) (C : RegisteredLanes k) (P : DirectProfile C.lane) (link : C.HeaderLink)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c)) (S : Grouping k groups) (g : Fin groups),
    HasPowerRows C S g →
    ∀ (α : Fin (S.n g) → Ext) (γ β : Ext) (draws : Fin (S.n g) → Ext),
      let B := batch C P hdr S g
      let lanes := fun j => S.hasLane (S.run g j)
      let correct := fun T plan =>
        (∀ point : List Ext, point.length < S.n g →
          (Split.round lanes T α γ β point plan).toPoly = B.rounds T α γ β point) ∧
        (S.d g = 8 → checkRounds (Split.coefficients (Split.messages lanes T α γ β draws plan)) draws
          (B.truth T α γ β []) = some (B.truth T α γ β (List.ofFn draws)))
      (∀ T, correct T (fun _ => {}) ∧ ∀ plan, B.InitialSchedule lanes T plan → correct T plan) ∧
      (Packed C P → S.n g ≤ 25 → ∀ W : ℕ → ZMod Memory.fieldModulus,
        let T := B.columns P.wVars (embedTable W) (weights C P S)
        let plan := powerSchedule C S g
        correct T plan ∧ (S.d g = 8 →
          Cleared (batch C P hdr S) (weights C P S) (embedTable W) P.wVars →
          checkRounds (Split.coefficients (Split.messages lanes T α γ β draws plan)) draws 0 =
            some (B.truth T α γ β (List.ofFn draws))))

theorem directFreshSplit : DirectFreshSplit := by
  intro k groups C P link hdr S g terms α γ β draws B lanes correct
  have agree (T) (plan) (valid : B.InitialSchedule lanes T plan) : correct T plan :=
    ⟨fun point short => round_eq C P hdr S g terms T α γ β point short plan valid,
      fun width => checkRounds_messages C P hdr S g terms width T α γ β draws plan valid⟩
  exact ⟨fun T => ⟨agree T _ (B.initial_dense lanes T), agree T⟩,
    fun fits size W => ⟨agree _ _ (powerSchedule_valid C P hdr S g fits size W),
      fun width clear => checkRounds_zero C P hdr S g terms width fits size W clear α γ β draws⟩⟩

end DirectFreshSplit

namespace DirectReplay

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

private def lanes (j : Fin 2) := j == 0

private def plan (_ : Fin 2) : Split.Schedule :=
  {power := fun i => i % 3 == 1, boolean := fun i => i % 3 == 2}

private def T (p : Fin 2 × Option (Fin 5)) (i : ℕ) : E :=
  let seed : E := ⟨Fin.ofNat _ (i + 7 + p.1.val), Fin.ofNat _ (2*i + 3)⟩
  let boolean := (plan p.1).boolean (i/2)
  let a : E := if boolean then if i%2 == 0 then 0 else 1 else seed
  let b : E := if boolean then a - 1 else seed ^ 2
  let s : E := if (plan p.1).power (i/2) then seed + 7 else 0
  match p.2 with
  | none => seed
  | some l =>
    if lanes p.1 && l.val == 0 then (i%3 : ℕ) - (1:E) else
    match l.val - (if lanes p.1 then 1 else 0) with
    | 0 => a
    | 1 => b
    | 2 => a * b + s ^ 7
    | _ => s

private def draws : Fin 3 → E := fun i => ⟨Fin.ofNat _ (i.val + 3), 5⟩

private def messages : Fin 3 → Fin 9 → E :=
  Split.coefficients (Split.messages lanes T (fun i : Fin 3 => ⟨Fin.ofNat _ i.val, 0⟩) 7 13
    draws plan)

private def replay (m : Fin 3 → Fin 9 → E) (claim : E) :=
  checkRounds m draws claim

#guard (replay messages 0).isSome
#guard (replay messages 1).isNone
#guard (replay (fun i j => if i == 0 && j == 8 then messages i j + 1 else messages i j) 0).isNone

open ProtogaLattice.Exec.IVC.Lane

private def checkTail : Bool := Id.run do
  let α : Fin 3 → E := fun i => ⟨Fin.ofNat _ i.val, 0⟩
  let mut claim := (0 : E)
  for i in List.finRange 3 do
    let point := (List.ofFn draws).take i.val
    let tail := Split.tail lanes T α 7 13 point plan
    unless tail.toList == List.ofFn (Reference.tail lanes T α 7 13 point) do return false
    let full := DirectFile.restore tail.get (α i) claim
    unless full == List.ofFn (messages i) do return false
    unless full == List.ofFn (fun j : Fin 9 =>
      (Split.prover lanes T α 7 13 plan i (Fin.take i i.isLt.le draws)).coeff j.val) do return false
    claim := DirectFile.evaluate full (draws i)
  return replay messages 0 == some claim

#guard checkTail

end DirectReplay

section Tail

open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Verifier
  ProtogaLattice.Compression.Verifier.LookupTail

/-- Given disjoint lookup slices, a well-formed layout and inverse columns indexed by the
supplied codes, selecting the suffix after the last nonzero witness or code mismatch
preserves the main sum-check polynomial and its evaluations. After the inner rounds,
restoration gives the folded witness and lookup entries on both sides of each remaining pair. -/
def LookupTailRounds : Prop :=
  ∀ (F K : Type) [Field F] [DecidableEq F] [Field K] [Algebra F K]
    (P : ProtogaLattice.Compression.Verifier.Params F K) (c : Fin P.claims) (w : Window)
    (W V : ℕ → F) (τ : Fin P.lookups → F) (codes : ℕ → ℕ), Candidate P c w V τ codes →
    ∀ (st : Statement P) (ch : Challenges P) (pre rest point : List K) (beta : K),
      ch.beta.take w.bits = pre ++ beta :: rest → point.length = pre.length →
      let tail := w.select (P.shape c) W codes
      let T := mainTables P st W V τ ch
      let start := tail.start (P.shape c).witness
      let checks := ∑ u ∈ Finset.range tail.count, tail.weight c ch u
      let lam := ch.lam c
      let inv := zeroInverse P τ ch.psi
      let scaled := zeroInverse P τ (fun k => ch.psi k * algebraMap F K (τ k))
      let reference := combRound P.witnessVars T mainComb point
      deferred T P.witnessVars start tail.count pre point beta rest.length checks lam inv scaled =
        reference ∧
      (∀ x, deferredEval T P.witnessVars start tail.count pre point beta rest.length checks lam inv
        scaled x = reference.eval x) ∧
      (contribution pre point beta rest.length tail.count checks lam inv scaled).coeff 3 = 0 ∧
      (rest = [] → ∀ u < tail.count, ∀ high : Bool,
        let i := 2 * (start + u) + high.toNat
        fold point (T 0) i = 0 ∧
          (fold point (T 2) i, fold point (T 5) i, fold point (T 3) i, fold point (T 4) i) =
            restore pre point beta (tail.weight c ch u) lam inv scaled high)

theorem lookupTailRounds : LookupTailRounds := by
  intro F K _ _ _ _ P c w W V τ codes candidate st ch pre rest point beta split len
  have ready := candidate.select W
  exact ⟨ready.main_round st ch split len, ready.main_eval st ch split len,
    contribution_cubic _ _ _ _ _ _ _ _ _,
    fun empty _ hu high => ready.restore_eq st ch (by rw [empty] at split; exact split) len hu high⟩

private def window : Window := ⟨2, 1, 4⟩
private def shape : Shape := ⟨0, ⟨0, 5⟩, 0, true, 7, ⟨32, 5⟩⟩
private def witness (i : ℕ) : ZMod 97 := if i == 4 then 1 else 0
private def codes (i : ℕ) : ℕ := if i == 11 then 3 else 7
local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

#guard (window.select shape witness codes).count == 2
#guard (window.select shape witness (fun _ => 7)).count == 3
#guard (window.select shape (fun _ => (0 : ZMod 97)) (fun _ => 7)).count == 4
#guard (window.select shape (fun _ => (1 : ZMod 97)) (fun _ => 7)).count == 0

end Tail

open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Verifier

/-- On any disjoint lookup slice of a well-formed layout, projecting the high coordinates
and rebuilding at the split returns the same scaled term in the global main sum-check at
every challenge. All other slices and the remaining five columns are retained. -/
def ScaledLookupRound : Prop :=
  ∀ (F K : Type) [Field F] [Field K] [Algebra F K]
    (P : ProtogaLattice.Compression.Verifier.Params F K) (st : Statement P) (W V : ℕ → F)
    (τ : Fin P.lookups → F) (ch : Challenges P) (c : Fin P.claims),
    WellFormed P → (P.shape c).lookup = true → LookupTail.Isolated P c →
    ∀ (split : ℕ) (pre point rest : List K) (b x : K),
      pre.length = point.length → split ≤ (P.shape c).witness.vars →
      ch.beta.take (P.shape c).witness.vars = pre ++ b :: rest →
      let T := mainTables P st W V τ ch
      let s := (P.shape c).witness
      let t := Scaled.sliceTables T s
      (combRound P.witnessVars T mainComb point).eval x =
        (Scaled.outside T P.witnessVars s point).eval x +
          ((combRound s.vars (Scaled.withoutScaled t) mainComb point).eval x +
            Scaled.splitSample split pre point rest (ch.xi c) b x (t 4))

theorem scaledLookupRound : ScaledLookupRound :=
  fun _ _ _ _ _ _ st W V τ ch c => Scaled.split_lookup_round st W V τ ch c

section MainProver

open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

/-- For any split and challenges, optimizing one eligible lookup slice preserves every
main round polynomial and takes the decoded verifier from the honest claimed sum to
the original final evaluation. -/
def MainRoundProver : Prop :=
  ∀ (P : ProtogaLattice.Compression.Verifier.Params Base E) (c : Fin P.claims) (w : LookupTail.Window)
    (W V : ℕ → Base) (τ : Fin P.lookups → Base) (codes : ℕ → ℕ), LookupTail.Candidate P c w V τ codes →
    ∀ (st : Statement P) (ch : Challenges P) (split : ℕ) (draws : Fin P.witnessVars → E),
      let messages := MainRounds.prover P st W V τ ch c w codes split draws
      let T := mainTables P st W V τ ch
      (∀ i, coeffPoly (messages i) =
        combRound P.witnessVars T mainComb ((List.ofFn draws).take i.val)) ∧
      (Relation P st W → HonestCounts P W → HonestInverses P W V τ → TablesDistinct P →
        (∀ d, (P.shape d).lookup = true → ∀ k, ∀ v < 2 * (P.shape d).bound + 1,
          τ k ≠ tableValue (P.shape d).bound v) →
        checkRounds messages draws (claimedSum P st ch) =
          some (combTruth P.witnessVars T mainComb (List.ofFn draws)))

theorem mainRoundProver : MainRoundProver := by
  intro P c w W V τ codes r st ch split draws
  exact ⟨fun i => MainRounds.prover_eq r st W ch split draws i (by decide),
    MainRounds.prover_honest r st ch split draws⟩

end MainProver

namespace MainRoundSmoke

open ProtogaLattice.Exec.IVC.Lane.CompressedArgument
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

private def params : ProtogaLattice.Compression.Verifier.Params Base E :=
  ⟨1, fun _ => ⟨4, ⟨0, 2⟩, 0, true, 1, ⟨4, 2⟩⟩, 3, 2, 1, 0, 0, 0, 2, fun _ _ _ => 0,
    0, fun _ _ _ _ _ => 0⟩
private def statement : Statement params :=
  fun _ => ⟨fun _ _ => 0, fun _ => 0, [1, 1], fun _ => 0, fun _ _ => 0⟩
private def witness : ℕ → Base
  | 0 => 1
  | 5 => 3
  | 6 => 1
  | _ => 0
private def challenges : Challenges params :=
  ((2, 3, 5, 7), fun _ => 11, (fun _ => 13, fun _ => 17), ![19, 23])
private def draws : Fin params.witnessVars → E := ![29, 31, 37]
private def replay (count : Base) (split : ℕ) :=
  MainRounds.replay params statement (fun i => if i == 5 then count else witness i)
    (fun i => 1 / (7 - witness i)) (fun _ => 7) challenges ⟨0, by decide⟩
    ⟨1, 0, 2⟩ (fun i => if i == 0 then 2 else 1) split draws

#guard (replay 3 1).isSome
#guard replay 3 1 == replay 3 0 && replay 3 1 == replay 3 2
#guard (replay 2 1).isNone

end MainRoundSmoke

namespace MainLaneSmoke

open ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.IVC.Lane.CompressedArgument
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

private def layout : ProtogaLattice.Exec.Compress.Layout 2 :=
  ⟨![⟨0, 2⟩, ⟨4, 2⟩], ![⟨8, 2⟩, ⟨12, 2⟩], 4, 3, 2⟩

example : MainLane.Packed layout 2 (fun _ => 1) (fun _ => true) := by
  constructor <;> simp [layout, MainLane.Apart, Slice.Fits, Fin.forall_fin_succ]

private def params : ProtogaLattice.Compression.Verifier.Params Base E :=
  ⟨2, fun c => ⟨4, layout.witness c, 0, true, 1, layout.counts c⟩,
    layout.witnessVars, layout.spanVars, 4, 0, 0, 0, 2, fun _ _ _ => 0, 0, fun _ _ _ _ _ => 0⟩
private def statement : Statement params :=
  fun _ => ⟨fun _ _ => 0, fun _ => 0, [1, 1], fun _ => 0, fun _ _ => 0⟩
private def witness := MainLane.pack params fun c i =>
  if i == 0 then if c.val == 0 then 1 else -1 else 0
private def tau : Fin params.lookups → Base := ![7, 11, 13, 17]
private def challenges : Challenges params :=
  ((2, 3, 5, 7), ![11, 13, 17, 19], (![23, 29], ![31, 37]), ![41, 43, 47])
private def draws : Fin params.witnessVars → E := ![53, 59, 61, 67]
private def run (c : Fin 2) (split : ℕ) (W : ℕ → Base := witness) :=
  MainRounds.replay params statement W (MainLane.inverses params W tau) tau challenges c
    (MainLane.window 2 1) (MainLane.codes 1 W) split draws

#guard [8, 9, 10, 12, 13, 14].map witness == [0, 3, 1, 1, 3, 0]
#guard (run 0 1).isSome
#guard run 0 1 == run 1 0 && run 1 0 == run 1 2
#guard (run 1 1 (fun i => if i == 13 then 2 else witness i)).isNone
#guard
  let V := MainLane.inverses params witness tau
  let p := MainRounds.online params statement witness V tau challenges (1 : Fin 2)
    (MainLane.window 2 1) (MainLane.codes 1 witness) 1
  let data := MainRounds.proverData params statement witness V tau challenges (1 : Fin 2)
    (MainLane.window 2 1) (MainLane.codes 1 witness) 1 draws
  (List.finRange params.witnessVars).all fun i => (p.msgs draws i).coeffs == (data.get i).toList

end MainLaneSmoke

end ProtogaLattice.Tests.ExecSumcheckOptimizations

#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.splitFile
#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.cachedAggregate
#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.directFreshSplit
#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.lookupTailRounds
#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.scaledLookupRound
#audit_axioms ProtogaLattice.Tests.ExecSumcheckOptimizations.mainRoundProver
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.contribution_eval
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.contribution_cubic
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.fold_block
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Chunk.bind
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Chunk.pair_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Chunk.round
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Chunk.restore_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.sum_blocks
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.deferred_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.activeCount_spec
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Window.select_checked
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Candidate.select
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.aligned
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.inside
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.zeros
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.lookup_place
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.inverse
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.chunk
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.fits_round
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.main_round
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.restore_eq
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.pair_eval
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.deferred_eval
#audit_axioms ProtogaLattice.Compression.Verifier.LookupTail.Ready.main_eval
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.project_eq
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.rebuild_eq
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.sample_project
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.sample_rebuild
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.main_round
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.split_main_round
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.slice_round
#audit_axioms ProtogaLattice.Compression.Verifier.Scaled.split_lookup_round
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.dense_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.outside_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.local_chunk
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.residual_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.sample_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.cubic_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.withProjection_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.phaseSample_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.cached_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.prover_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.prover_checked
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.prover_honest
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.online_msgs
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.online_toSpec
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.table_eq
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.candidate
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.eligible
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.withAggregate_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.Schedule.dense
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.Schedule.dense_after
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.Schedule.Valid.bind
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.Schedule.Valid.after
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.accumulate_low
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.accumulate_high
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.prepare_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.monomials_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.seventhSample_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.seventhSample_moments
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.quadratic_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.extrapolate_quadratic
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.gateSample_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.initial_dense
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.schedule_after
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.splitSample_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.splitRound_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.batch_splitRound_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.basis_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Producer
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.interpolate_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.samples_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.round_toPoly
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.round_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.degree_eight
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.checkRounds_messages
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.powerSchedule_valid
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.checkRounds_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Split.prover_messages
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.plan_valid
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.split_quotient_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.splitSend_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.split_file
