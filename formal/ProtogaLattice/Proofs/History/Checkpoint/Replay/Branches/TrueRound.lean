import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Roots

/-! # False initial sums in the adaptive v1 lane verifier -/

namespace ProtogaLattice.Exec.IVC.CheckpointTrueRound

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork CheckpointRoundRoots OracleComp Finset Fintype
open RoK
open CheckpointGamma (E)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

theorem crossing {n : ℕ} {c d : E} {g h : Fin n → Polynomial E} {r : Fin n → E}
    (left : RoundChecks 8 c g r) (right : RoundChecks 8 d h r) (ne : c ≠ d)
    (last : reducedClaim c g r = reducedClaim d h r) : ∃ i, g i ≠ h i ∧ (g i).eval (r i) = (h i).eval (r i) := by
  induction n generalizing c d with
  | zero => exact (ne last).elim
  | succ n ih =>
    obtain ⟨_,gl,gt⟩ := roundChecks_succ.mp left
    obtain ⟨_,hl,ht⟩ := roundChecks_succ.mp right
    by_cases eq : (g 0).eval (r 0) = (h 0).eval (r 0)
    · exact ⟨0,fun same => ne (by rw [← gl,← hl,same]),eq⟩
    · rw [reducedClaim_succ,reducedClaim_succ d] at last
      obtain ⟨i,distinct,same⟩ := ih gt ht eq last
      exact ⟨i.succ,distinct,same⟩

variable (a : Application) (seed : List UInt8)
noncomputable def start (H : Oracle) (f : File a seed) :=
  let ch := CheckpointRoundCausal.ch a seed H f
  let X := a.lane seed
  ch.γ^2 * vAccLC X.idx ch.βlo (laneToLinC X.idx X.bits f.running).c0

theorem checks (H : Oracle) (f : File a seed) :
    RoundChecks 8 (start a seed H f) (CheckpointRoundCausal.polynomial a seed H f) (CheckpointRoundCausal.ch a seed H f).ρ := by
  apply roundChecksAt_roundPolys (D := fun _ => 8)
  intro i
  exact ⟨message_length a seed f i,by decide⟩

variable (f₀ : File a seed)
open Classical in
noncomputable def representative (j : Fin 25) (k : Key a seed) : File a seed :=
  if h : ∃ f : File a seed, CheckpointRound.addr a seed f j = k.val ∧
      HistoryFoldCollision.fileStatement a seed f = HistoryFoldCollision.fileStatement a seed f₀ then h.choose else f₀

abbrev Target := MvPolynomial (Fin 25) E
abbrev Family := (Fin 25 → E) → (Fin 6 → E) → E → Target

noncomputable def target (F : Family) (H : Oracle) (f : File a seed) :=
  let ch := CheckpointRoundCausal.ch a seed H f
  F ch.α ch.βlo ch.γ

noncomputable def reference (F : Family) (j : Fin 25) : Reference a seed := fun Z k =>
  let f := representative a seed f₀ j k
  (f,(honest (target a seed F Z f)).msgs (CheckpointRoundCausal.ch a seed Z f).ρ j)

def FalseSum (A : Submitter a seed) (H : Oracle) (F : Family) : Prop :=
  ∃ r : Submission a seed, evalWithAnswerFn (answer H) (checked a seed A) = some r ∧
    HistoryFoldCollision.fileStatement a seed r.1 = HistoryFoldCollision.fileStatement a seed f₀ ∧
    let ρ := (CheckpointRoundCausal.ch a seed H r.1).ρ
    let c := start a seed H r.1
    let Q := target a seed F H r.1
    c ≠ cubeSum Q ∧ reducedClaim c (CheckpointRoundCausal.polynomial a seed H r.1) ρ = MvPolynomial.eval ρ Q

theorem detects (A : Submitter a seed) (base : Oracle) (t : Table a seed) (F : Family) (deg : ∀ α β γ i, (F α β γ).degreeOf i ≤ 8)
    (bad : FalseSum a seed f₀ A (field a seed base t) F) :
    ∃ j, Reconciles a seed A j base (reference a seed f₀ F j) t := by
  classical
  let H := field a seed base t
  obtain ⟨r,accepted,st,ne,last⟩ := bad
  let ρ := (CheckpointRoundCausal.ch a seed H r.1).ρ
  let Q := target a seed F H r.1
  have truth := sumcheck_complete (Q := Q) (deg _ _ _) ρ
  obtain ⟨j,diff,eq⟩ := crossing (checks a seed H r.1) truth.1 ne (last.trans truth.2.symm)
  let k : Key a seed := ⟨_,CheckpointRound.covers a seed H A r accepted j⟩
  let g := representative a seed f₀ j k
  have existsFile : ∃ f : File a seed, CheckpointRound.addr a seed f j = k.val ∧
      HistoryFoldCollision.fileStatement a seed f = HistoryFoldCollision.fileStatement a seed f₀ := ⟨r.1,rfl,st⟩
  have spec : CheckpointRound.addr a seed g j = k.val ∧
      HistoryFoldCollision.fileStatement a seed g = HistoryFoldCollision.fileStatement a seed f₀ := by
    simpa [g,representative,existsFile] using existsFile.choose_spec
  let Z := mask a seed base t k
  have prior := CheckpointRound.prior a seed H Z r.1 g j spec.1.symm (fun tr n ne => by
    simp [Z,mask,CheckpointReportFork.replace,CheckpointEntryRetry.replaceEntry,ne,H,k])
  have agree : (honest Q).msgs ρ j = (honest Q).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j := by
    apply congrArg ((honest Q) j)
    funext i
    exact prior ⟨i.val,by omega⟩ i.isLt
  obtain ⟨alpha,beta,gamma⟩ := CheckpointRoundCausal.early a seed H r.1 g j 0 (st.trans spec.2.symm)
  have targetEq : Q = target a seed F Z g := by
    change F _ _ _ = F _ _ _
    rw [alpha,beta,gamma]
    rfl
  have value := agree.trans (congrArg (fun p => (honest p).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j) targetEq)
  refine ⟨j,r,accepted,k,rfl,spec.1,st.trans spec.2.symm,?_,?_,?_⟩
  · exact value ▸ (truth.1 j).1
  · exact value ▸ diff
  · exact value ▸ eq

open Classical in
theorem false_sum_bound (A : Submitter a seed) (base : Oracle) (F : Family) (deg : ∀ α β γ i, (F α β γ).degreeOf i ≤ 8) :
    (𝔼 t : Table a seed, if FalseSum a seed f₀ A (field a seed base t) F then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) * (8/(Params.v1Modulus:ℝ)^2) := by
  apply le_trans _ (all_rounds a seed A base (reference a seed f₀ F))
  apply expect_le_expect
  intro t _
  split
  · rename_i h
    rw [ite_eq_left (detects a seed f₀ A base t F deg h)]
  · split <;> norm_num

open ProtogaLattice.Math Protocols

abbrev Witness := Fin (2^19) → NegaQ Params.v1Modulus 64

noncomputable def lane (u v : Witness) : Family :=
  let X := a.lane seed
  fun α β γ => laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis
    (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus)
    X.b X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f₀.fresh.2)
    (toRqLin (laneToLinC X.idx X.bits f₀.running)) α β γ u v

theorem lane_degree (u v : Witness) (α : Fin 25 → E) (β : Fin 6 → E) (γ : E) (i : Fin 25) :
    (lane a seed f₀ u v α β γ).degreeOf i ≤ 8 := by
  let X := a.lane seed
  have deg : X.dk.cs.toSpec.degree ≤ 7 := by rw [FqCCS.degree_toSpec]; rfl
  have h := degreeOf_laneQ_le (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis
    (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus)
    (b := 2) (by decide) X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f₀.fresh.2)
    (toRqLin (laneToLinC X.idx X.bits f₀.running)) α β γ u v i
  apply h.trans
  change max (2*2) (X.dk.cs.toSpec.degree+1) ≤ 8
  omega

open Classical in
theorem lane_bound (A : Submitter a seed) (base : Oracle) (u v : Witness) :
    (𝔼 t : Table a seed, if FalseSum a seed f₀ A (field a seed base t) (lane a seed f₀ u v) then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) * (8/(Params.v1Modulus:ℝ)^2) := by
  apply false_sum_bound a seed f₀ A base (lane a seed f₀ u v)
  exact lane_degree a seed f₀ u v

end ProtogaLattice.Exec.IVC.CheckpointTrueRound
