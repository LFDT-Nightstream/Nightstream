import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Loss

/-! # Validity and the initial batching equation on interpolated witnesses -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairValidity
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointNestedPair
  HistoryFoldCollision HistoryJointOracle CheckpointTrueRound Math Protocols Relations InteractiveGame OracleComp
open CheckpointFinalEntry (Words)
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

def Valid (f : File a seed) (uv : WitnessPair) : Prop :=
  let X := a.lane seed
  LaneValid (negaCoeffRep Q 64) X.idx Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q)
    2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2) (toRqLin (laneToLinC X.idx X.bits f.running)) uv.1 uv.2

theorem extracted_of_short_leaf (f : File a seed) (l other : Leaf)
    (cap : f.folds < 64) (mem : l.1 ∈ Params.nega64ChallengeSet.C)
    (short : (negaNorm Q 64).vecNorm l.2 ≤ v1LaneGamma (f.folds+1))
    (valid : Valid a seed f (CheckpointPredecessor.candidate l other))
    (op0 : (a.lane seed).key.map RqC.toRq *ᵥ (CheckpointPredecessor.candidate l other).1 =
      fun i => (f.running.cm i).toRq)
    (op1 : (a.lane seed).key.map RqC.toRq *ᵥ (CheckpointPredecessor.candidate l other).2 =
      fun i => (f.fresh.1 i).toRq) :
    f.Extracted (a.relation seed) (asOpening (CheckpointPredecessor.candidate l other)) := by
  let uv := CheckpointPredecessor.candidate l other
  let X := a.lane seed
  change X.key.map RqC.toRq *ᵥ uv.1 = _ at op0
  change X.key.map RqC.toRq *ᵥ uv.2 = _ at op1
  obtain ⟨nc,sat,eq⟩ := valid
  have small := (freshNC_iff (negaCoeffRep Q 64) X.idx (binEquiv 19) negaNorm_norm_le_iff
    (by decide : 1 ≤ 2) (by decide : 64 ≤ 64) uv.2).mp nc
  have norm := vecNorm_sub_sum_smul_le (k := 1) (N := negaNorm Q 64) (T := Params.nega64ChallengeSet.T) (B := 1)
    (c := fun _ => l.1) (wbar := fun _ => uv.2) (fun _ => Params.nega64ChallengeSet.opNorm_le _ mem)
    short (fun _ => small)
  rw [Fin.sum_univ_one,one_mul,mul_one,Params.nega64ChallengeSet_T] at norm
  have bound : v1LaneGamma (f.folds+1) + 128 = v1LaneGamma f.folds := by unfold v1LaneGamma; omega
  rw [bound] at norm
  change (∑ i, (toRqLin (laneToLinC X.idx X.bits f.running)).ω i * laneVal Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) (X.dk.cs.toSpec.priv X.dk.cs.pubSet) (toRqLin (laneToLinC X.idx X.bits f.running)).r i (toRqLin (laneToLinC X.idx X.bits f.running)).u uv.1) = (toRqLin (laneToLinC X.idx X.bits f.running)).c0 at eq
  rw [toRqLin_laneToLinC] at eq
  change f.Extracted (a.relation seed) (asOpening uv)
  constructor
  · apply (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).2
    change LaneAccRel _ _ _ _ _ _ _ _ _ (fun j => RqC.toRq (RqC.ofRq (uv.1 j)))
    simp only [RqC.toRq_ofRq]
    change (negaNorm Q 64).vecNorm uv.1 ≤ v1LaneGamma f.folds at norm
    refine ⟨?_,?_,?_⟩
    · exact op0
    · exact norm
    · apply (laneAccEq_iff_lin Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q)
      (X.dk.cs.toSpec.priv X.dk.cs.pubSet) (toLaneAcc X.idx X.bits f.running) uv.1).mpr
      exact eq
  · apply fresh_decides_of_opening (ℓ₀ := 6)
    simp only [RqC.toRq_ofRq]
    exact ⟨op1,small,sat⟩

theorem extracted_of_openings (H : Oracle) (r : Submission a seed) (other : Leaf)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (valid : Valid a seed r.1 (CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) other))
    (op0 : (a.lane seed).key.map RqC.toRq *ᵥ (CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) other).1 =
      (fun i => RqC.toRq (r.1.running.cm i)))
    (op1 : (a.lane seed).key.map RqC.toRq *ᵥ (CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) other).2 =
      (fun i => RqC.toRq (r.1.fresh.1 i))) :
    r.1.Extracted (a.relation seed) (asOpening (CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) other)) := by
  let f := r.1
  let X := a.lane seed
  let l := CheckpointLeaf.read a seed H r
  have cap := CheckpointTreeRows.depth a seed H r hr
  change f.folds < 64 at cap
  have yes := (decision_iff a seed f r.2 _).2 ((checked_row a seed H r).1 hr)
  simp only [decision,Bool.and_eq_true] at yes
  have accepted := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mp yes.2
  exact extracted_of_short_leaf a seed f l other cap (CheckpointLeaf.bounded a seed H r hr).1
    accepted.2.1 valid op0 op1

theorem extraction (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (valid : Valid a seed p.1.1 (witnesses a seed H p)) :
    CheckpointTerminalRows.DigestCollision a seed p.1.1 p.2.2.1 ∨
      p.1.1.Extracted (a.relation seed) (asOpening (witnesses a seed H p)) := by
  let G := later a seed H p
  have hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
    simpa only [reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using got
  obtain ⟨hr,hs,key,ne⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs p.1 p.2.2 p.2.1 hit
  rcases CheckpointLeaf.interpolate_checked a seed H G p.1 p.2.2 hr hs key.symm ne with ⟨op0,op1⟩ | collision
  swap
  · exact Or.inl collision
  right
  exact extracted_of_openings a seed H p.1 (CheckpointLeaf.read a seed G p.2.2) hr valid op0 op1

open RoK
open CheckpointGamma (E)
noncomputable def freshRange (uv : WitnessPair) (y : Fin 25 → Bool) : E :=
  algebraMap (ZMod Q) E (freshNC (negaCoeffRep Q 64) (a.lane seed).idx (binEquiv 19) 2 uv.2 y)
noncomputable def freshCCS (f : File a seed) (uv : WitnessPair) (y : Fin 25 → Bool) : E :=
  let X := a.lane seed
  algebraMap (ZMod Q) E (laneCCS (negaCoeffRep Q 64) (X.lay.span.toLayout Q) X.dk.cs.toSpec X.dk.cs.pubSet
    (X.dk.cs.pubVals f.fresh.2) uv.2 y)
noncomputable def running (f : File a seed) (uv : WitnessPair) (y : Fin 6 → Bool) : E :=
  let X := a.lane seed
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let z := laneAccZ Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) (X.dk.cs.toSpec.priv X.dk.cs.pubSet)
    L.r L.ω L.c0 L.u uv.1
  algebraMap (ZMod Q) E (((negaCoeffRep Q 64).rep z).coeff (X.idx y))

noncomputable def evaluated {n : ℕ} (values : (Fin n → Bool) → E) (x : Fin n → E) := ∑ y, eqVal x (cube y) * values y

theorem cube_sum_at_challenges (f : File a seed) (uv : WitnessPair)
    (α : Fin 25 → E) (β : Fin 6 → E) (γ : E) :
    let X := a.lane seed
    γ^2 * vAccLC X.idx β (laneToLinC X.idx X.bits f.running).c0 = cubeSum (lane a seed f uv.1 uv.2 α β γ) ↔
      evaluated (freshRange a seed uv) α + γ * evaluated (freshCCS a seed f uv) α +
        γ^2 * evaluated (running a seed f uv) β = 0 := by
  intro X
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  have eqn := cubeSum_laneQ (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Q 64)
    (binEquiv 19) (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2) L α β γ uv.1 uv.2
  have lin := cubeSum_laneAccPoly_sub_vAccL Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q)
    (negaCtTwist E 64) X.idx (by decide : 64 ≤ 64) (X.dk.cs.toSpec.priv X.dk.cs.pubSet) L.r L.ω β L.c0 L.u uv.1
  rw [ctAt_eqLo_eq_sum_cube (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx (by decide : 64 ≤ 64)] at lin
  change γ^2 * vAccLC X.idx β (laneToLinC X.idx X.bits f.running).c0 = _ ↔ _
  unfold lane
  rw [show (a.lane seed).b = 2 from rfl,vAccLC_eq,eqn]
  change _ - _ = evaluated (running a seed f uv) β at lin
  rw [← lin]
  let acc := cubeSum (laneAccPoly Fq2.basis (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) (negaCtTwist E 64) X.idx (X.dk.cs.toSpec.priv X.dk.cs.pubSet) L.r L.ω β L.u uv.1)
  let claimed := vAccL (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx β L.c0
  let u := evaluated (freshRange a seed uv) α
  let v := evaluated (freshCCS a seed f uv) α
  change γ^2 * claimed = u + γ*v + γ^2*acc ↔ u+γ*v+γ^2*(acc-claimed) = 0
  constructor <;> intro h <;> linear_combination (norm := ring) -h

theorem cube_sum_residual (H : Oracle) (f : File a seed) (uv : WitnessPair) :
    let c := CheckpointRoundCausal.ch a seed H f
    start a seed H f = cubeSum (target a seed (lane a seed f uv.1 uv.2) H f) ↔
      evaluated (freshRange a seed uv) c.α + c.γ * evaluated (freshCCS a seed f uv) c.α +
        c.γ^2 * evaluated (running a seed f uv) c.βlo = 0 := by
  intro c
  exact cube_sum_at_challenges a seed f uv c.α c.βlo c.γ

theorem sum_residual (H : Oracle) (p : Pair a seed) :
    let c := CheckpointRoundCausal.ch a seed H p.1.1
    let uv := witnesses a seed H p
    let f := p.1.1
    ¬ CheckpointEndRead.WrongStart a seed H p ↔
      evaluated (freshRange a seed uv) c.α + c.γ * evaluated (freshCCS a seed f uv) c.α +
        c.γ^2 * evaluated (running a seed f uv) c.βlo = 0 := by
  simpa only [CheckpointEndRead.WrongStart,not_not] using
    cube_sum_residual a seed H p.1.1 (witnesses a seed H p)

set_option maxRecDepth 4000 in
theorem valid_of_zero (f : File a seed) (uv : WitnessPair) (nc : ∀ y, freshRange a seed uv y = 0)
    (ccs : ∀ y, freshCCS a seed f uv y = 0) (acc : ∀ y, running a seed f uv y = 0) : Valid a seed f uv := by
  let X := a.lane seed
  let cr := negaCoeffRep Q 64
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let lay := X.lay.span.toLayout Q
  let z := laneAccZ Fq2.basis (negaRingTwist Q 64) (binEquiv 19) lay (X.dk.cs.toSpec.priv X.dk.cs.pubSet) L.r L.ω L.c0 L.u uv.1
  have inj := (algebraMap (ZMod Q) E).injective
  refine ⟨fun y => (map_eq_zero_iff _ inj).mp (nc y),?_,?_⟩
  · exact ((X.dk.cs.toSpec.inst_sat_iff X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2) (decodeLane_zero cr lay uv.2)).mp
      (fun y => (map_eq_zero_iff _ inj).mp (ccs y)))
  · have eq : cr.rep z = 0 := by
      ext i
      rw [Polynomial.coeff_zero]
      by_cases h : i < 64
      · let t := X.idx.symm ⟨i,h⟩
        have raw := acc t
        simp only [running,t,X,Equiv.apply_symm_apply] at raw
        dsimp only [cr,z,lay,L,X]
        exact (map_eq_zero_iff _ inj).mp raw
      · exact Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt z).trans_le (Nat.le_of_not_lt h))
    exact sub_eq_zero.mp (cr.injective (eq.trans (map_zero cr.rep).symm))

theorem obstruction (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    let uv := witnesses a seed H p
    let f := p.1.1
    CheckpointTerminalRows.DigestCollision a seed f p.2.2.1 ∨ f.Extracted (a.relation seed) (asOpening uv) ∨
      (∃ y, freshRange a seed uv y ≠ 0) ∨ (∃ y, freshCCS a seed f uv y ≠ 0) ∨ ∃ y, running a seed f uv y ≠ 0 := by
  intro uv f
  by_cases nc : ∀ y, freshRange a seed uv y = 0
  · by_cases ccs : ∀ y, freshCCS a seed f uv y = 0
    · by_cases acc : ∀ y, running a seed f uv y = 0
      · exact (extraction a seed H A n xs p got (valid_of_zero a seed f uv nc ccs acc)).imp_right Or.inl
      · exact Or.inr (Or.inr (Or.inr (Or.inr (not_forall.mp acc))))
    · exact Or.inr (Or.inr (Or.inr (Or.inl (not_forall.mp ccs))))
  · exact Or.inr (Or.inr (Or.inl (not_forall.mp nc)))

open Finset Fintype
open scoped BigOperators
open Classical in
theorem eval_bound {n : ℕ} (h : (Fin (n+1) → Bool) → E) (nonzero : ∃ x, h x ≠ 0) :
    (𝔼 α : Fin (n+1) → E, if evaluated h α = 0 then (1:ℝ) else 0) ≤ ((n:ℝ)+1)/(Q:ℝ)^2 := by
  obtain ⟨x,hx⟩ := nonzero
  have card := card_zeroCheck_zeros_le (univ : Finset E) hx
  simp only [Fintype.piFinset_univ,Finset.card_univ,Nat.add_sub_cancel] at card
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  simp only [Fintype.card_fun,Fintype.card_fin]
  unfold evaluated
  have b := div_le_div_of_nonneg_right (Nat.cast_le (α := ℝ).mpr card) (by positivity : 0 ≤ ((Fintype.card E ^ (n+1) : ℕ) : ℝ))
  refine le_trans ?_ (b.trans ?_)
  · apply le_of_eq
    congr 2
    apply congrArg Finset.card
    ext α
    simp only [Finset.mem_filter,Finset.mem_univ,true_and]
  · simp only [Nat.cast_mul,Nat.cast_pow,Nat.cast_add,Nat.cast_one,CheckpointGamma.E,Fq2.card]
    have pos : (0 : ℝ) < Q := by exact_mod_cast HistoryFoldCollision.modulus_positive
    apply le_of_eq
    rw [pow_succ]
    field_simp
    ring

open Classical in
theorem gamma_bound (u v w : E) (ne : u ≠ 0 ∨ v ≠ 0 ∨ w ≠ 0) :
    (𝔼 γ : E, if u+γ*v+γ^2*w = 0 then (1:ℝ) else 0) ≤ 2/(Q:ℝ)^2 := by
  let c : Fin 3 → E := ![u,v,w]
  obtain ⟨i,hi⟩ : ∃ i, c i ≠ 0 := by rcases ne with l|m|r; exact ⟨0,l⟩; exact ⟨1,m⟩; exact ⟨2,r⟩
  have card := card_batch_zeros_le (univ : Finset E) hi
  have eq (γ : E) : ∑ i : Fin 3, γ ^ i.val * c i = u+γ*v+γ^2*w := by simp [Fin.sum_univ_three,c,add_assoc]
  simp only [eq] at card
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  have b := div_le_div_of_nonneg_right (Nat.cast_le (α := ℝ).mpr card) (by positivity : 0 ≤ (Fintype.card E:ℝ))
  simpa only [CheckpointGamma.E,Fq2.card,Nat.cast_pow,Nat.reduceSub,Nat.cast_ofNat] using b

open Classical in
theorem fixed (f : File a seed) (uv : WitnessPair) (invalid : ¬ Valid a seed f uv) :
    (𝔼 α : Fin 25 → E, 𝔼 β : Fin 6 → E, 𝔼 γ : E,
      if evaluated (freshRange a seed uv) α + γ * evaluated (freshCCS a seed f uv) α +
        γ^2 * evaluated (running a seed f uv) β = 0 then (1:ℝ) else 0) ≤ 27/(Q:ℝ)^2 := by
  classical
  let U := fun α => evaluated (freshRange a seed uv) α
  let V := fun α => evaluated (freshCCS a seed f uv) α
  let W := fun β => evaluated (running a seed f uv) β
  let zero := fun α β => U α = 0 ∧ V α = 0 ∧ W β = 0
  have point (α β) : (𝔼 γ : E, if U α + γ*V α + γ^2*W β = 0 then (1:ℝ) else 0) ≤
      (if zero α β then 1 else 0) + 2/(Q:ℝ)^2 := by
    by_cases z : zero α β
    · rw [ite_eq_left z]
      obtain ⟨u,v,w⟩ := z
      simp only [u,v,w,mul_zero,add_zero,ite_true,Fintype.expect_const]
      exact le_add_of_nonneg_right (by positivity)
    · rw [ite_eq_right z,zero_add]
      have nz : U α ≠ 0 ∨ V α ≠ 0 ∨ W β ≠ 0 := by
        change ¬ (U α = 0 ∧ V α = 0 ∧ W β = 0) at z
        by_cases hu : U α = 0
        · by_cases hv : V α = 0
          · exact Or.inr (Or.inr (fun hw => z ⟨hu,hv,hw⟩))
          · exact Or.inr (Or.inl hv)
        · exact Or.inl hu
      exact gamma_bound _ _ _ nz
  have outer := expect_le_expect (s := univ) fun α _ => expect_le_expect (s := univ) fun β _ => point α β
  simp only [expect_add_distrib,Fintype.expect_const] at outer
  apply outer.trans
  have bad : (𝔼 α, 𝔼 β, if zero α β then (1:ℝ) else 0) ≤ 25/(Q:ℝ)^2 := by
    have fieldCase (h : (Fin 25 → Bool) → E) (ne : ∃ x, h x ≠ 0) (req : ∀ α β, zero α β → evaluated h α = 0) :
        (𝔼 α, 𝔼 β, if zero α β then (1:ℝ) else 0) ≤ 25/(Q:ℝ)^2 := by
      have b := eval_bound (n := 24) h ne
      norm_num only [Nat.cast_ofNat,Nat.reduceAdd] at b
      apply le_trans _ (b.trans_eq (by norm_num))
      apply expect_le_expect; intro α _
      rw [← Fintype.expect_const (ι := Fin 6 → E) (if evaluated h α = 0 then (1:ℝ) else 0)]
      apply expect_le_expect; intro β _
      split
      · rename_i z; rw [ite_eq_left (req α β z)]
      · split <;> norm_num
    by_cases u : ∀ x, freshRange a seed uv x = 0
    · by_cases v : ∀ x, freshCCS a seed f uv x = 0
      · have ne : ∃ x, running a seed f uv x ≠ 0 := not_forall.mp (fun w => invalid (valid_of_zero a seed f uv u v w))
        have smaller := eval_bound (n := 5) _ ne
        rw [expect_comm]
        apply le_trans _ (smaller.trans (div_le_div_of_nonneg_right (by norm_num) (by positivity)))
        apply expect_le_expect; intro β _
        rw [← Fintype.expect_const (ι := Fin 25 → E) (if W β = 0 then (1:ℝ) else 0)]
        apply expect_le_expect; intro α _
        split
        · rename_i z; rw [ite_eq_left z.2.2]
        · split <;> norm_num
      · exact fieldCase _ (not_forall.mp v) fun _ _ z => z.2.1
    · exact fieldCase _ (not_forall.mp u) fun _ _ z => z.1
  exact (add_le_add_left bad _).trans_eq (by ring)

end ProtogaLattice.Exec.IVC.CheckpointPairValidity
